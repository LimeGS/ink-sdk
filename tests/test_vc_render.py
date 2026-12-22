from __future__ import annotations

import json
import stat
from pathlib import Path

import pytest

from ink_sdk.contracts import RenderSpec, RunContext, Segment
from ink_sdk.errors import RenderError
from ink_sdk.registry import get_profile
from ink_sdk.renderers.vc_render_tifxyz import VcRenderTifxyzRenderer, _canvas_rect
from ink_sdk.resolver import build_segment, with_render_spec

FAKE = r'''#!/usr/bin/env python3
import argparse, json, os, sys
import numpy as np, tifffile, zarr
p = argparse.ArgumentParser()
p.add_argument("-v")
p.add_argument("-g")
p.add_argument("--scale")
p.add_argument("-s")
p.add_argument("-n", type=int)
p.add_argument("--slice-step")
p.add_argument("--zarr-output")
p.add_argument("--zarr-compressor")
p.add_argument("--auto-crop", action="store_true")
p.add_argument("--flip-normals", action="store_true")
a = p.parse_args()
x = tifffile.imread(os.path.join(a.s, "x.tif"))
h, w = x.shape
if a.auto_crop:
    sys.stdout.buffer.write(f"auto-crop: [{w}\u00d7{h} from (19,7)]\n".encode("utf-8"))
arr = np.empty((a.n, h, w), dtype=np.uint8)
for z in range(a.n):
    arr[z] = (z + np.arange(h)[:, None] + np.arange(w)[None, :]) % 256
g = zarr.open_group(a.zarr_output, mode="w", zarr_format=2)
g.create_array("0", shape=arr.shape, dtype="u1", chunks=(1, h, w))
g["0"][:] = arr
log = os.environ.get("FAKE_RENDER_LOG")
if log:
    with open(log, "a") as fh:
        fh.write(json.dumps(sys.argv) + "\n")
'''


def _fake_renderer(tmp_path: Path) -> Path:
    path = tmp_path / "vc_render_tifxyz"
    path.write_text(FAKE)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


def test_render_command_and_cache(tmp_path, mesh, ct, monkeypatch):
    binary = _fake_renderer(tmp_path)
    log = tmp_path / "argv.log"
    monkeypatch.setenv("FAKE_RENDER_LOG", str(log))
    profile = get_profile("ink_9um@scrollprize-seed43-step75000")
    ctx = RunContext(
        renderer=binary,
        cache_dir=tmp_path / "cache",
        workdir=tmp_path / "work",
        render_cache=tmp_path / "render-cache",
        overwrite=True,
    )
    segment = build_segment(profile=profile, ctx=ctx, tifxyz=mesh, ct=ct, force_render=True)
    renderer = VcRenderTifxyzRenderer()
    current = with_render_spec(segment, profile, ctx)
    assert current.render is not None
    assert current.render.num_slices == 68
    rendered = renderer.render(current, current.render, profile, ctx)
    assert rendered.shape_zyx == (68, 8, 8)
    assert rendered.cache_hit is False
    assert "bundled_renderer_sha256" not in rendered.receipt
    rect = {"x": 19, "y": 7, "width": 8, "height": 8}
    receipt_path = rendered.path / "RENDER_RECEIPT.json"
    receipt = json.loads(receipt_path.read_text())
    assert receipt["canvas_rect"] == rect
    attrs = json.loads((rendered.path / ".zattrs").read_text())
    assert attrs["ink_sdk_render"]["canvas_rect"] == rect
    assert (rendered.path / "0" / ".zarray").is_file()
    argv = json.loads(log.read_text().splitlines()[0])
    assert "--scale" in argv and argv[argv.index("--scale") + 1] == "1.0"
    assert "--auto-crop" in argv
    assert "--slice-step" in argv and argv[argv.index("--slice-step") + 1] == "1"

    again = renderer.render(current, current.render, profile, ctx)
    assert again.cache_hit is True
    assert again.shape_zyx == (68, 8, 8)
    assert again.receipt["canvas_rect"] == rect
    # Historical receipts predate canvas_rect. A cache hit cannot recover the origin.
    del receipt["canvas_rect"]
    receipt_path.write_text(json.dumps(receipt))
    legacy = renderer.render(current, current.render, profile, ctx)
    assert legacy.cache_hit and legacy.receipt.get("canvas_rect") is None
    assert len(log.read_text().splitlines()) == 1


def test_apprun_renderer_replacement(tmp_path, mesh, ct, monkeypatch):
    import os

    import zarr

    if os.name == "nt":
        pytest.skip("AppRun is a POSIX launcher")

    launcher = tmp_path / "AppRun"
    launcher.write_text('#!/bin/sh\ntool="$1"\nshift\nexec "$(dirname "$0")/usr/bin/$tool" "$@"\n')
    launcher.chmod(launcher.stat().st_mode | stat.S_IEXEC)
    tools = tmp_path / "usr" / "bin"
    tools.mkdir(parents=True)
    tool = _fake_renderer(tools)
    log = tmp_path / "argv.log"
    monkeypatch.setenv("FAKE_RENDER_LOG", str(log))
    profile = get_profile("ink_9um@rectina-m6")
    ctx = RunContext(renderer=launcher, render_cache=tmp_path / "renders")
    segment = build_segment(profile=profile, ctx=ctx, tifxyz=mesh, ct=ct, force_render=True)
    current = with_render_spec(segment, profile, ctx)
    assert current.render is not None
    renderer = VcRenderTifxyzRenderer()

    first = renderer.render(current, current.render, profile, ctx)
    assert renderer.render(current, current.render, profile, ctx).cache_hit
    before = tool.stat()
    tool.write_text(FAKE.replace("z + np.arange", "7 + np.arange"))
    os.utime(tool, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert tool.stat().st_size == before.st_size
    assert tool.stat().st_mtime_ns == before.st_mtime_ns

    second = renderer.render(current, current.render, profile, ctx)
    assert not second.cache_hit
    assert first.path != second.path
    old_value = zarr.open_group(str(first.path), mode="r")["0"][0, 0, 0].item()
    new_value = zarr.open_group(str(second.path), mode="r")["0"][0, 0, 0].item()
    assert new_value == (old_value + 7) % 256
    assert first.receipt["binary_sha256"] == second.receipt["binary_sha256"]
    assert first.receipt["bundled_renderer_sha256"] != second.receipt["bundled_renderer_sha256"]
    assert renderer.render(current, current.render, profile, ctx).cache_hit
    assert len(log.read_text().splitlines()) == 2


@pytest.mark.parametrize(("stdout", "expected"), [
    ("auto-crop: [4721×4181 from (19,27)]", {"x": 19, "y": 27, "width": 4721, "height": 4181}),
    ("rendering 80x60 at scale 1 crop [80×60 from (0,0)]", {"x": 0, "y": 0, "width": 80, "height": 60}),
    ("render complete", None),
])
def test_reported_canvas_rect(stdout, expected):
    assert _canvas_rect(stdout) == expected


def test_explicit_scale_wins_over_ct_metadata(tmp_path, mesh, ct):
    binary = _fake_renderer(tmp_path)
    profile = get_profile("ink_9um@scrollprize-seed43-step75000")
    ctx = RunContext(
        renderer=binary,
        cache_dir=tmp_path / "cache",
        workdir=tmp_path / "work",
        render_cache=tmp_path / "render-cache",
        overwrite=True,
    )
    segment = build_segment(
        profile=profile, ctx=ctx, tifxyz=mesh, ct=ct, voxel_um=8.64, force_render=True
    )
    current = with_render_spec(segment, profile, ctx)
    assert current.render is not None
    rendered = VcRenderTifxyzRenderer().render(current, current.render, profile, ctx)
    assert rendered.pixel_um == pytest.approx((8.64, 8.64, 8.64))
    receipt = json.loads((rendered.path / "RENDER_RECEIPT.json").read_text())
    assert receipt["pixel_um"] == [8.64, 8.64, 8.64]


def test_single_direction_profile_requires_orientation(tmp_path, mesh, ct):
    profile = get_profile("canonical_2um@r152-3ddec-v2-l5-epoch13")
    segment = Segment(
        id="s",
        root=mesh,
        surface_mesh=mesh,
        ct=ct,
        pixel_um=(2.4, 2.4, 2.4),
        render=RenderSpec(num_slices=62, orientation="auto"),
    )
    issues = VcRenderTifxyzRenderer().check(segment, profile)
    orientation = [i for i in issues if i.code == "unverified-orientation"]
    assert orientation and orientation[0].is_error


def test_render_memory_guard_stops_before_the_binary(tmp_path, mesh, ct):
    binary = _fake_renderer(tmp_path)
    ctx = RunContext(
        renderer=binary,
        cache_dir=tmp_path / "cache",
        render_cache=tmp_path / "render-cache",
        max_render_gb=1e-9,
    )
    profile = get_profile("ink_9um@scrollprize-seed43-step75000")
    segment = with_render_spec(
        build_segment(profile=profile, ctx=ctx, tifxyz=mesh, ct=ct, force_render=True),
        profile,
        ctx,
    )
    assert segment.render is not None
    with pytest.raises(RenderError, match="max-render-gb"):
        VcRenderTifxyzRenderer().render(segment, segment.render, profile, ctx)


def test_missing_renderer_is_an_issue(tmp_path, mesh, ct, monkeypatch):
    monkeypatch.delenv("INK_SDK_RENDERER", raising=False)
    monkeypatch.delenv("VC3D_APPRUN", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    profile = get_profile("canonical_2um@r152-3ddec-v2-l5-epoch13")
    segment = Segment(id="s", root=mesh, surface_mesh=mesh, ct=ct, pixel_um=(2.4, 2.4, 2.4))
    issues = VcRenderTifxyzRenderer().check(segment, profile)
    assert any(i.code == "missing-renderer" for i in issues)
