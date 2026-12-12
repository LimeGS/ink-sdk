from __future__ import annotations

import json
import os
import shutil
import stat
from pathlib import Path

import numpy as np
import pytest
import tifffile
import zarr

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
# Like the real renderer, the output depends on the CT's level 0 and on the mesh's optional mask.
arr += zarr.open_group(a.v, mode="r")["0"][0, 0, 0]
if os.path.isfile(os.path.join(a.s, "mask.tif")):
    arr[:, tifffile.imread(os.path.join(a.s, "mask.tif")) == 0] = 0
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


@pytest.mark.parametrize(("stdout", "expected"), [
    ("auto-crop: [4721×4181 from (19,27)]", {"x": 19, "y": 27, "width": 4721, "height": 4181}),
    ("rendering 80x60 at scale 1 crop [80×60 from (0,0)]", {"x": 0, "y": 0, "width": 80, "height": 60}),
    ("render complete", None),
])
def test_reported_canvas_rect(stdout, expected):
    assert _canvas_rect(stdout) == expected


@pytest.mark.parametrize("change", ["source", "voxel_size"])
def test_render_cache_uses_ct_source_and_voxel_size(tmp_path, mesh, ct, change):
    import shutil

    import zarr

    binary = _fake_renderer(tmp_path)
    binary.write_text(FAKE.replace(
        "g = zarr.open_group(a.zarr_output",
        'arr[:] = zarr.open_group(a.v, mode="r")["0"][0, 0, 0]\n'
        "g = zarr.open_group(a.zarr_output",
    ))
    profile = get_profile("ink_9um@scrollprize-seed43-step75000")
    ctx = RunContext(renderer=binary, render_cache=tmp_path / "render-cache")
    renderer = VcRenderTifxyzRenderer()

    def render(source, voxel_um):
        segment = build_segment(
            profile=profile, ctx=ctx, tifxyz=mesh, ct=source,
            voxel_um=voxel_um, force_render=True,
        )
        segment = with_render_spec(segment, profile, ctx)
        assert segment.render is not None
        return renderer.render(segment, segment.render, profile, ctx)

    zarr.open_group(ct, mode="r+")["0"][0, 0, 0] = 17
    first = render(ct, 9.0)
    alias = tmp_path / "alias"
    alias.symlink_to(ct, target_is_directory=True)
    assert render(alias, 9.0).path == first.path
    assert render(alias, 9.0).cache_hit

    source = ct
    voxel_um = 9.25
    expected_pixel = 17
    if change == "source":
        source = tmp_path / "second-ct"
        shutil.copytree(ct, source)
        zarr.open_group(source, mode="r+")["0"][0, 0, 0] = 42
        assert (source / "0/.zarray").read_bytes() == (ct / "0/.zarray").read_bytes()
        voxel_um = 9.0
        expected_pixel = 42

    changed = render(source, voxel_um)
    assert changed.pixel_um == (voxel_um,) * 3
    assert int(zarr.open_group(changed.path, mode="r")["0"][0, 0, 0]) == expected_pixel
    assert changed.path != first.path
    assert not changed.cache_hit
    assert render(source, voxel_um).cache_hit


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


def _render_cache_fixture(tmp_path, mesh, ct):
    binary = _fake_renderer(tmp_path)
    profile = get_profile("ink_9um@scrollprize-seed43-step75000")
    spec = RenderSpec(renderer=binary, num_slices=2)
    segment = Segment(id="s", root=mesh, surface_mesh=mesh, ct=ct, render=spec)
    ctx = RunContext(render_cache=tmp_path / "render-cache")
    return segment, spec, profile, ctx


def test_render_receipt_failure_leaves_no_published_entry(tmp_path, mesh, ct, monkeypatch):
    import ink_sdk.renderers.vc_render_tifxyz as backend

    args = _render_cache_fixture(tmp_path, mesh, ct)

    def fail_receipt(path, value):
        raise OSError("simulated receipt write failure")

    with monkeypatch.context() as patch:
        patch.setattr(backend, "write_json", fail_receipt)
        with pytest.raises(OSError, match="simulated receipt write failure"):
            VcRenderTifxyzRenderer().render(*args)

    assert list(args[-1].render_cache.iterdir()) == []
    result = VcRenderTifxyzRenderer().render(*args)
    assert result.shape_zyx == (2, 8, 8)
    assert json.loads((result.path / "RENDER_RECEIPT.json").read_text()) == json.loads(json.dumps(result.receipt))


def test_render_concurrent_publisher_reuses_winner(tmp_path, mesh, ct, monkeypatch):
    import os
    import shutil

    args = _render_cache_fixture(tmp_path, mesh, ct)
    replace = os.replace

    def publish_winner_first(src, dst, *positional, **keywords):
        # Another process publishes the same key between our render and our rename.
        if Path(dst).parent == args[-1].render_cache and not Path(dst).name.startswith("."):
            shutil.copytree(src, dst)
            receipt_path = Path(dst) / "RENDER_RECEIPT.json"
            assert receipt_path.is_file(), "cache directory is visible before its receipt"
            receipt = json.loads(receipt_path.read_text())
            receipt["generated_at_utc"] = "winner"
            receipt_path.write_text(json.dumps(receipt))
        return replace(src, dst, *positional, **keywords)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", publish_winner_first)
        result = VcRenderTifxyzRenderer().render(*args)

    assert result.cache_hit
    assert result.receipt["generated_at_utc"] == "winner"
    assert list(args[-1].render_cache.iterdir()) == [result.path]


def test_render_replaces_entry_without_receipt(tmp_path, mesh, ct):
    args = _render_cache_fixture(tmp_path, mesh, ct)
    first = VcRenderTifxyzRenderer().render(*args)
    (first.path / "RENDER_RECEIPT.json").unlink()  # incomplete entry, as older versions could leave

    again = VcRenderTifxyzRenderer().render(*args)
    assert not again.cache_hit
    assert again.path == first.path
    assert (again.path / "RENDER_RECEIPT.json").is_file()
    assert VcRenderTifxyzRenderer().render(*args).cache_hit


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


def _set_ct(ct: Path, value: int) -> None:
    """Overwrite level 0 in place. The .zarray and the size of every chunk stay the same, and so does the
    time of the folder, as in published scans, whose chunks lie in nested folders."""
    folder = (ct / "0").stat()
    zarr.open_group(str(ct), mode="r+")["0"][:] = value
    for chunk in (ct / "0").rglob("*"):
        if chunk.is_file() and chunk.name != ".zarray":
            # a visibly later write even on a coarse clock; a rewrite within one tick is not detected
            os.utime(chunk, ns=(chunk.stat().st_atime_ns, chunk.stat().st_mtime_ns + 10**9 + value))
    os.utime(ct / "0", ns=(folder.st_atime_ns, folder.st_mtime_ns))


@pytest.fixture
def render(tmp_path, mesh):
    """Render ``ct`` with one shared cache; returns the first voxel (0 + the CT's value) and the result."""
    binary = _fake_renderer(tmp_path)

    def run(ct: Path, voxel_um: float = 2.4, cache: str = "render-cache"):
        profile = get_profile("ink_9um@scrollprize-seed43-step75000")
        ctx = RunContext(render_cache=tmp_path / cache)
        spec = RenderSpec(num_slices=4, renderer=binary)
        segment = Segment(
            id="t", root=tmp_path, surface_mesh=mesh, ct=ct, pixel_um=(voxel_um,) * 3, render=spec
        )
        rendered = VcRenderTifxyzRenderer().render(segment, spec, profile, ctx)
        return int(zarr.open_group(str(rendered.path), mode="r")["0"][0, 0, 0]), rendered

    return run


def _two_cts(ct: Path) -> tuple[Path, Path]:
    other = ct.with_name("other-ct")
    shutil.copytree(ct, other)
    _set_ct(ct, 10)
    _set_ct(other, 200)
    assert (ct / "0" / ".zarray").read_bytes() == (other / "0" / ".zarray").read_bytes()
    return ct, other


def test_a_ct_changed_in_place_is_rendered_again(render, ct):
    _set_ct(ct, 10)
    assert render(ct)[0] == 10
    _set_ct(ct, 200)
    value, rendered = render(ct)
    assert (value, rendered.cache_hit) == (200, False)
    assert render(ct)[1].cache_hit is True


def test_a_level_0_symlink_pointed_at_another_ct_is_rendered_again(render, ct, tmp_path):
    first, second = _two_cts(ct)
    linked = tmp_path / "linked-ct"
    linked.mkdir()
    shutil.copy(first / ".zgroup", linked / ".zgroup")
    try:
        (linked / "0").symlink_to(first / "0", target_is_directory=True)
    except OSError:
        pytest.skip("cannot create symlinks here")
    assert render(linked)[0] == 10
    for chunk in (first / "0").rglob("*"):  # same names, sizes and times: only the link target tells them apart
        os.utime(second / chunk.relative_to(first), ns=(chunk.stat().st_atime_ns, chunk.stat().st_mtime_ns))
    (linked / "0").unlink()
    (linked / "0").symlink_to(second / "0", target_is_directory=True)
    assert render(linked)[0] == 200


def test_a_changed_mesh_mask_is_rendered_again(render, ct, mesh):
    _set_ct(ct, 10)
    shape = tifffile.imread(mesh / "x.tif").shape
    assert render(ct)[0] == 10
    tifffile.imwrite(mesh / "mask.tif", np.full(shape, 255, dtype=np.uint8))
    assert render(ct)[0] == 10
    mask = np.full(shape, 255, dtype=np.uint8)
    mask[0] = 0
    tifffile.imwrite(mesh / "mask.tif", mask)
    assert render(ct)[0] == 0


def test_files_the_renderer_does_not_read_keep_the_cache(render, ct):
    _set_ct(ct, 10)
    render(ct)
    (ct / "1").mkdir()
    (ct / "1" / ".zarray").write_text("{}")
    (ct / "notes.txt").write_text("x")
    assert render(ct)[1].cache_hit is True
