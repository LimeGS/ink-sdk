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
from ink_sdk.ct_copy import copy_ct_for_mesh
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
arr = ((arr.astype(np.int64) + int(zarr.open_group(a.v, mode="r")["0"][0, 0, 0])) % 256).astype(np.uint8)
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


def test_render_help_accepts_undecodable_output(tmp_path, mesh, ct, monkeypatch):
    binary = _fake_renderer(tmp_path)
    marker = "if '--help' in sys.argv: os.write(1, b'\\xff\\n')"
    binary.write_text(FAKE.replace("a = p.parse_args()", marker + "\n" + "a = p.parse_args()"))
    log = tmp_path / "argv.log"
    monkeypatch.setenv("FAKE_RENDER_LOG", str(log))
    profile = get_profile("ink_9um@scrollprize-seed43-step75000")
    ctx = RunContext(renderer=binary, cache_dir=tmp_path / "cache", workdir=tmp_path / "work")
    segment = build_segment(profile=profile, ctx=ctx, tifxyz=mesh, ct=ct, force_render=True)
    segment = with_render_spec(segment, profile, ctx)
    rendered = VcRenderTifxyzRenderer().render(segment, segment.render, profile, ctx)
    assert rendered.shape_zyx == (68, 8, 8)
    argv = json.loads(log.read_text().splitlines()[0])
    assert "--auto-crop" in argv
    assert "--slice-step" in argv


@pytest.mark.parametrize("stream", [1, 2])
def test_render_failure_preserves_exit_with_undecodable_output(tmp_path, mesh, ct, stream):
    binary = _fake_renderer(tmp_path)
    failure = f"os.write({stream}, b'render failed: \\xff\\n')\nsys.exit(7)"
    binary.write_text(FAKE.replace("a = p.parse_args()", "a = p.parse_args()\n" + failure))
    profile = get_profile("ink_9um@scrollprize-seed43-step75000")
    ctx = RunContext(renderer=binary, cache_dir=tmp_path / "cache", workdir=tmp_path / "work")
    segment = build_segment(profile=profile, ctx=ctx, tifxyz=mesh, ct=ct, force_render=True)
    segment = with_render_spec(segment, profile, ctx)
    with pytest.raises(RenderError, match="failed with exit 7: render failed:"):
        VcRenderTifxyzRenderer().render(segment, segment.render, profile, ctx)


@pytest.mark.parametrize("failure", ["missing_interpreter", "timeout"])
def test_render_subprocess_error(tmp_path, mesh, ct, monkeypatch, failure):
    import subprocess

    binary = _fake_renderer(tmp_path)
    if failure == "missing_interpreter":
        binary.write_text("#!/dev/null/missing-interpreter\n")
        cause = OSError
        message = "could not start"
    else:
        original_run = subprocess.run

        def run(args, **kwargs):
            if "--help" in args:
                return original_run(args, **kwargs)
            raise subprocess.TimeoutExpired(args, kwargs["timeout"])

        monkeypatch.setattr(subprocess, "run", run)
        cause = subprocess.TimeoutExpired
        message = "timed out after 14400 seconds"

    profile = get_profile("ink_9um@scrollprize-seed43-step75000")
    ctx = RunContext(renderer=binary, cache_dir=tmp_path / "cache", workdir=tmp_path / "work")
    segment = build_segment(profile=profile, ctx=ctx, tifxyz=mesh, ct=ct, force_render=True)
    segment = with_render_spec(segment, profile, ctx)
    assert segment.render is not None
    with pytest.raises(RenderError, match=message) as caught:
        VcRenderTifxyzRenderer().render(segment, segment.render, profile, ctx)
    assert str(binary) in str(caught.value)
    assert isinstance(caught.value.__cause__, cause)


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
def render_with_cache(tmp_path, mesh):
    """Render ``ct`` with one shared cache; returns the first voxel and the RenderedVolume."""
    binary = _fake_renderer(tmp_path)

    def run(ct: Path, voxel_um: float = 2.4, surface_mesh: Path | None = None):
        profile = get_profile("ink_9um@scrollprize-seed43-step75000")
        ctx = RunContext(render_cache=tmp_path / "render-cache")
        spec = RenderSpec(num_slices=4, renderer=binary)
        segment = Segment(
            id="t", root=tmp_path, surface_mesh=surface_mesh or mesh, ct=ct, pixel_um=(voxel_um,) * 3, render=spec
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


def test_render_cache_misses_a_ct_changed_in_place(render_with_cache, ct):
    _set_ct(ct, 10)
    assert render_with_cache(ct)[0] == 10
    _set_ct(ct, 200)
    value, rendered = render_with_cache(ct)
    assert (value, rendered.cache_hit) == (200, False)
    assert render_with_cache(ct)[1].cache_hit is True


def test_render_cache_misses_a_level_0_symlink_pointed_at_another_ct(render_with_cache, ct, tmp_path):
    first, second = _two_cts(ct)
    linked = tmp_path / "linked-ct"
    linked.mkdir()
    shutil.copy(first / ".zgroup", linked / ".zgroup")
    try:
        (linked / "0").symlink_to(first / "0", target_is_directory=True)
    except OSError:
        pytest.skip("cannot create symlinks here")
    assert render_with_cache(linked)[0] == 10
    for chunk in (first / "0").rglob("*"):  # same names, sizes and times: only the link target tells them apart
        os.utime(second / chunk.relative_to(first), ns=(chunk.stat().st_atime_ns, chunk.stat().st_mtime_ns))
    (linked / "0").unlink()
    (linked / "0").symlink_to(second / "0", target_is_directory=True)
    value, rendered = render_with_cache(linked)
    assert (value, rendered.cache_hit) == (200, False)


def test_render_cache_keys_on_the_mesh_mask(render_with_cache, ct, mesh):
    _set_ct(ct, 10)
    shape = tifffile.imread(mesh / "x.tif").shape
    value, unmasked = render_with_cache(ct)
    assert (value, unmasked.cache_hit) == (10, False)
    tifffile.imwrite(mesh / "mask.tif", np.full(shape, 255, dtype=np.uint8))
    value, rendered = render_with_cache(ct)
    assert (value, rendered.cache_hit) == (10, False)
    assert render_with_cache(ct)[1].cache_hit is True  # an unchanged mask keeps the cache
    mask = np.full(shape, 255, dtype=np.uint8)
    mask[0] = 0
    tifffile.imwrite(mesh / "mask.tif", mask)
    value, rendered = render_with_cache(ct)
    assert (value, rendered.cache_hit) == (0, False)
    # Removing the mask returns to the key of the unmasked render, which is still valid.
    (mesh / "mask.tif").unlink()
    value, rendered = render_with_cache(ct)
    assert (value, rendered.cache_hit, rendered.path) == (10, True, unmasked.path)


def test_render_cache_ignores_files_the_renderer_does_not_read(render_with_cache, ct):
    _set_ct(ct, 10)
    render_with_cache(ct)
    (ct / "1").mkdir()
    (ct / "1" / ".zarray").write_text("{}")
    (ct / "notes.txt").write_text("x")
    assert render_with_cache(ct)[1].cache_hit is True


@pytest.mark.parametrize("separator", ["/", "."])
def test_render_cache_misses_after_ct_copy_is_widened_into_the_same_out(render_with_cache, tmp_path, separator):
    """ct-copy at margin 0, render, ct-copy again with a wider margin into the same --out, render."""
    source = zarr.open_array(
        str(tmp_path / "source.zarr"), mode="w", zarr_format=2, shape=(48, 40, 40), chunks=(8, 8, 8),
        dtype="u1", dimension_separator=separator,
    )
    source[:] = 9
    # A 6 x 6 patch inside chunk (1, 1, 1) only: margin 0 leaves out chunk (0, 0, 0), which the fake renderer
    # reads; margin 4 copies it.
    patch = tmp_path / "patch"
    patch.mkdir()
    grid = np.arange(8, 14, dtype=np.float32)
    tifffile.imwrite(patch / "x.tif", np.tile(grid, (6, 1)))
    tifffile.imwrite(patch / "y.tif", np.tile(grid[:, None], (1, 6)))
    tifffile.imwrite(patch / "z.tif", np.full((6, 6), 8.0, dtype=np.float32))
    (patch / "meta.json").write_text(json.dumps({"format": "tifxyz"}))
    out = tmp_path / "copied.zarr"

    def copy(margin: int) -> None:
        copy_ct_for_mesh(patch, out, source=str(tmp_path / "source.zarr"), voxel_um=2.4, margin=margin)

    copy(0)
    narrow, rendered = render_with_cache(out, surface_mesh=patch)
    assert rendered.cache_hit is False
    copy(0)  # a complete copy run again leaves level 0 untouched
    assert render_with_cache(out, surface_mesh=patch)[1].cache_hit is True
    copy(4)
    wide, rendered = render_with_cache(out, surface_mesh=patch)
    assert rendered.cache_hit is False
    assert (wide - narrow) % 256 == 9  # chunk (0, 0, 0) now holds the source's 9, not the fill value 0
    assert render_with_cache(out, surface_mesh=patch)[1].cache_hit is True


def test_orientation_with_umbilicus_matches_vc3d_normal_sign(tmp_path):
    from ink_sdk.renderers.vc_render_tifxyz import _orientation

    # Cylinder around (200, 200) with increasing col -> theta, increasing row -> z.
    # For this parameterization, dc x dr points radially outward (away from umbilicus).
    h, w, radius, centre = 20, 20, 100.0, 200.0
    th = np.arange(w) * 0.02
    z = 10.0 + np.arange(h) * 2.0
    T, Z = np.meshgrid(th, z)
    X, Y = centre + radius * np.cos(T), centre + radius * np.sin(T)
    m = tmp_path / "cyl"
    m.mkdir()
    for axis, arr in zip("xyz", (X, Y, Z)):
        tifffile.imwrite(m / f"{axis}.tif", arr.astype(np.float32))
    umb = tmp_path / "umb.json"
    umb.write_text(json.dumps({"control_points": [{"x": centre, "y": centre, "z": 0.0}, {"x": centre, "y": centre, "z": 100.0}]}))
    # Verify actual sign of dc x dr:
    P = np.stack([X, Y, Z], axis=-1)
    n_vc3d = np.cross(P[1:-1, 2:] - P[1:-1, :-2], P[2:, 1:-1] - P[:-2, 1:-1])
    toward = np.stack([centre - X[1:-1, 1:-1], centre - Y[1:-1, 1:-1], np.zeros_like(X[1:-1, 1:-1])], axis=-1)
    vc3d_points_inward = (n_vc3d * toward).sum(-1).mean() > 0

    out_ori = _orientation(m, RenderSpec(orientation="outward", umbilicus=umb))
    in_ori = _orientation(m, RenderSpec(orientation="inward", umbilicus=umb))
    assert out_ori["flip_normals"] is bool(vc3d_points_inward)
    assert in_ori["flip_normals"] is (not bool(vc3d_points_inward))
