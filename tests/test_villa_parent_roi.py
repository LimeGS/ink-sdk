from dataclasses import replace
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest
import tifffile
import zarr

from ink_sdk.adapters.ink9um import Ink9umAdapter
from ink_sdk.contracts import RunContext, Segment
from ink_sdk.errors import IncompatibleScaleError, InkSDKError, ValidationError
from ink_sdk.io import write_zarr
from ink_sdk.prepare import prepare_input
from ink_sdk.profiles import ModelProfile
from ink_sdk.registry import get_profile
from ink_sdk.runner import infer


@pytest.fixture
def reader_v3_run(tmp_path, monkeypatch):
    profile = get_profile("ink_9um@reader-v3")
    origin_crop = (3, 12, 2, 11)
    data = np.arange(17 * 24 * 32, dtype=np.uint8).reshape((17, 24, 32))
    parent = write_zarr(tmp_path / "parent.zarr", data)
    prepared = prepare_input(parent, profile, source_um=9.36, roi=origin_crop, villa_parent_roi=True)
    assert prepared.path == parent
    assert prepared.origin_px == (2, 3)
    np.testing.assert_array_equal(prepared.array, data[:, 3:12, 2:11])
    np.testing.assert_array_equal(prepared.valid, data[:, 3:12, 2:11].any(axis=0))

    villa = tmp_path / "villa"
    entry = villa / "vesuvius/src/vesuvius/ink_detection/inference/infer.py"
    entry.parent.mkdir(parents=True)
    entry.write_text('parser.add_argument("--roi", nargs=4)\n')
    monkeypatch.setattr(ModelProfile, "verify_checkpoint", lambda self, models: tmp_path / "v3.pth")
    monkeypatch.setattr("ink_sdk.adapters.ink9um._loader_args", lambda *args: [])
    calls = []
    sidecar_overrides = {}

    def fake_run(command, **kwargs):
        if command[0] == "git":
            return subprocess.CompletedProcess(command, 0, "test-revision\n", "")
        calls.append(command)
        out = Path(command[5])
        shape_yx = (9, 9) if "--roi" in command else zarr.open_group(command[3], mode="r")["0"].shape[1:]
        for path, direction, value in (
            (out, "forward", 127),
            (out.with_name("ink_reverse.tif"), "reverse", 33),
        ):
            options = sidecar_overrides.get(direction, {})
            tifffile.imwrite(path, np.full(options.get("shape", shape_yx), value, np.uint8))
            if "--roi" in command and not options.get("skip"):
                metadata = {
                    "input": command[3],
                    "parent_grid_retained": True,
                    "parent_shape_yx": list(data.shape[1:]),
                    "roi_row_start_stop_col_start_stop": list(origin_crop),
                    "direction": direction,
                    **options.get("metadata", {}),
                }
                path.with_suffix(".tif.roi.json").write_text(
                    options.get("text", json.dumps(metadata)), encoding="utf-8"
                )
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    ctx = RunContext(villa=villa, workdir=tmp_path, roi=origin_crop, villa_parent_roi=True)
    return parent, profile, prepared, ctx, calls, sidecar_overrides, entry


@pytest.mark.parametrize("profile_id", ["ink_9um@reader-v3", "ink_9um@jeff-0846a-sub8"])
def test_reader_v3_sends_parent_and_official_roi(reader_v3_run, profile_id, tmp_path, monkeypatch):
    parent, _, _, ctx, calls, _, _ = reader_v3_run
    segment = Segment("example", tmp_path, surface_volume=parent, pixel_um=(9.36,) * 3)
    monkeypatch.setattr(Ink9umAdapter, "check", lambda *args: [])
    result = infer(segment, get_profile(profile_id), replace(ctx, on_degenerate="warn"))
    assert calls[0][3] == str(parent)
    ix = calls[0].index("--roi")
    assert calls[0][ix + 1 : ix + 5] == ["3", "12", "2", "11"]
    assert set(result.maps) == {"forward", "reverse", "mean"}
    assert result.maps["forward"].shape == (9, 9)


def test_parent_roi_rejects_other_profiles_and_adapters(reader_v3_run, tmp_path):
    parent, _, _, ctx, calls, _, _ = reader_v3_run
    segment = Segment("example", tmp_path, surface_volume=parent, pixel_um=(9.36,) * 3)
    jeff = get_profile("ink_9um@jeff-0846a-sub8")
    for profile in (get_profile("ink_9um@reader-v4"), jeff.model_copy(update={"adapter": "studio"})):
        with pytest.raises(ValidationError, match="VILLA parent ROI requires"):
            infer(segment, profile, ctx)
    assert not calls


@pytest.mark.parametrize("roi,shape_yx", [(None, (24, 32)), ((3, 12, 2, 11), (9, 9))])
def test_default_full_and_precropped_roi(reader_v3_run, roi, shape_yx):
    parent, profile, _, ctx, calls, _, _ = reader_v3_run
    prepared = prepare_input(parent, profile, source_um=9.36, roi=roi, cache_dir=ctx.workdir)
    default = Ink9umAdapter().run(prepared, profile, replace(ctx, roi=roi, villa_parent_roi=False))
    assert "--roi" not in calls[0]
    assert (Path(calls[0][3]) == parent) == (roi is None)
    assert default.maps["forward"].shape == shape_yx


@pytest.mark.parametrize(
    "direction,options,error",
    [
        ("forward", {"skip": True}, "readable ROI sidecar"),
        ("forward", {"text": "invalid JSON"}, "readable ROI sidecar"),
        ("forward", {"text": "[]"}, "JSON object"),
        ("forward", {"metadata": {"roi_row_start_stop_col_start_stop": [4, 13, 2, 11]}}, "roi_row_start"),
        ("forward", {"metadata": {"roi_row_start_stop_col_start_stop": [3, 12, 2, 10]}}, "roi_row_start"),
        ("forward", {"metadata": {"parent_shape_yx": [32, 24]}}, "parent_shape_yx"),
        ("forward", {"metadata": {"input": "other-parent.zarr"}}, "different parent Zarr"),
        ("forward", {"metadata": {"parent_grid_retained": False}}, "parent grid alignment"),
        ("reverse", {"skip": True}, "ink_reverse.tif"),
        ("reverse", {"metadata": {"direction": "forward"}}, "direction"),
        ("reverse", {"shape": (9, 8)}, "reverse map"),
    ],
)
def test_parent_roi_fails_if_output_conflicts_with_request(reader_v3_run, direction, options, error):
    _, profile, prepared, ctx, _, overrides, _ = reader_v3_run
    adapter = Ink9umAdapter()
    adapter.run(prepared, profile, ctx)  # Old sidecars from a successful run cannot be reused.
    overrides[direction] = options
    with pytest.raises(InkSDKError, match=error):
        adapter.run(prepared, profile, ctx)


def test_parent_roi_rejects_unsupported_villa_and_missing_parent(reader_v3_run, tmp_path):
    parent, profile, prepared, ctx, calls, _, entry = reader_v3_run
    entry.write_text("")
    segment = Segment("example", tmp_path, surface_volume=parent, pixel_um=(9.36,) * 3)
    issues = Ink9umAdapter().check(segment, profile, ctx)
    assert any(issue.code == "villa-roi" for issue in issues)
    with pytest.raises(InkSDKError, match="requires the original Zarr and a VILLA --roi CLI"):
        Ink9umAdapter().run(prepared, profile, ctx)
    assert not calls
    with pytest.raises(ValidationError, match="complete --surface-volume"):
        infer(replace(segment, surface_volume=None), profile, ctx)
    with pytest.raises(ValidationError, match="complete --surface-volume"):
        infer(segment, profile, replace(ctx, roi=None))


@pytest.mark.parametrize("attrs", [{"origin_px": [2, 0]}, {"ink_sdk_scale_plan": {}},
                                    {"ink_sdk_render": {}}, {"roi": [0, 24, 0, 32]}])
def test_reader_v3_rejects_known_crop_as_parent(tmp_path, attrs):
    profile = get_profile("ink_9um@reader-v3")
    parent = write_zarr(tmp_path / "crop.zarr", np.ones((17, 24, 32), np.uint8),
                        attrs=attrs)
    with pytest.raises(ValidationError, match="known cropped"):
        prepare_input(parent, profile, source_um=9.36, roi=(3, 12, 2, 11), villa_parent_roi=True)


@pytest.mark.parametrize("roi", [(-1, 12, 2, 11), (3, 24, 2, 33), (3, 3, 2, 11)])
def test_parent_roi_must_be_inside_canvas(tmp_path, roi):
    parent = write_zarr(tmp_path / "parent.zarr", np.ones((17, 24, 32), np.uint8))
    with pytest.raises(IncompatibleScaleError, match="outside map"):
        prepare_input(parent, get_profile("ink_9um@reader-v3"), source_um=9.36, roi=roi, villa_parent_roi=True)
