from __future__ import annotations

import json

import numpy as np
import pytest

from ink_sdk.liveness import assess_liveness, forward_reverse_asymmetry


def test_alive_map():
    values = np.linspace(0, 1, 10000, dtype=np.float32).reshape(100, 100)
    report = assess_liveness(values, valid=np.ones_like(values, dtype=bool))
    assert report["verdict"] == "ALIVE"
    assert report["metrics"]["valid_pixels"] == 10000


def test_empty_map():
    report = assess_liveness(np.zeros((10, 10), dtype=np.float32))
    assert report["verdict"] == "EMPTY"


def test_degenerate_map():
    values = np.full((100, 100), 0.5, dtype=np.float32)
    report = assess_liveness(values)
    assert report["verdict"] == "DEGENERATE"
    assert "p99-p50" in report["reason"]


def test_valid_mask_excludes_outside_pixels():
    values = np.zeros((20, 20), dtype=np.float32)
    values[:10] = np.linspace(0, 1, 200).reshape(10, 20)
    valid = np.zeros((20, 20), dtype=bool)
    valid[:10] = True
    report = assess_liveness(values, valid=valid)
    assert report["verdict"] == "ALIVE"
    assert report["metrics"]["valid_pixels"] == 200


def test_forward_reverse_asymmetry():
    forward = np.zeros((40, 40), dtype=np.float32)
    reverse = np.zeros((40, 40), dtype=np.float32)
    forward[:20] = 0.8
    reverse[:10] = 0.8
    report = forward_reverse_asymmetry(forward, reverse)
    assert report is not None
    assert report["sustained_above_1_5"] is True


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_pixel_does_not_pass_a_collapsed_map(bad):
    values = np.full((64, 64), 0.01, dtype=np.float32)
    values[3, 3] = bad
    report = assess_liveness(values, valid=np.ones_like(values, dtype=bool))
    assert report["verdict"] == "DEGENERATE"
    assert "1 of 4096 valid pixels are NaN or inf" in report["reason"]
    assert report["metrics"]["nonfinite_pixels"] == 1
    assert report["metrics"]["valid_pixels"] == 4096
    assert all(np.isfinite(v) for v in report["metrics"].values())


def test_nonfinite_pixel_fails_an_otherwise_alive_map():
    values = np.linspace(0, 1, 10000, dtype=np.float32).reshape(100, 100)
    values[50, 50] = np.nan
    report = assess_liveness(values, valid=np.ones_like(values, dtype=bool))
    assert report["verdict"] == "DEGENERATE"
    assert report["reason"] == "1 of 10000 valid pixels are NaN or inf"
    assert report["metrics"]["std"] > 0.2


def test_all_nonfinite_map_is_degenerate():
    values = np.full((8, 8), np.nan, dtype=np.float32)
    report = assess_liveness(values, valid=np.ones_like(values, dtype=bool))
    assert report["verdict"] == "DEGENERATE"
    assert report["metrics"] == {"valid_pixels": 64, "nonfinite_pixels": 64}


def test_nonfinite_outside_valid_mask_is_ignored():
    values = np.linspace(0, 1, 10000, dtype=np.float32).reshape(100, 100)
    values[0] = np.nan
    valid = np.ones_like(values, dtype=bool)
    valid[0] = False
    report = assess_liveness(values, valid=valid)
    assert report["verdict"] == "ALIVE"
    assert report["metrics"]["nonfinite_pixels"] == 0


def test_runner_refuses_map_with_nan_and_writes_strict_json(tmp_path, mesh, ct):
    import tifffile

    from ink_sdk.adapters.base import DummyAdapter
    from ink_sdk.contracts import RawOutput, RunContext
    from ink_sdk.errors import DegenerateMapError
    from ink_sdk.registry import get_profile
    from ink_sdk.renderers.base import DummyRenderer
    from ink_sdk.resolver import build_segment
    from ink_sdk.runner import infer

    class CollapsedNanAdapter(DummyAdapter):
        def run(self, prepared, profile, ctx):
            height, width = prepared.array.shape[1:]
            values = np.full((height, width), 0.01, dtype=np.float32)
            values[0, 0] = np.nan
            return RawOutput(maps={"forward": values}, valid=np.ones((height, width), dtype=bool))

    profile = get_profile("canonical_2um@r152-3ddec-v2-l5-epoch13")
    ctx = RunContext(
        cache_dir=tmp_path / "cache",
        models_dir=tmp_path / "models",
        workdir=tmp_path / "work",
        overwrite=True,
        on_degenerate="fail",
    )
    segment = build_segment(profile=profile, ctx=ctx, tifxyz=mesh, ct=ct, force_render=True)
    out = tmp_path / "out"
    with np.errstate(invalid="raise"), pytest.raises(DegenerateMapError):
        infer(segment, profile, ctx, out_dir=out, adapter=CollapsedNanAdapter(), renderer=DummyRenderer())
    assert (out / "LANE_NOT_USABLE").is_file()
    assert np.isnan(np.load(out / "probability.npy")[0, 0])
    preview = tifffile.imread(out / "preview.tif")
    assert preview[0, 0] == 0
    assert preview[0, 1] == 3

    def reject(token):
        raise ValueError(f"receipt is not strict JSON: {token}")

    receipt = json.loads((out / "INK_SDK_RECEIPT.json").read_text(), parse_constant=reject)
    assert receipt["liveness"]["forward"]["verdict"] == "DEGENERATE"
