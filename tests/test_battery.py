import json
import zlib
from pathlib import Path

import numpy as np

from ink_sdk.battery import plan_battery, png_bytes, run_battery, window
from ink_sdk.registry import get_profile, list_profiles


def test_window_is_centred_and_spaced():
    assert window(65, 17, 0, 1) == list(range(24, 41))
    assert window(65, 17, -8, 1)[0] == 16
    w = window(65, 17, 0, 2)
    assert w[8] == 32 and w[1] - w[0] == 2
    assert window(21, 17, 8, 2) is None          # needs layers outside the volume


def test_plan_skips_profiles_the_scale_does_not_allow():
    cells, skipped = plan_battery(65, 8.64, list_profiles(), (-4, 0, 4), (1, 2), resample_from_um=8.64)
    ran = {c.profile_id for c in cells}
    assert all(p.startswith(("ink_9um", "v8in", "studio")) for p in ran)
    assert any("hecate@9.6um" in s["profile"] for s in skipped)
    assert len(cells) == len(ran) * 3 * 2


def test_plan_without_resample_runs_only_native_8_64_profiles():
    cells, skipped = plan_battery(65, 8.64, list_profiles(), (0,), (1,), resample_from_um=None)
    # Reader V3, dense_native and Rectina m4/m6 are pinned at 9.362 +- 0.75 um, so 8.64 um is native to them;
    # the v8in profiles are pinned at 8.64 +- 0.75 um, Studio and Argus V2/V3 at 9.362 +- 0.75 um; every other profile needs a resample or is skipped
    # (TRACE v3B is pinned at 9.362 +- 0.1 um, as its authors advise).
    native = {"ink_9um@reader-v3", "ink_9um@reader-v4", "ink_9um@dense-native-step016000", "ink_9um@rectina-m4", "ink_9um@rectina-m6", "v8in@ink-8um-v8in",
              "v8in@pherc0306b-ahn-s0", "v8in@pherc0306b-ahn-s1", "v8in@pherc0306b-ahn-s2",
              "studio@softloss-20261023", "studio@softloss-20261023-s32", "ink_9um@argus-v2", "ink_9um@argus-v3",
              "ink_9um@jeff-0846a-sub8", "studio@jeff-0846a-sub8", "studio@jeff-0846a-sub8-s32", "v8in@jeff-0846a-sub8"}
    assert {c.profile_id for c in cells} == native
    assert len(skipped) == len(list_profiles()) - len(native)


def test_default_battery_leaves_out_the_s32_variants(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    import ink_sdk.battery as battery
    from ink_sdk.cli import app

    ids = {p.id for p in battery.default_profiles(list_profiles())}
    assert {"studio@softloss-20261023", "studio@jeff-0846a-sub8"} <= ids
    assert not any(i.endswith("-s32") for i in ids) and len(ids) == len(list_profiles()) - 2

    seen = []
    monkeypatch.setattr(battery, "run_battery", lambda sdk, sv, um, profiles, *a, **k: seen.append(profiles) or {})
    volume = tmp_path / "sv.npy"
    np.save(volume, np.full((28, 32, 32), 100, dtype=np.uint8))
    base = ["battery", "--surface-volume", str(volume), "--voxel-um", "9.366", "--out", str(tmp_path / "out")]
    assert CliRunner().invoke(app, base).exit_code == 0
    assert CliRunner().invoke(app, base + ["-p", "studio@softloss-20261023-s32"]).exit_code == 0
    assert {p.id for p in seen[0]} == ids
    assert [p.id for p in seen[1]] == ["studio@softloss-20261023-s32"]


def test_timesformer_battery_skips_steps_that_change_depth_spacing():
    profiles = [get_profile(identifier) for identifier in (
        "timesformer@gp-scroll1", "timesformer@large-scroll1", "timesformer@scroll5",
    )]
    cells, skipped = plan_battery(65, 7.91, profiles, (-4, 0, 4), (0, 1, 2), resample_from_um=None)
    assert len(cells) == 9 and {c.step for c in cells} == {1}
    assert all(c.layers == tuple(range(19 + c.centre, 45 + c.centre)) for c in cells)
    assert len(skipped) == 18 and {s["step"] for s in skipped} == {0, 2}
    assert {s["profile"] for s in skipped} == {p.id for p in profiles}
    assert all("step 1" in s["reason"] and "spacing" in s["reason"] for s in skipped)


def test_reader_v3_profile_matches_its_checkpoint_config():
    from ink_sdk.registry import get_profile
    p = get_profile("ink_9um@reader-v3")
    assert p.adapter == "ink9um" and p.input.depth == 17 and p.input.tile == 384
    assert p.checkpoint.sha256.startswith("ea405417") and p.checkpoint.bytes == 138379659


def test_reader_v4_profile_matches_its_checkpoint_config():
    from ink_sdk.registry import get_profile
    p = get_profile("ink_9um@reader-v4")
    assert p.adapter == "ink9um" and p.input.depth == 17 and p.input.tile == 384
    assert p.checkpoint.sha256.startswith("d3bf96b9") and p.checkpoint.bytes == 138383307
    assert p.output.no_ink_floor == 0.25 and p.output.floor_provenance == "checkpoint-config"


def test_png_is_valid():
    data = png_bytes(np.zeros((3, 4, 3), np.uint8))
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    ihdr = data[8 + 8: 8 + 8 + 13]
    assert int.from_bytes(ihdr[:4], "big") == 4 and int.from_bytes(ihdr[4:8], "big") == 3
    assert zlib.crc32(data[12:12 + 17]) & 0xFFFFFFFF == int.from_bytes(data[29:33], "big")


def test_plan_pools_depth_at_source_scale():
    # 2.4 um source pooled 4x for the 9 um models: the window must be depth x 4 source layers.
    cells, skipped = plan_battery(65, 2.399, list_profiles(), (0,), (1,), resample_from_um=None)
    by = {c.profile_id: c for c in cells}
    assert len(by["hecate@9.6um"].layers) == 16 * 4          # 64 of 65 layers
    assert len(by["hecate@2.4um"].layers) == 64
    assert not any(p.startswith("ink_9um") for p in by)        # 17 x 4 = 68 > 65
    assert any("17 x pool 4" in s["reason"] for s in skipped)


def test_a_second_battery_in_the_same_folder_reads_its_own_volume(tmp_path):
    import zarr

    from ink_sdk.adapters.base import BaseAdapter
    from ink_sdk.contracts import RawOutput, RunContext
    from ink_sdk.runner import infer

    class LayerMean(BaseAdapter):
        name = "ink9um"

        def run(self, prepared, profile, ctx):
            return RawOutput(maps={"forward": np.asarray(prepared.array, np.float32).mean(0) / 255.0},
                             valid=prepared.valid)

    class SDK:
        def infer(self, seg, profile, out_dir, ctx):
            return infer(seg, profile, ctx, out_dir=out_dir, adapter=LayerMean())

    def volume(name, stripes):
        yy, xx = np.mgrid[0:64, 0:64]
        image = 128 + 100 * np.sin((xx if stripes == "vertical" else yy) / 4.0)
        group = zarr.open_group(str(tmp_path / name), mode="w", zarr_format=2)
        group.create_array("0", shape=(41, 64, 64), dtype="u1", chunks=(41, 32, 32))
        group["0"][:] = np.repeat(image[None], 41, 0).clip(1, 255).astype(np.uint8)
        return tmp_path / name

    ctx = RunContext(cache_dir=tmp_path / "cache", models_dir=tmp_path / "models", overwrite=True, on_degenerate="warn")
    out = tmp_path / "battery"
    for source in (volume("a.zarr", "vertical"), volume("b.zarr", "horizontal")):
        run_battery(SDK(), source, 9.362, [get_profile("ink_9um@reader-v3")], out, ctx, centres=(0,), steps=(1,),
                    say=lambda message: None)
    cell = json.loads((out / "BATTERY.json").read_text())["cells"][0]
    got = np.load(Path(cell["dir"]) / "probability.npy")
    expected = np.asarray(zarr.open_group(str(tmp_path / "b.zarr"), mode="r")["0"], np.float32)[12:29].mean(0) / 255
    assert np.corrcoef(got.ravel(), expected.ravel())[0, 1] > 0.99


def test_windows_of_the_same_model_depth_but_different_pooling_do_not_share_a_file(tmp_path):
    # At 2.4 um, hecate@9.6um pools Z by 4, so its 16-layer input is cut from 64 source layers. A 2.4 um
    # profile with depth 16 (one from INK_SDK_PROFILES, say) runs natively on 16 layers. Both cells are
    # centre 0, step 1, so a window file named by model depth alone hands one profile the other's layers.
    from types import SimpleNamespace

    from ink_sdk.contracts import RunContext
    from ink_sdk.io import open_volume_array

    native16 = get_profile("hecate@2.4um")
    native16 = native16.model_copy(update={"id": "hecate@2.4um-d16",
                                           "input": native16.input.model_copy(update={"depth": 16})})
    pooled = get_profile("hecate@9.6um")
    seen = {}

    class SDK:
        def infer(self, seg, profile, out_dir, ctx):
            arr = open_volume_array(seg.surface_volume)
            seen[profile.id] = (arr.shape[0], int(arr[0, 0, 0]))
            return SimpleNamespace(primary="forward", receipt={})

    volume = tmp_path / "sv.npy"
    np.save(volume, np.repeat(np.arange(65, dtype=np.uint8)[:, None, None], 8, 1).repeat(8, 2))
    for order in ([pooled, native16], [native16, pooled]):
        seen.clear()
        report = run_battery(SDK(), volume, 2.399, order, tmp_path / "out", RunContext(device="cpu"),
                             centres=(0,), steps=(1,), thresholds=(0.5,), thumb_px=8, say=lambda message: None)
        rows = {r["profile"]: r for r in report["cells"]}
        assert rows[pooled.id]["layers"] == list(range(0, 64)) and seen[pooled.id] == (64, 0)
        assert rows[native16.id]["layers"] == list(range(24, 40)) and seen[native16.id] == (16, 24)


def test_battery_page_renders_summary_failures_and_escapes(tmp_path):
    from ink_sdk.battery import to_html

    report = {
        "surface_volume": "/data/seg<1>/sv.zarr", "pixel_um": 9.366, "layers": 28, "centres": [0], "steps": [1],
        "runtime_seconds": 12.0, "images": {}, "non_claims": ["not OCR"],
        "cells": [
            {"profile": "a@x", "centre": 0, "step": 1, "ok": True, "liveness": "ALIVE", "p99": 0.7},
            {"profile": "b@y", "centre": 0, "step": 1, "ok": False, "error": "Boom <bad>"},
        ],
        "skipped": [{"profile": "c@z", "reason": "scale"}],
        "ensemble": {"reading_side": "reverse", "blind_side": "forward", "steps": {"1": {
            "profiles": ["a@x", "b@y"], "centres": [0],
            "images": {"c+0": "ensemble/step1/r.png", "c+0_blind": "ensemble/step1/b.png"}}}},
    }
    page = to_html(report, tmp_path)
    assert "seg&lt;1&gt;" in page and "Boom &lt;bad&gt;" in page and "<bad>" not in page
    assert "FAILED" in page and "ALIVE" in page and "not OCR" in page
    assert 'href="#ensemble"' in page and 'src="ensemble/step1/b.png"' in page
    assert "reading side · reverse" in page and "blind side · forward" in page


def test_failed_cells_are_reported_and_the_cli_exits_2(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from typer.testing import CliRunner

    import ink_sdk.battery as battery
    from ink_sdk.cli import app
    from ink_sdk.contracts import RunContext
    from ink_sdk.errors import ValidationError

    class HalfSDK:
        def infer(self, segment, profile, out_dir, ctx):
            if profile.adapter == "v8in":
                raise ValidationError("the v8-in lane needs predict.py\nsecond line")
            return SimpleNamespace(primary="forward", receipt={})

    volume = tmp_path / "sv.npy"
    np.save(volume, np.full((28, 32, 32), 100, dtype=np.uint8))
    profiles = [get_profile("studio@softloss-20261023"), get_profile("v8in@ink-8um-v8in")]
    lines = []
    report = battery.run_battery(HalfSDK(), volume, 9.366, profiles, tmp_path / "out", RunContext(device="cpu"),
                                 centres=(0,), steps=(1,), thresholds=(0.5,), thumb_px=16, say=lines.append)
    assert [c["ok"] for c in report["cells"]] == [True, False]
    assert report["skipped"] == []
    assert report["failed"] == [{"profile": "v8in@ink-8um-v8in", "centre": 0, "step": 1,
                                 "reason": "ValidationError: the v8-in lane needs predict.py\nsecond line"}]
    assert "[2/2] v8in@ink-8um-v8in c+0_s1 FAILED: ValidationError: the v8-in lane needs predict.py" in lines
    assert any(line.startswith("battery: 1 of 2 cells failed (v8in@ink-8um-v8in)") for line in lines)

    monkeypatch.setattr(battery, "run_battery", lambda *a, **k: report)
    result = CliRunner().invoke(app, ["battery", "--surface-volume", str(volume), "--voxel-um", "9.366",
                                      "--out", str(tmp_path / "out")])
    assert result.exit_code == 2 and "1 of 2 battery cells failed" in result.output
    report["failed"] = []
    assert CliRunner().invoke(app, ["battery", "--surface-volume", str(volume), "--voxel-um", "9.366",
                                    "--out", str(tmp_path / "out")]).exit_code == 0
