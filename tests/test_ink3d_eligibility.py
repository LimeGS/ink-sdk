"""CPU-only tests for the 3D Ink Detection Prize eligibility check. No weights, GPU or scroll data."""
from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from ink_sdk.cli import app
from ink_sdk.ink3d_eligibility import (
    RULES_URL,
    VOLUMES,
    check_profile,
    check_region,
    check_regions,
    grand_prize_volume,
    normalise_region,
    read_regions,
    registration,
    reserved_start,
)
from ink_sdk.registry import get_profile
from ink_sdk.runner import _ink3d_eligibility

runner = CliRunner()
P1447 = "20250521151220"  # listed 8.64 um volume of PHerc1447, z size 24297
START = 16198  # floor(2 * 24297 / 3)
OTHER = "20990101000000"


def _status(**region):
    return check_region(region)["status"]


def test_listed_volumes_and_reserved_start():
    assert len(VOLUMES) == 13
    assert {v["scroll"] for v in VOLUMES.values()} == {
        "PHerc0125", "PHerc0191", "PHerc0211", "PHerc0257", "PHerc0268", "PHerc0358", "PHerc0800",
        "PHerc0813", "PHerc0826", "PHerc1203", "PHerc1218", "PHerc1447", "PHerc1545",
    }
    assert reserved_start(24297) == START
    assert reserved_start(3) == 2 and reserved_start(4) == 2
    for v in VOLUMES.values():
        z0, z = v["reserved_z"]
        assert z - z0 >= z / 3 > z - z0 - 1
        assert RULES_URL in v["source"] and ".zarray" in v["source"]
    assert grand_prize_volume("PHerc. 1447")["volume_id"] == P1447
    assert grand_prize_volume("PHerc0139") is None


def test_non_grand_prize_scroll_is_clear_and_missing_coordinates_unknown():
    assert _status(scroll="PHerc0139", z_range=[0, 99999]) is False
    assert _status(scroll="PHerc0343P") is False
    unknown = check_region({"scroll": "PHerc1447"})
    assert unknown["status"] is None and "no coordinates" in unknown["note"]
    assert check_region({"scroll": "PHerc1447", "z_range": [0, 10]})["status"] is None  # no volume id
    assert check_region({})["status"] is None


def test_z_range_is_half_open_at_the_boundary():
    below = check_region({"scroll": "PHerc1447", "volume_id": P1447, "z_range": [100, START]})
    assert below["status"] is False and below["margin_slices"] == 0
    touch = check_region({"scroll": "PHerc1447", "volume_id": P1447, "z_range": [100, START + 1]})
    assert touch["status"] is True and touch["overlap_slices"] == 1
    inside = check_region({"scroll": "PHerc1447", "volume_id": P1447, "z_range": "20000,30000"})
    assert inside["status"] is True and inside["overlap_slices"] == 24297 - 20000


def test_a_region_beyond_the_volume_is_flagged_for_a_second_look():
    beyond = check_region({"scroll": "PHerc1447", "volume_id": P1447, "z_range": [30000, 31000]})
    assert beyond["status"] is True and beyond["overlap_slices"] == 0 and "check the coordinates" in beyond["note"]
    below = check_region({"scroll": "PHerc1447", "volume_id": P1447, "z_range": [-10, 5]})
    assert below["status"] is False and "check the coordinates" in below["note"]


def test_bbox_is_inclusive_and_levels_scale():
    box = lambda z: [[0, 0, 10.0], [5, 5, z]]  # noqa: E731
    assert _status(scroll="PHerc1447", volume_id=P1447, bbox_xyz=box(START - 0.5)) is False
    assert _status(scroll="PHerc1447", volume_id=P1447, bbox_xyz=box(START)) is True
    # level 2: z index 4049 covers level-0 slices 16196..16199
    assert _status(scroll="PHerc1447", volume_id=P1447, level=2, z_range=[4000, 4049]) is False
    assert _status(scroll="PHerc1447", volume_id=P1447, level=2, z_range=[4000, 4050]) is True
    assert _status(scroll="PHerc1447", volume_id=P1447, level=2, bbox_xyz=[[0, 0, 1], [1, 1, 4049]]) is True
    with pytest.raises(ValueError):
        normalise_region({"scroll": "PHerc1447", "z_range": [5, 5]})


def _catalog(shift_z: float, src=OTHER, dst=P1447):
    return {"samples": {"PHerc1447": {"sample": {"properties": {"volume_transforms": [
        {"from_volume_id": src, "transforms": [
            {"to_volume_id": dst, "matrix": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, shift_z]]}]}]}}}}}


def test_another_volume_needs_a_registration():
    region = {"scroll": "PHerc1447", "volume_id": OTHER, "bbox_xyz": [[0, 0, 10000], [10, 10, 12000]]}
    no_cat = check_region(region)
    assert no_cat["status"] is None and "registration" in no_cat["note"]
    assert check_region(region, {"samples": {}})["status"] is None
    shifted = check_region(region, _catalog(5000.0))
    assert shifted["status"] is True and shifted["z_in_listed_volume"] == [15000, 17001]
    assert "registered" in shifted["frame"]
    # only the reverse registration is published: it is inverted
    reverse = check_region(region, _catalog(-5000.0, src=P1447, dst=OTHER))
    assert reverse["status"] is True and reverse["z_in_listed_volume"] == [15000, 17001]
    assert check_region(region, _catalog(0.0))["status"] is False
    z_only = {"scroll": "PHerc1447", "volume_id": OTHER, "z_range": [0, 10]}
    assert check_region(z_only, _catalog(0.0))["status"] is None
    assert registration(_catalog(1.0), "PHerc0139", OTHER, P1447) is None


def test_tifxyz_meta_and_files(tmp_path):
    seg = tmp_path / "20260928183143-on-20250521151220-8.64um.tifxyz"
    seg.mkdir()
    (seg / "meta.json").write_text(json.dumps({"bbox": [[1, 2, 11004.9], [3, 4, 14497.9]], "format": "tifxyz"}))
    region = normalise_region({"scroll": "PHerc1447", "tifxyz_meta": str(seg / "meta.json")})
    assert region["volume_id"] == P1447 and (region["z0"], region["z1"]) == (11004, 14498)
    assert check_region(region)["margin_slices"] == START - 14498

    (tmp_path / "regions.json").write_text(json.dumps({"regions": [
        {"scroll": "PHerc1447", "tifxyz_meta": f"{seg.name}/meta.json"},
        {"scroll": "PHerc0139", "segment": "20250108000005-w030"},
    ]}))
    clear = check_regions(read_regions(tmp_path / "regions.json"))
    assert clear["status"] is False and clear["counts"]["clear"] == 2

    (tmp_path / "regions.csv").write_text(
        "scroll,volume_id,z_range,note\n"
        "PHerc1447,20250521151220,100 200,ok\n"
        "PHerc0800,,,no coordinates\n"
        "PHerc0800,20250521135224,20000 20100,top\n"
    )
    mixed = check_regions(read_regions(tmp_path / "regions.csv"))
    assert [v["status"] for v in mixed["regions"]] == [False, None, True]
    assert mixed["status"] is True
    assert check_regions(read_regions(tmp_path / "regions.csv")[:2])["status"] is None
    assert check_regions([])["status"] is None


def test_profiles_walk_lineage_and_teachers():
    ahn = check_profile("v8in@pherc0306b-ahn-s0")
    own = ahn["models"][0]
    assert own["status"] is False and own["grand_prize_scrolls"] == ["PHerc1447"]
    assert [r["margin_slices"] for r in own["regions"]] == [START - 14498, START - 14499]
    roles = {m["model"]: m["role"] for m in ahn["models"]}
    assert roles["domenicor046/reader-v2"].startswith("teacher of")
    assert ahn["status"] is None  # Reader v2's training list is not read
    assert check_profile("ink_9um@reader-v3")["status"] is False
    assert check_profile("ink_9um@argus-v2")["status"] is False
    assert check_profile("ink_9um@trace-v3b-step5000")["status"] is False
    assert check_profile("hecate@2.4um")["status"] is None
    assert check_profile("nope")["note"].startswith("profile not in")


def test_a_teacher_in_the_reserved_region_makes_the_profile_overlap():
    registry = [
        {"key": "student", "model": "student", "profiles": ["x@student"], "fine_tuned_from": None,
         "training_scrolls": {"scrolls": ["PHerc0139"], "complete": True}, "teachers": ["teacher"]},
        {"key": "teacher", "model": "teacher", "profiles": [], "fine_tuned_from": None,
         "training_scrolls": {"scrolls": ["PHerc0800"], "complete": True},
         "ink3d_regions": [{"scroll": "PHerc0800", "volume_id": "20250521135224", "z_range": [17000, 17100]}]},
    ]
    result = check_profile("x@student", registry=registry)
    assert result["status"] is True
    assert [m["status"] for m in result["models"]] == [False, True]
    registry[1]["ink3d_regions"][0]["z_range"] = [100, 200]
    assert check_profile("x@student", registry=registry)["status"] is False
    registry[1]["ink3d_regions"] = []
    assert check_profile("x@student", registry=registry)["status"] is None  # GP scroll, no coordinates


def test_inspect_carries_the_profile_verdict():
    out = _ink3d_eligibility(get_profile("ink_9um@reader-v4"))
    assert out["status"] is False and out["rules"] == RULES_URL
    assert _ink3d_eligibility(get_profile("hecate@9.6um"))["status"] is None


def test_cli_exit_codes_and_json(tmp_path):
    over = tmp_path / "over.json"
    over.write_text(json.dumps([{"scroll": "PHerc1447", "volume_id": P1447, "z_range": [20000, 20010]}]))
    clear = tmp_path / "clear.json"
    clear.write_text(json.dumps([{"scroll": "PHerc0139", "z_range": [0, 10]}]))
    unknown = tmp_path / "unknown.json"
    unknown.write_text(json.dumps([{"scroll": "PHerc1447"}]))
    assert runner.invoke(app, ["ink3d-check", "--regions", str(over)]).exit_code == 1
    assert runner.invoke(app, ["ink3d-check", "--regions", str(clear)]).exit_code == 0
    assert runner.invoke(app, ["ink3d-check", "--regions", str(unknown)]).exit_code == 0
    assert runner.invoke(app, ["ink3d-check", "--regions", str(unknown), "--strict"]).exit_code == 1
    assert runner.invoke(app, ["ink3d-check"]).exit_code == 2
    assert runner.invoke(app, ["ink3d-check", "--regions", str(tmp_path / "missing.json")]).exit_code == 2
    result = runner.invoke(app, ["ink3d-check", "--regions", str(clear), "-p", "ink_9um@reader-v3", "--json"])
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["regions"]["status"] is False and report["profiles"][0]["status"] is False
    assert report["rules"] == RULES_URL and report["limits"]
    assert runner.invoke(app, ["ink3d-check", "--all-profiles"]).exit_code == 0


def test_example_regions_file_parses_and_gives_expected_verdicts():
    from pathlib import Path

    example = Path(__file__).resolve().parents[1] / "examples" / "ink3d_regions_example.json"
    regions = read_regions(example)
    assert len(regions) == 5
    result = check_regions(regions)
    assert [v["flag"] for v in result["regions"]] == [
        "clear", "overlap (reserved region)", "clear", "unknown", "unknown",
    ]
    w058 = result["regions"][0]
    assert w058["region"]["scroll"] == "PHerc1447" and w058["z_in_listed_volume"] == [11004, 14498]
    assert w058["margin_slices"] == 1700
    run = runner.invoke(app, ["ink3d-check", "--regions", str(example)])
    assert run.exit_code == 1  # the example includes an overlap on purpose
    assert run.output.count("overlap (reserved region)") == 1
    assert run.output.count("unknown") >= 2
