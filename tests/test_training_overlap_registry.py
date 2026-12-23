"""The built-in registry entries added from model cards: structure and the segment flags they must keep honest."""
from __future__ import annotations

from ink_sdk.training_overlap import BUILTIN, lookup_profile

NEW_KEYS = {
    "reader-v2", "reader-v3", "reader-v4", "argus-v2", "argus-v3", "rectina-m4", "rectina-m6", "studio-epoch9",
    "studio-softloss", "jeff-0846a-reader", "jeff-0846a-v8in", "jeff-0846a-studio",
}


def test_new_entries_are_well_formed():
    by_key = {e["key"]: e for e in BUILTIN}
    assert len(by_key) == len(BUILTIN) and NEW_KEYS <= set(by_key)
    for key in NEW_KEYS:
        entry = by_key[key]
        assert entry["source"] and entry["training_scrolls"]["source"]
        parent = entry.get("fine_tuned_from")
        assert parent is None or parent in by_key
    profiles = [p for e in BUILTIN for p in e["profiles"]]
    assert len(profiles) == len(set(profiles))


def test_new_registry_entries_keep_segment_flags_honest():
    # Studio epoch 9 states PHerc0211 was not used; the later Studio stages evaluated on PHerc0211
    # during training and that evaluation motivated an LR/EMA change, so PHerc0211 is unknown there
    epoch9 = next(e for e in BUILTIN if e["key"] == "studio-epoch9")
    assert [h["scroll"] for h in epoch9["held_out"]] == ["PHerc0211"]
    for profile in ("studio@softloss-20261023", "studio@softloss-20261023-s32"):
        studio = lookup_profile(profile, "PHerc0211", "w001")
        assert studio["status"] is None and "checkpoint selection" in studio["note"]
    # Argus states PHerc1447 was never used, but its Reader V3 base has no held-out record
    argus = lookup_profile("ink_9um@argus-v2", "PHerc1447", "w058")
    assert argus["status"] is None and "part of the lineage" in argus["note"]
    # Argus used PHerc0139 w050 for selection only, but its Reader V3 base trained on it
    for profile in ("ink_9um@argus-v2", "ink_9um@argus-v3"):
        w050 = lookup_profile(profile, "PHerc0139", "w050")
        assert w050["status"] is True and w050["inherited"] is True
        assert "checkpoint selection" in w050["note"]
    assert lookup_profile("ink_9um@jeff-0846a-sub8", "PHerc0846A", "w010")["status"] is True
    assert lookup_profile("ink_9um@rectina-m4", "PHerc0841", "w00")["status"] is False


def test_s32_studio_profiles_share_their_parents_entry():
    # the -s32 profiles (#49) run the same checkpoint as the stride-64 ones, so they share lineage and training data
    for base in ("studio@softloss-20261023", "studio@jeff-0846a-sub8"):
        parent, s32 = lookup_profile(base, "PHerc0211", "w001"), lookup_profile(base + "-s32", "PHerc0211", "w001")
        assert s32["model"] == parent["model"] and s32["model"] is not None
        assert s32["status"] == parent["status"] and s32["lineage"] == parent["lineage"]


def test_embedded_training_lists_are_recorded():
    by_key = {e["key"]: e for e in BUILTIN}
    assert len(by_key["reader-v3"]["in_sample"]) == 99
    # the 150 segments of the embedded config, plus the scroll-wide PHerc0846A entry from the card
    assert len(by_key["jeff-0846a-reader"]["in_sample"]) == 151
    assert "PHerc1447" in by_key["jeff-0846a-reader"]["training_scrolls"]["scrolls"]
    jeff_w00 = lookup_profile("ink_9um@jeff-0846a-sub8", "PHerc0841", "w00")
    assert jeff_w00["status"] is True and jeff_w00["seen_by"] == "checkpoint"
    assert lookup_profile("ink_9um@jeff-0846a-sub8", "PHerc1447", "20260930144760")["status"] is True
    # label case names of PHerc0139 follow their own numbering: label w016 is public w029
    assert lookup_profile("ink_9um@reader-v3", "PHerc0139", "pherc0139-w016")["matched"] == "pherc0139-w016"
    assert lookup_profile("ink_9um@reader-v3", "PHerc0139", "w029")["status"] is True
    # Reader v2 stays unknown
    assert lookup_profile("ink_9um@reader-v2-step040000", "PHerc0139", "w030")["status"] is None


def test_reader_v3_label_cases_carry_their_public_segment_ids():
    # the 15 aligned 1667 / Paris 4 / 0814 cases: public ids from the scrollprize/ink_9um dataset card
    # (listed by khj1222 on #72, checked against the open-data catalog)
    rv3 = next(e for e in BUILTIN if e["key"] == "reader-v3")["in_sample"]
    assert len(rv3) == 99
    assert all(s.get("segment_id") for s in rv3)
    assert len({s["segment_id"] for s in rv3}) == 91
    by_case = {s["label_case"]: s for s in rv3 if s.get("label_case")}
    assert by_case["pherc1667-w013"]["segment_id"] == "20240304141531"
    assert by_case["phercparis4-w00"]["segment_id"] == "20231016151002"
    assert by_case["pherc0814-46527"]["segment_id"] == "20260226000000"
    # public ids and public folders now match, and the label case names still match
    for profile in ("ink_9um@reader-v3",):
        assert lookup_profile(profile, "PHerc1667", "20240304141531-w013_20240304141531_flatboi")["status"] is True
        assert lookup_profile(profile, "PHercParis4", "20231016151002")["status"] is True
        assert lookup_profile(profile, "PHerc0814", "20260226000000-46527_2um_try2")["status"] is True
        assert lookup_profile(profile, "PHerc1667", "pherc1667-w013")["status"] is True
    # inherited by the models fine-tuned from Reader V3
    for profile in ("ink_9um@argus-v2", "ink_9um@argus-v3", "ink_9um@jeff-0846a-sub8"):
        hit = lookup_profile(profile, "PHercParis4", "20231016151002")
        assert hit["status"] is True and hit["inherited"] is True
    # Reader v2 stays unknown
    assert lookup_profile("ink_9um@reader-v2-step040000", "PHercParis4", "20231016151002")["status"] is None


def test_studio_records_the_open_data_bucket_segments_only():
    studio = next(e for e in BUILTIN if e["key"] == "studio-softloss")
    segments = studio["in_sample"]
    assert len(segments) == 70
    assert len({s["segment_id"] for s in segments}) == 70
    assert studio["training_scrolls"]["complete"] is False
    for profile in ("studio@softloss-20261023", "studio@softloss-20261023-s32"):
        assert lookup_profile(profile, "PHerc0139", "20250108000000-w025_2025010863")["status"] is True
        assert lookup_profile(profile, "PHercParis4", "20231022170901")["status"] is True
        # older dl.ash2txt.org ids, including the four Paris 4 ids that differ from a bucket id
        # only in the last digit, are not recorded: they stay unknown
        for legacy in ("20231007101615", "20231012184423", "20231016151000", "20231031143850",
                       "20230522215721", "20241025145341"):
            scroll = "PHerc0172" if legacy.startswith("2024") else "PHercParis4"
            assert lookup_profile(profile, scroll, legacy)["status"] is None
        # PHerc0211 stays unknown (selection/development use)
        assert lookup_profile(profile, "PHerc0211", "w001")["status"] is None


def test_rectina_m6_is_recorded_from_its_card():
    by_key = {e["key"]: e for e in BUILTIN}
    m4, m6 = by_key["rectina-m4"], by_key["rectina-m6"]
    assert m6["profiles"] == ["ink_9um@rectina-m6"]
    # the m6 card names the same 8 training scrolls as the m4 card, and 87 segments
    assert m6["training_scrolls"]["scrolls"] == m4["training_scrolls"]["scrolls"]
    assert m6["training_scrolls"]["complete"] is True and "87 segments" in m6["source"]
    # segment names are removed from the published configuration; no held-out scroll is stated for m6
    assert m6["in_sample"] == [] and m6["held_out"] == []
    assert m6["fine_tuned_from"] is None
    assert m6["start_weights"].startswith("unidentified")
    assert lookup_profile("ink_9um@rectina-m6", "PHerc0139", "w030")["model"] == "evilaliv3/rectina m6"
    # segments are not listed, so a segment stays unknown even on a training scroll
    assert lookup_profile("ink_9um@rectina-m6", "PHerc0343P", "20250904233748")["status"] is None
    # PHerc0841 is a stated control unit of m4, but nothing is stated for m6, so it stays unknown
    assert lookup_profile("ink_9um@rectina-m6", "PHerc0841", "w00")["status"] is None
    assert lookup_profile("ink_9um@rectina-m4", "PHerc0841", "w00")["status"] is False
