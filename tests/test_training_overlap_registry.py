"""The built-in registry entries added from model cards: structure and the segment flags they must keep honest."""
from __future__ import annotations

from ink_sdk.training_overlap import BUILTIN, lookup_profile

NEW_KEYS = {
    "reader-v2", "reader-v3", "reader-v4", "argus-v2", "argus-v3", "rectina-m4", "studio-epoch9",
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
