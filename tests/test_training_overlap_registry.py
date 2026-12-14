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
    # Studio states PHerc0211 is excluded, for both its stages
    studio = lookup_profile("studio@softloss-20261023", "PHerc0211", "w001")
    assert studio["status"] is False and studio["basis"] == "stated"
    # Argus states PHerc1447 was never used, but its Reader V3 base has no held-out record
    argus = lookup_profile("ink_9um@argus-v2", "PHerc1447", "w058")
    assert argus["status"] is None and "part of the lineage" in argus["note"]
    assert lookup_profile("ink_9um@argus-v2", "PHerc0139", "w050")["status"] is None  # selection only
    assert lookup_profile("ink_9um@jeff-0846a-sub8", "PHerc0846A", "w010")["status"] is True
    assert lookup_profile("ink_9um@rectina-m4", "PHerc0841", "w00")["status"] is False


def test_s32_studio_profiles_share_their_parents_entry():
    # the -s32 profiles (#49) run the same checkpoint as the stride-64 ones, so they share lineage and training data
    for base in ("studio@softloss-20261023", "studio@jeff-0846a-sub8"):
        parent, s32 = lookup_profile(base, "PHerc0211", "w001"), lookup_profile(base + "-s32", "PHerc0211", "w001")
        assert s32["model"] == parent["model"] and s32["model"] is not None
        assert s32["status"] == parent["status"] and s32["lineage"] == parent["lineage"]
