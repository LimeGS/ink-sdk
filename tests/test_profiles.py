from __future__ import annotations

import pytest

from ink_sdk.errors import ModelIntegrityError, ValidationError
from ink_sdk.profiles import load_profile
from ink_sdk.registry import get_profile, list_profiles


def test_builtin_profiles_are_exact():
    ids = {p.id for p in list_profiles()}
    assert ids == {
        "ink_9um@scrollprize-seed42-step75000",
        "ink_9um@scrollprize-seed43-step75000",
        "ink_9um@dense-native-step016000",
        "ink_9um@reader-v2-step040000",
        "ink_9um@reader-v3",
        "ink_9um@reader-v4",
        "canonical_2um@r152-3ddec-v2-l5-epoch13",
        "hecate@2.4um",
        "hecate@9.6um",
        "timesformer@gp-scroll1",
        "timesformer@large-scroll1",
        "timesformer@scroll5",
        "ink_9um@trace-v3b-step5000",
        "v8in@ink-8um-v8in",
        "v8in@pherc0306b-ahn-s0",
        "v8in@pherc0306b-ahn-s1",
        "v8in@pherc0306b-ahn-s2",
        "ink_9um@rectina-m4",
        "ink_9um@rectina-m6",
        "studio@softloss-20261023",
        "studio@softloss-20261023-s32",
        "ink_9um@jeff-0846a-sub8",
        "studio@jeff-0846a-sub8",
        "studio@jeff-0846a-sub8-s32",
        "v8in@jeff-0846a-sub8",
        "ink_9um@argus-v2",
        "ink_9um@argus-v3",
    }
    assert get_profile("hecate@9.6um").input.depth == 16
    assert get_profile("canonical_2um@r152-3ddec-v2-l5-epoch13").input.depth == 62
    assert get_profile("ink_9um@scrollprize-seed43-step75000").checkpoint.sha256.startswith("2aeaa85a")
    assert get_profile("ink_9um@scrollprize-seed42-step75000").checkpoint.sha256.startswith("e635558a")
    dense = get_profile("ink_9um@dense-native-step016000")
    assert dense.checkpoint.rebuild is not None and dense.checkpoint.rebuild.step == 16000
    assert dense.checkpoint.rebuild.weights.sha256.startswith("d3d95dc4")
    assert dense.input.scale_um == 9.362 and dense.input.depth == 17
    trace = get_profile("ink_9um@trace-v3b-step5000")
    assert trace.checkpoint.sha256.startswith("812ffe2b") and trace.checkpoint.url.startswith("https://github.com/")
    assert trace.input.scale_um == 9.362 and trace.input.depth == 17
    for seed, prefix in ((0, "9a281284"), (1, "5c2740c1"), (2, "a294716b")):
        ahn = get_profile(f"v8in@pherc0306b-ahn-s{seed}")
        assert ahn.adapter == "v8in" and ahn.input.depth == 24 and ahn.checkpoint.sha256.startswith(prefix)
    assert get_profile("v8in@ink-8um-v8in").checkpoint.sha256.startswith("3b94548d")
    studio = get_profile("studio@softloss-20261023")
    assert studio.adapter == "studio" and studio.input.depth == 16 and studio.input.stride == 64
    assert studio.checkpoint.sha256.startswith("96b32628") and studio.checkpoint.url.startswith("https://github.com/")
    assert studio.output.primary == "reverse" and studio.execution.blend == "hann"
    for base in ("studio@softloss-20261023", "studio@jeff-0846a-sub8"):
        s64, s32 = get_profile(base).model_dump(), get_profile(base + "-s32").model_dump()
        assert s64["input"]["stride"] == 64 and s32["input"]["stride"] == 32
        for p in (s64, s32):
            del p["id"], p["input"]["stride"], p["input"]["overlap"]
        assert s32 == s64


def test_profile_can_be_loaded_from_a_path(tmp_path):
    profile = get_profile("ink_9um@scrollprize-seed43-step75000")
    path = tmp_path / "copy.toml"
    path.write_text(
        f'schema = "ink-sdk.profile.v1"\nid = "copy"\nadapter = "{profile.adapter}"\n'
        f'family = "{profile.family}"\n'
        '[source]\nrepo = "r"\nrevision = "a"\nupstream = "u"\nupstream_revision = "b"\n'
        'url = "https://example.invalid"\nlicense = "MIT"\n'
        '[checkpoint]\npath = "x"\nsha256 = "' + "a" * 64 + '"\nbytes = 1\n'
        '[input]\nfamily = "surface-volume-2d"\nscale_um = 9.6\n'
        'scale_tolerance_um = 0.5\ndepth = 17\nnormalization = "from-checkpoint"\n',
        encoding="utf-8",
    )
    assert load_profile(path).id == "copy"


def test_unknown_adapter_is_rejected(tmp_path):
    path = tmp_path / "bad.toml"
    path.write_text(
        'schema = "ink-sdk.profile.v1"\nid = "bad"\nadapter = "nope"\n'
        'family = "surface-volume-2d"\n'
        '[source]\nrepo = "r"\nrevision = "a"\nupstream = "u"\nupstream_revision = "b"\n'
        'url = "https://example.invalid"\nlicense = "MIT"\n'
        '[checkpoint]\npath = "x"\nsha256 = "' + "a" * 64 + '"\nbytes = 1\n'
        '[input]\nfamily = "surface-volume-2d"\nscale_um = 2.0\n'
        'scale_tolerance_um = 0.1\ndepth = 1\nnormalization = "divide-255-no-clip"\n',
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_profile(path)


def test_checkpoint_digest_validation(tmp_path, monkeypatch):
    profile = get_profile("canonical_2um@r152-3ddec-v2-l5-epoch13")
    path = tmp_path / profile.checkpoint.path
    path.parent.mkdir(parents=True)
    path.write_bytes(b"not the pinned checkpoint")
    with pytest.raises(ModelIntegrityError):
        profile.verify_checkpoint(tmp_path)


def test_argus_v2_profile_is_a_reader_v3_drop_in():
    argus, reader = get_profile("ink_9um@argus-v2"), get_profile("ink_9um@reader-v3")
    assert argus.adapter == reader.adapter == "ink9um"
    assert argus.checkpoint.sha256.startswith("659130f7")
    assert argus.input.depth == reader.input.depth == 17 and argus.input.tile == reader.input.tile == 384
    assert argus.output.no_ink_floor == 0.5


def test_argus_v3_profile_is_a_reader_v3_drop_in():
    argus, reader = get_profile("ink_9um@argus-v3"), get_profile("ink_9um@reader-v3")
    assert argus.adapter == reader.adapter == "ink9um"
    assert argus.checkpoint.sha256.startswith("2d887d2b")
    assert argus.input.depth == reader.input.depth == 17 and argus.input.tile == reader.input.tile == 384
    assert argus.output.no_ink_floor == 0.5


def test_rectina_m6_profile_follows_m4():
    m4, m6 = get_profile("ink_9um@rectina-m4"), get_profile("ink_9um@rectina-m6")
    assert m6.checkpoint.sha256.startswith("586d0689") and m6.checkpoint.upstream_path == "m6/ckpt_020000.pth"
    assert m6.checkpoint.path != m4.checkpoint.path
    assert m6.input == m4.input and m6.execution == m4.execution and m6.output == m4.output
    assert m4.source.license == m6.source.license == "MIT"
