from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from ink_sdk.errors import ModelIntegrityError
from ink_sdk.fetch import fetch_profile
from ink_sdk.registry import get_profile


def test_fetch_verifies_and_places_checkpoint(tmp_path, monkeypatch):
    import huggingface_hub

    payload = b"checkpoint-bytes"
    profile = get_profile("hecate@2.4um")
    profile.checkpoint.bytes = len(payload)
    profile.checkpoint.sha256 = hashlib.sha256(payload).hexdigest()
    seen = {}

    def fake_download(*, repo_id, filename, revision, local_dir):
        seen.update(repo_id=repo_id, filename=filename, revision=revision)
        path = Path(local_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        return str(path)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    destination = fetch_profile(profile, models_dir=tmp_path / "models")
    assert destination.read_bytes() == payload
    assert seen == {
        "repo_id": profile.source.repo,
        "filename": profile.upstream_checkpoint_path,
        "revision": profile.source.revision,
    }


def test_fetch_rejects_wrong_digest(tmp_path, monkeypatch):
    import huggingface_hub

    profile = get_profile("hecate@2.4um")
    profile.checkpoint.bytes = 4
    profile.checkpoint.sha256 = "0" * 64

    def fake_download(*, repo_id, filename, revision, local_dir):
        path = Path(local_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"nope")
        return str(path)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    with pytest.raises(ModelIntegrityError):
        fetch_profile(profile, models_dir=tmp_path / "models")
    assert not (tmp_path / "models" / profile.checkpoint.path).exists()


def test_existing_verified_checkpoint_is_not_downloaded(tmp_path, monkeypatch):
    import huggingface_hub

    payload = b"already-here"
    profile = get_profile("hecate@9.6um")
    profile.checkpoint.bytes = len(payload)
    profile.checkpoint.sha256 = hashlib.sha256(payload).hexdigest()
    path = profile.checkpoint_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_bytes(payload)

    def fail(**kwargs):
        raise AssertionError("must not download")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fail)
    assert fetch_profile(profile, models_dir=tmp_path) == path


def _rebuild_profile(weights: bytes, config: bytes):
    profile = get_profile("ink_9um@dense-native-step016000").model_copy(deep=True)
    rb = profile.checkpoint.rebuild
    rb.weights.bytes, rb.weights.sha256 = len(weights), hashlib.sha256(weights).hexdigest()
    rb.config.bytes, rb.config.sha256 = len(config), hashlib.sha256(config).hexdigest()
    return profile


def _serve(files):
    def fake_download(*, repo_id, filename, revision, local_dir, force_download=False):
        path = Path(local_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(files[filename])
        return str(path)
    return fake_download


def test_fetch_rebuilds_verifies_and_places(tmp_path, monkeypatch):
    import huggingface_hub
    from ink_sdk import fetch as fetch_mod

    weights, config, built = b"w", b'{"a": 1}', b"rebuilt-pth"
    profile = _rebuild_profile(weights, config)
    profile.checkpoint.bytes, profile.checkpoint.sha256 = len(built), hashlib.sha256(built).hexdigest()
    rb = profile.checkpoint.rebuild
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _serve({rb.weights.path: weights, rb.config.path: config}))
    names = []

    def fake_rebuild(w, c, step, out):
        assert w.read_bytes() == weights and c.read_bytes() == config and step == 16000
        names.append(out.name)
        out.write_bytes(built)

    monkeypatch.setattr(fetch_mod, "_rebuild_pth", fake_rebuild)
    destination = fetch_profile(profile, models_dir=tmp_path)
    assert destination.read_bytes() == built
    assert names == [destination.name]  # torch.save stores the stem, so the final name is used


def test_fetch_rebuild_rejects_wrong_source(tmp_path, monkeypatch):
    import huggingface_hub
    from ink_sdk import fetch as fetch_mod

    profile = _rebuild_profile(b"w", b"{}")
    rb = profile.checkpoint.rebuild
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _serve({rb.weights.path: b"X", rb.config.path: b"{}"}))
    monkeypatch.setattr(fetch_mod, "_rebuild_pth", lambda *a: (_ for _ in ()).throw(AssertionError("must not rebuild")))
    with pytest.raises(ModelIntegrityError):
        fetch_profile(profile, models_dir=tmp_path)
    assert not profile.checkpoint_path(tmp_path).exists()


def test_fetch_rebuild_rejects_wrong_result(tmp_path, monkeypatch):
    import huggingface_hub
    from ink_sdk import fetch as fetch_mod

    profile = _rebuild_profile(b"w", b"{}")
    profile.checkpoint.bytes, profile.checkpoint.sha256 = 3, "0" * 64
    rb = profile.checkpoint.rebuild
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _serve({rb.weights.path: b"w", rb.config.path: b"{}"}))
    monkeypatch.setattr(fetch_mod, "_rebuild_pth", lambda w, c, s, out: out.write_bytes(b"abc"))
    with pytest.raises(ModelIntegrityError, match="torch version"):
        fetch_profile(profile, models_dir=tmp_path)
    assert not profile.checkpoint_path(tmp_path).exists()


def test_rebuild_pth_is_deterministic(tmp_path):
    torch = pytest.importorskip("torch")
    st = pytest.importorskip("safetensors.torch")
    from ink_sdk.fetch import _hash, _rebuild_pth

    weights, config = tmp_path / "w.safetensors", tmp_path / "c.json"
    st.save_file({"x": torch.arange(6, dtype=torch.float32)}, str(weights))
    config.write_text('{"in_channels": 1}', encoding="utf-8")
    digests = []
    for i in (1, 2):
        out = tmp_path / str(i) / "model.pth"
        out.parent.mkdir()
        _rebuild_pth(weights, config, 7, out)
        digests.append(_hash(out))
        loaded = torch.load(str(out), weights_only=True)
        assert loaded["step"] == 7 and loaded["config"] == {"in_channels": 1}
        assert torch.equal(loaded["model"]["x"], torch.arange(6, dtype=torch.float32))
    assert digests[0] == digests[1]


def test_fetch_url_checkpoint_is_pinned(tmp_path, monkeypatch):
    import io
    import urllib.request

    payload = b"trace-checkpoint"
    profile = get_profile("ink_9um@trace-v3b-step5000").model_copy(deep=True)
    profile.checkpoint.bytes = len(payload)
    profile.checkpoint.sha256 = hashlib.sha256(payload).hexdigest()
    seen = []

    def fake_urlopen(url, timeout=None):
        seen.append(url)
        return io.BytesIO(payload)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    destination = fetch_profile(profile, models_dir=tmp_path / "models")
    assert destination.read_bytes() == payload and seen == [profile.checkpoint.url]

    profile.checkpoint.sha256 = "0" * 64
    with pytest.raises(ModelIntegrityError):
        fetch_profile(profile, models_dir=tmp_path / "other")


def test_fetch_v8in_downloads_the_checkpoint_folder(tmp_path, monkeypatch):
    import huggingface_hub

    payload = b"ahn-weights"
    profile = get_profile("v8in@pherc0306b-ahn-s0").model_copy(deep=True)
    profile.checkpoint.bytes = len(payload)
    profile.checkpoint.sha256 = hashlib.sha256(payload).hexdigest()
    seen = {}

    def fake_snapshot(*, repo_id, revision, allow_patterns, local_dir):
        seen.update(repo_id=repo_id, revision=revision, allow_patterns=allow_patterns, local_dir=local_dir)
        folder = Path(local_dir) / "checkpoints" / "hn4_s0_final"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "model.safetensors").write_bytes(payload)
        (folder / "config.json").write_text("{}")
        (folder / "meta.json").write_text("extra")
        return local_dir

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot)
    destination = fetch_profile(profile, models_dir=tmp_path / "models")
    assert destination.read_bytes() == payload and (destination.parent / "config.json").is_file()
    assert seen["allow_patterns"] == ["checkpoints/hn4_s0_final/*"]
    assert destination.with_name("meta.json").read_text() == "extra"


def _v8in_profile(profile_id):
    profile = get_profile(profile_id).model_copy(deep=True)
    weights = b"verified weights"
    profile.checkpoint.bytes = len(weights)
    profile.checkpoint.sha256 = hashlib.sha256(weights).hexdigest()
    return profile, weights


@pytest.mark.parametrize("profile_id", [
    "v8in@ink-8um-v8in", "v8in@jeff-0846a-sub8", "v8in@pherc0306b-ahn-s0",
    "v8in@pherc0306b-ahn-s1", "v8in@pherc0306b-ahn-s2",
])
def test_fetch_v8in_repairs_only_missing_files(tmp_path, monkeypatch, profile_id):
    import huggingface_hub

    profile, weights = _v8in_profile(profile_id)
    destination = profile.checkpoint_path(tmp_path)
    destination.parent.mkdir(parents=True)
    destination.write_bytes(weights)
    missing = ["config.json"]
    if profile_id == "v8in@ink-8um-v8in":
        missing += ["predict.py", "ink8um/__init__.py", "ink8um/inference.py", "ink8um/modeling.py"]

    calls = []

    def download(**kwargs):
        filename = kwargs["filename"]
        calls.append((kwargs["repo_id"], kwargs["revision"], filename))
        return _serve({filename: b"restored"})(**kwargs)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **kw: pytest.fail("full snapshot"))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    folder = Path(profile.upstream_checkpoint_path).parent
    assert fetch_profile(profile, models_dir=tmp_path) == destination
    assert sorted(calls) == sorted(
        (profile.source.repo, profile.source.revision, (folder / name).as_posix()) for name in missing
    )
    for name in missing:
        assert (destination.parent / name).read_bytes() == b"restored"

    calls.clear()
    assert fetch_profile(profile, models_dir=tmp_path) == destination
    assert not calls
    assert destination.read_bytes() == weights


def test_fetch_v8in_rejects_incomplete_snapshot_and_retries(tmp_path, monkeypatch):
    import huggingface_hub

    profile, weights = _v8in_profile("v8in@ink-8um-v8in")
    destination = profile.checkpoint_path(tmp_path)

    def partial_snapshot(*, local_dir, **kwargs):
        folder = Path(local_dir)
        (folder / "model.safetensors").write_bytes(weights)
        (folder / "config.json").write_bytes(b"existing config")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", partial_snapshot)
    with pytest.raises(ModelIntegrityError, match="predict.py"):
        fetch_profile(profile, models_dir=tmp_path)

    files = {"predict.py": b"script", "ink8um/__init__.py": b"", "ink8um/inference.py": b"inference"}
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _serve(files))
    with pytest.raises(ModelIntegrityError, match="modeling.py"):
        fetch_profile(profile, models_dir=tmp_path)
    assert not (destination.parent / "predict.py").exists()
    files["ink8um/modeling.py"] = b"model"
    assert fetch_profile(profile, models_dir=tmp_path) == destination
    assert (destination.parent / "config.json").read_bytes() == b"existing config"
    assert destination.read_bytes() == weights


def test_fetch_v8in_checks_companion_paths_before_restoring(tmp_path, monkeypatch):
    import huggingface_hub

    profile, weights = _v8in_profile("v8in@ink-8um-v8in")
    destination = profile.checkpoint_path(tmp_path)
    destination.parent.mkdir(parents=True)
    destination.write_bytes(weights)
    (destination.parent / "ink8um").write_bytes(b"existing file")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda **kw: pytest.fail("unexpected transfer"))
    with pytest.raises(ModelIntegrityError, match="ink8um"):
        fetch_profile(profile, models_dir=tmp_path)
    assert destination.read_bytes() == weights


@pytest.mark.parametrize("failure", [None, "digest", "size", "transfer", "missing config", "placement"])
def test_fetch_v8in_overwrite_stages_before_replacing(tmp_path, monkeypatch, failure):
    import huggingface_hub

    profile, weights = _v8in_profile("v8in@pherc0306b-ahn-s0")
    target = profile.checkpoint_path(tmp_path)
    target.parent.mkdir(parents=True)
    original = b"x" * len(weights)
    target.write_bytes(original)
    config = target.with_name("config.json")
    calls = []

    def download(*, repo_id, filename, revision, local_dir, force_download=False):
        assert (repo_id, revision) == (profile.source.repo, profile.source.revision)
        assert target.read_bytes() == original
        path = Path(local_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        calls.append((filename, force_download))
        if filename == profile.upstream_checkpoint_path:
            path.write_bytes({"digest": original, "size": weights[:-1]}.get(failure, weights))
            if failure == "transfer":
                raise OSError("transfer interrupted")
            if failure == "placement":
                config.mkdir()
        elif failure != "missing config":
            path.write_bytes(b"{}")
        return str(path)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **kw: pytest.fail("stale snapshot"))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    with pytest.raises(ModelIntegrityError, match="Pass --overwrite"):
        fetch_profile(profile, models_dir=tmp_path)
    assert not calls

    if failure:
        with pytest.raises(ModelIntegrityError):
            fetch_profile(profile, models_dir=tmp_path, overwrite=True)
        assert target.read_bytes() == original
        if failure == "placement":
            config.rmdir()
        assert not config.exists()
        failure = None
        calls.clear()

    assert fetch_profile(profile, models_dir=tmp_path, overwrite=True) == target
    assert calls == [("checkpoints/hn4_s0_final/config.json", False), (profile.upstream_checkpoint_path, True)]
    assert target.read_bytes() == weights and config.read_bytes() == b"{}"
    calls.clear()
    assert fetch_profile(profile, models_dir=tmp_path, overwrite=True) == target
    assert not calls


@pytest.mark.parametrize("failure", ["digest", "interrupted", "interrupted after weights"])
def test_fetch_v8in_retries_initial_snapshot_without_overwrite(tmp_path, monkeypatch, failure):
    import huggingface_hub

    profile, weights = _v8in_profile("v8in@pherc0306b-ahn-s0")
    target = profile.checkpoint_path(tmp_path)
    transfers = []

    def snapshot(*, local_dir, **kwargs):
        staged = Path(local_dir) / profile.upstream_checkpoint_path
        staged.parent.mkdir(parents=True, exist_ok=True)
        transfers.append(staged)
        if len(transfers) == 1:
            staged.write_bytes({
                "digest": b"x" * len(weights),
                "interrupted": weights[:-1],
                "interrupted after weights": weights,
            }[failure])
            if failure != "digest":
                raise OSError("transfer interrupted")
        else:
            staged.write_bytes(weights)
        staged.with_name("config.json").write_bytes(b"{}")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _serve({"checkpoints/hn4_s0_final/config.json": b"{}"}))
    with pytest.raises(ModelIntegrityError, match="downloaded digest|transfer interrupted"):
        fetch_profile(profile, models_dir=tmp_path)
    if failure == "interrupted after weights":
        assert target.read_bytes() == weights
    else:
        assert not target.exists()
    assert fetch_profile(profile, models_dir=tmp_path) == target
    assert len(transfers) == (1 if failure == "interrupted after weights" else 2)
    assert target.read_bytes() == weights and target.with_name("config.json").read_bytes() == b"{}"


@pytest.mark.parametrize("name", ["config.json", "predict.py", "ink8um"])
def test_fetch_v8in_rejects_overlapping_paths_before_download(tmp_path, monkeypatch, name):
    import huggingface_hub

    profile, _ = _v8in_profile("v8in@ink-8um-v8in")
    profile.checkpoint.path = f"models/{name}"
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **kw: pytest.fail("unexpected transfer"))
    with pytest.raises(ModelIntegrityError, match="overlaps"):
        fetch_profile(profile, models_dir=tmp_path)


def test_fetch_v8in_checks_extra_snapshot_paths_before_install(tmp_path, monkeypatch):
    import huggingface_hub

    profile, weights = _v8in_profile("v8in@pherc0306b-ahn-s0")
    profile.checkpoint.path = "local/weights"
    root = tmp_path / "local"

    def snapshot(*, local_dir, **kwargs):
        path = Path(local_dir) / profile.upstream_checkpoint_path
        (path.parent / "weights").mkdir(parents=True)
        path.write_bytes(weights)
        path.with_name("config.json").write_bytes(b"{}")
        (path.parent / "weights" / "meta.json").write_bytes(b"extra")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot)
    with pytest.raises(ModelIntegrityError, match="conflicting"):
        fetch_profile(profile, models_dir=tmp_path)
    assert not list(root.iterdir())

    profile.checkpoint.path = "local/model.safetensors"
    assert fetch_profile(profile, models_dir=tmp_path).read_bytes() == weights
    assert (root / "weights" / "meta.json").read_bytes() == b"extra"
