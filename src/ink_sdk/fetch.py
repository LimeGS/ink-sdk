"""Opt-in checkpoint fetch. Nothing downloads during inference."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from typing import Callable

from .errors import MissingDependencyError, ModelIntegrityError
from .profiles import ModelProfile


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_profile(
    profile: ModelProfile,
    *,
    models_dir: Path,
    overwrite: bool = False,
    progress: Callable[[str], None] | None = None,
) -> Path:
    v8in_snapshot = profile.adapter == "v8in" and profile.checkpoint.url is None
    if v8in_snapshot:
        upstream = Path(profile.upstream_checkpoint_path)
        if upstream.is_absolute() or ".." in upstream.parts or not upstream.name:
            raise ModelIntegrityError(f"invalid v8-in checkpoint path: {upstream}")
        reserved = {Path(name).parts[0] for name in _required_v8in_files(profile)}
        if Path(profile.checkpoint.path).name in reserved or upstream.name in reserved:
            raise ModelIntegrityError("v8-in checkpoint overlaps a required companion")
    destination = profile.checkpoint_path(models_dir)
    if destination.is_file():
        checksum = _hash(destination)
        valid = destination.stat().st_size == profile.checkpoint.bytes and checksum == profile.checkpoint.sha256
        if not valid and not overwrite:
            raise ModelIntegrityError(
                f"existing checkpoint does not match the pin: {destination}. Pass --overwrite."
            )
        if v8in_snapshot:
            missing = _missing_v8in_files(profile, destination)
            if missing or not valid:
                _repair_v8in(profile, destination, missing, progress, replace_weights=not valid)
                return destination
        if valid:
            if progress:
                progress(f"already verified: {destination}")
            return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    if profile.checkpoint.url is not None:
        return _fetch_url(profile, destination, progress)
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise MissingDependencyError("fetch needs huggingface_hub; install ink-sdk[fetch]") from exc

    if profile.adapter == "v8in":
        return _fetch_v8in(profile, destination, progress)
    if profile.checkpoint.rebuild is not None:
        return _fetch_rebuild(profile, destination, hf_hub_download, progress)
    with tempfile.TemporaryDirectory(prefix="ink-sdk-fetch-", dir=destination.parent) as tmp:
        if progress:
            progress(
                f"downloading {profile.source.repo}/{profile.upstream_checkpoint_path} "
                f"@{profile.source.revision}"
            )
        try:
            downloaded = Path(
                hf_hub_download(
                    repo_id=profile.source.repo,
                    filename=profile.upstream_checkpoint_path,
                    revision=profile.source.revision,
                    local_dir=tmp,
                )
            )
        except Exception as exc:
            raise ModelIntegrityError(
                f"download failed for {profile.source.repo}/"
                f"{profile.upstream_checkpoint_path}: {exc}"
            ) from exc
        if downloaded.stat().st_size != profile.checkpoint.bytes:
            raise ModelIntegrityError(
                f"downloaded size {downloaded.stat().st_size} != pinned "
                f"{profile.checkpoint.bytes}: {profile.source.repo}"
            )
        digest = _hash(downloaded)
        if digest != profile.checkpoint.sha256:
            raise ModelIntegrityError(
                f"downloaded digest {digest} != pinned {profile.checkpoint.sha256}: "
                f"{profile.source.repo}"
            )
        try:
            shutil.move(str(downloaded), destination)
        except OSError as exc:
            raise ModelIntegrityError(f"could not place checkpoint at {destination}: {exc}") from exc
    if progress:
        progress(f"placed {destination}")
    return destination


def _download_pinned(profile: ModelProfile, item, tmp: str, hf_hub_download) -> Path:
    try:
        path = Path(
            hf_hub_download(
                repo_id=profile.source.repo,
                filename=item.path,
                revision=profile.source.revision,
                local_dir=tmp,
            )
        )
    except Exception as exc:
        raise ModelIntegrityError(f"download failed for {profile.source.repo}/{item.path}: {exc}") from exc
    if path.stat().st_size != item.bytes or _hash(path) != item.sha256:
        raise ModelIntegrityError(
            f"{profile.source.repo}/{item.path} does not match its pinned size and sha256"
        )
    return path


def _rebuild_pth(weights: Path, config: Path, step: int, out: Path) -> None:
    try:
        import torch
        from safetensors.torch import load_file
    except ImportError as exc:
        raise MissingDependencyError(
            "rebuilding this checkpoint needs torch and safetensors; pip install safetensors"
        ) from exc
    with config.open(encoding="utf-8") as handle:
        cfg = json.load(handle)
    # torch.save records the file stem inside the archive, so `out` must carry the final name.
    torch.save({"model": load_file(str(weights)), "config": cfg, "step": step}, str(out))


def _fetch_rebuild(profile: ModelProfile, destination: Path, hf_hub_download, progress) -> Path:
    rebuild = profile.checkpoint.rebuild
    with tempfile.TemporaryDirectory(prefix="ink-sdk-fetch-", dir=destination.parent) as tmp:
        if progress:
            progress(
                f"downloading {profile.source.repo}/{rebuild.weights.path} and "
                f"{rebuild.config.path} @{profile.source.revision}"
            )
        weights = _download_pinned(profile, rebuild.weights, tmp, hf_hub_download)
        config = _download_pinned(profile, rebuild.config, tmp, hf_hub_download)
        built_dir = Path(tmp) / "rebuilt"
        built_dir.mkdir()
        built = built_dir / destination.name
        if progress:
            progress(f"rebuilding {destination.name} ({rebuild.recipe})")
        _rebuild_pth(weights, config, rebuild.step, built)
        size, digest = built.stat().st_size, _hash(built)
        if size != profile.checkpoint.bytes or digest != profile.checkpoint.sha256:
            raise ModelIntegrityError(
                f"rebuilt {destination.name} is {size} bytes, sha256 {digest}; the pin is "
                f"{profile.checkpoint.bytes} bytes, {profile.checkpoint.sha256}. The upstream files "
                "matched their pins, so the difference comes from the local torch version."
            )
        try:
            shutil.move(str(built), destination)
        except OSError as exc:
            raise ModelIntegrityError(f"could not place checkpoint at {destination}: {exc}") from exc
    if progress:
        progress(f"placed {destination}")
    return destination


def _check_pin(path: Path, profile: ModelProfile, label: str) -> None:
    if path.stat().st_size != profile.checkpoint.bytes:
        raise ModelIntegrityError(
            f"downloaded size {path.stat().st_size} != pinned {profile.checkpoint.bytes}: {label}"
        )
    digest = _hash(path)
    if digest != profile.checkpoint.sha256:
        raise ModelIntegrityError(f"downloaded digest {digest} != pinned {profile.checkpoint.sha256}: {label}")


def _fetch_url(profile: ModelProfile, destination: Path, progress) -> Path:
    """A checkpoint published as a plain https file (e.g. a GitHub release asset), pinned by size and sha256."""
    import urllib.request

    url = profile.checkpoint.url
    with tempfile.TemporaryDirectory(prefix="ink-sdk-fetch-", dir=destination.parent) as tmp:
        if progress:
            progress(f"downloading {url}")
        part = Path(tmp) / destination.name
        try:
            with urllib.request.urlopen(url, timeout=600) as response, part.open("wb") as handle:
                shutil.copyfileobj(response, handle, 1 << 20)
        except Exception as exc:
            raise ModelIntegrityError(f"download failed for {url}: {exc}") from exc
        _check_pin(part, profile, url)
        try:
            shutil.move(str(part), destination)
        except OSError as exc:
            raise ModelIntegrityError(f"could not place checkpoint at {destination}: {exc}") from exc
    if progress:
        progress(f"placed {destination}")
    return destination


def _required_v8in_files(profile: ModelProfile) -> list[str]:
    required = ["config.json"]
    # Fine-tunes use the base predictor or V8IN_CODE, not a copy in their own folder.
    if profile.source.repo == "YoussefMoNader/ink-8um-v8in":
        required.extend(("predict.py", "ink8um/__init__.py", "ink8um/inference.py", "ink8um/modeling.py"))
    return required


def _missing_v8in_files(profile: ModelProfile, destination: Path) -> list[str]:
    return [name for name in _required_v8in_files(profile) if not (destination.parent / name).is_file()]


def _repair_v8in(
    profile: ModelProfile, destination: Path, missing: list[str], progress, *, replace_weights: bool
) -> None:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise MissingDependencyError("fetch needs huggingface_hub; install ink-sdk[fetch]") from exc

    upstream = Path(profile.upstream_checkpoint_path)
    files = [(upstream.parent / name, destination.parent / name) for name in missing]
    _check_v8in_targets(files)
    # Matching Hub revision metadata can hide local corruption. Fetch a fresh
    # copy and publish it last, after all missing companion files are in place.
    if replace_weights:
        files.append((upstream, destination))
    if progress:
        names = ", ".join(source.as_posix() for source, _ in files)
        progress(f"restoring {names} from {profile.source.repo} @{profile.source.revision}")
    with tempfile.TemporaryDirectory(prefix="ink-sdk-fetch-", dir=destination.parent) as tmp:
        staged = []
        for source, target in files:
            filename = source.as_posix()
            try:
                path = Path(
                    hf_hub_download(
                        repo_id=profile.source.repo,
                        revision=profile.source.revision,
                        filename=filename,
                        local_dir=tmp,
                        force_download=target == destination,
                    )
                )
            except Exception as exc:
                raise ModelIntegrityError(f"download failed for {profile.source.repo}/{filename}: {exc}") from exc
            if not path.is_file():
                raise ModelIntegrityError(f"{profile.source.repo} has no {filename} at {profile.source.revision}")
            if target == destination:
                _check_pin(path, profile, f"{profile.source.repo}/{filename}")
            staged.append((path, target))
        _place_v8in_files(staged)


def _check_v8in_targets(files: list[tuple[Path, Path]]) -> None:
    for _, target in files:
        if target.is_dir() or any(parent.exists() and not parent.is_dir() for parent in target.parents):
            raise ModelIntegrityError(f"cannot restore v8-in file at {target}")


def _place_v8in_files(files: list[tuple[Path, Path]]) -> None:
    for path, target in files:
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            path.replace(target)
        except OSError as exc:
            raise ModelIntegrityError(f"could not place v8-in file at {target}: {exc}") from exc


def _fetch_v8in(profile: ModelProfile, destination: Path, progress) -> Path:
    """v8-in style checkpoints run with the model repository's predict.py, which needs the config.json next to
    the weights and, for the base repository, predict.py and the ink8um package. Download that folder at the
    pinned revision, then check the weights against the pin."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise MissingDependencyError("fetch needs huggingface_hub; install ink-sdk[fetch]") from exc
    upstream = Path(profile.upstream_checkpoint_path)
    folder = upstream.parent.as_posix()
    patterns = [f"{folder}/*"] if folder not in ("", ".") else ["*.safetensors", "*.json", "*.py", "ink8um/**"]
    if progress:
        progress(f"downloading {profile.source.repo} {patterns} @{profile.source.revision} -> {destination.parent}")
    with tempfile.TemporaryDirectory(prefix="ink-sdk-fetch-", dir=destination.parent) as tmp:
        checkpoint = Path(tmp) / upstream
        try:
            snapshot_download(
                repo_id=profile.source.repo,
                revision=profile.source.revision,
                allow_patterns=patterns,
                local_dir=tmp,
            )
        except Exception as exc:
            # A companion can fail after the large checkpoint finished. Retain
            # only verified weights so the next fetch can repair that install.
            if checkpoint.is_file() and not destination.exists():
                try:
                    _check_pin(checkpoint, profile, f"{profile.source.repo}/{upstream}")
                    checkpoint.replace(destination)
                except (ModelIntegrityError, OSError):
                    pass
            raise ModelIntegrityError(f"download failed for {profile.source.repo}/{upstream}: {exc}") from exc
        if not checkpoint.is_file():
            raise ModelIntegrityError(f"{profile.source.repo} has no {upstream} at {profile.source.revision}")
        _check_pin(checkpoint, profile, f"{profile.source.repo}/{upstream}")
        # Preserve selected extras such as meta.json, but leave Hub's local
        # transfer metadata behind in the temporary directory.
        files = []
        for path in checkpoint.parent.rglob("*"):
            relative = path.relative_to(checkpoint.parent)
            if relative.parts[0] == ".cache" or path == checkpoint or not path.is_file():
                continue
            target = destination.parent / relative
            if target == destination or destination in target.parents:
                raise ModelIntegrityError(f"conflicting v8-in snapshot path: {target}")
            files.append((path, target))
        files.append((checkpoint, destination))
        _check_v8in_targets(files)
        _place_v8in_files(files)
    missing = _missing_v8in_files(profile, destination)
    if missing:
        raise ModelIntegrityError(
            f"{profile.source.repo} @{profile.source.revision} is missing v8-in files: {', '.join(missing)}"
        )
    if progress:
        progress(f"placed {destination}")
    return destination


def fetch_profiles(
    profiles: list[ModelProfile],
    *,
    models_dir: Path,
    overwrite: bool = False,
    progress: Callable[[str], None] | None = None,
) -> list[Path]:
    return [
        fetch_profile(profile, models_dir=models_dir, overwrite=overwrite, progress=progress)
        for profile in profiles
    ]
