"""The 9 um hybrid 3D/2D lane, run by upstream's own inference module.

The checkpoint carries its model and normalisation. Reimplementing the sliding
window here would be a second copy of facts the checkpoint already carries.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import tifffile

from ..contracts import Issue, PreparedInput, RawOutput, RunContext, Segment
from ..errors import InkSDKError, MissingDependencyError
from ..io import write_zarr
from ..profiles import ModelProfile
from .base import BaseAdapter, batch_size, model_python, source_scale_issue, stats


LEGACY_MODULE = "koine_machines.inference.infer"
MAIN_MODULE = "vesuvius.ink_detection.inference.infer"


def villa_entrypoint(root: Path) -> tuple[Path, str] | None:
    """Locate the 9 um inference module in a villa checkout.

    Returns (directory to put on PYTHONPATH, module to run with -m), or None.
    The merge-ink-pipelines branch ships it as ink-detection/koine_machines;
    villa main moved the same CLI into the vesuvius package.
    """
    for candidate in (root / "ink-detection", root):
        if (candidate / "koine_machines" / "inference" / "infer.py").is_file():
            return candidate, LEGACY_MODULE
    src = root / "vesuvius" / "src"
    if (src / "vesuvius" / "ink_detection" / "inference" / "infer.py").is_file():
        return src, MAIN_MODULE
    return None


def _villa_entry(ctx: RunContext) -> tuple[Path, Path, str]:
    root = ctx.villa or os.environ.get("VILLA")
    if not root:
        raise MissingDependencyError(
            "9 um inference needs a ScrollPrize/villa checkout. Set VILLA or pass "
            "--villa; the pinned revision is in the profile."
        )
    root = Path(root).expanduser()
    found = villa_entrypoint(root)
    if found is None:
        raise MissingDependencyError(
            f"VILLA={root} has neither ink-detection/koine_machines/inference/infer.py "
            "(merge-ink-pipelines branch) nor vesuvius/src/vesuvius/ink_detection/"
            "inference/infer.py (villa main)."
        )
    return root, found[0], found[1]


def _villa_python_path(ctx: RunContext) -> tuple[Path, Path]:
    root, python_path, _ = _villa_entry(ctx)
    return root, python_path


def _device_args(
    python_path: Path, module: str, requested: str | None, say=None
) -> tuple[list[str], dict[str, str]]:
    """Translate --device for upstream infer: (extra arguments, extra environment).

    villa main's infer has --device (auto/cpu/mps/cuda); the pinned revision only
    has --gpus and picks CUDA when it can, otherwise CPU.
    """
    value = (requested or "auto").lower()
    if value == "auto":
        return [], {}
    if value.startswith("cuda:"):
        return ["--gpus", value.split(":", 1)[1]], {}
    source = python_path / (module.replace(".", "/") + ".py")
    try:
        has_device = '"--device"' in source.read_text(encoding="utf-8")
    except OSError:
        has_device = False
    if has_device:
        return ["--device", value], {}
    if value == "cpu":
        return [], {"CUDA_VISIBLE_DEVICES": ""}
    if value != "cuda" and say:
        say(
            f"warning: {module} at this villa revision has no --device option and runs on CUDA "
            f"or CPU only; --device {value} needs a villa checkout from main"
        )
    return [], {}


LOADER_THREADS = 4


# DataLoader worker processes pass tiles through /dev/shm; Docker gives containers 64 MiB by default.
MIN_SHARED_MEMORY = 1 << 30


def _shared_memory_bytes(path: str = "/dev/shm") -> int:
    try:
        stats = os.statvfs(path)
    except OSError:
        return 0
    return stats.f_frsize * stats.f_blocks


def _loader_args(
    python_path: Path, module: str, platform: str | None = None, shared_memory: int | None = None
) -> list[str]:
    """Tile loaders for upstream infer: no worker processes where they are slow or cannot run.

    On macOS upstream's spawned DataLoader workers each take seconds to start and, until ScrollPrize/villa#2608, about
    5 s to shut down after every direction: on a 1024 x 1024 PHerc0841 region the run took 62.8 s with the default
    four workers and 19.2 s with --loader-threads 4, with the same maps. Older revisions have no --loader-threads.
    On Linux with little shared memory (a container's default 64 MiB) worker processes fail to hand over tiles, so
    tiles load in threads, or in the main process where upstream has no --loader-threads.
    """
    platform = platform or sys.platform
    if platform != "darwin" and not platform.startswith("linux"):
        return []
    source = python_path / (module.replace(".", "/") + ".py")
    try:
        text = source.read_text(encoding="utf-8")
    except OSError:
        text = ""
    has_threads = '"--loader-threads"' in text
    if platform == "darwin":
        return ["--num-workers", "0", "--loader-threads", str(LOADER_THREADS)] if has_threads else []
    shared = _shared_memory_bytes() if shared_memory is None else shared_memory
    if shared < MIN_SHARED_MEMORY and '"--num-workers"' in text:
        threads = ["--loader-threads", str(LOADER_THREADS)] if has_threads else []
        return ["--num-workers", "0", *threads]
    return []


def _read_map(path: Path) -> np.ndarray:
    if not path.is_file():
        raise InkSDKError(f"inference reported success but wrote no map: {path}")
    try:
        array = tifffile.imread(path)
    except Exception as exc:
        # TIFF parsing and optional codecs raise different exceptions for incomplete files.
        raise InkSDKError(f"cannot read ink9um map {path}: {exc}") from exc
    if array.ndim == 3 and array.shape[0] == 1:
        array = array[0]
    if array.ndim != 2:
        raise InkSDKError(f"upstream map is not 2D: {path} {array.shape}")
    if array.dtype == np.uint8:
        return array.astype(np.float32) / 255.0
    if np.issubdtype(array.dtype, np.floating):
        return array.astype(np.float32)
    raise InkSDKError(f"upstream map has unsupported dtype {array.dtype}: {path}")


def _supports_roi(python_path: Path, module: str) -> bool:
    source = python_path / (module.replace(".", "/") + ".py")
    try:
        return '"--roi"' in source.read_text(encoding="utf-8")
    except OSError:
        return False


def _roi_sidecar(output: Path) -> Path:
    return output.with_suffix(output.suffix + ".roi.json")


def _check_roi_sidecar(
    output: Path, prepared: PreparedInput, parent: Path, direction: str
) -> None:
    sidecar = _roi_sidecar(output)
    try:
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise InkSDKError(f"VILLA did not write a readable ROI sidecar for {output.name}: {sidecar}") from exc
    if not isinstance(metadata, dict):
        raise InkSDKError(f"VILLA ROI sidecar must be a JSON object: {sidecar}")

    expected = {
        "parent_shape_yx": prepared.receipt["parent_shape_zyx"][1:],
        "roi_row_start_stop_col_start_stop": list(prepared.roi),
        "direction": direction,
    }
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise InkSDKError(f"VILLA ROI sidecar {key}={metadata.get(key)!r} != expected {value!r}: {sidecar}")
    source = metadata.get("input")
    if not isinstance(source, str) or Path(source).resolve() != parent.resolve():
        raise InkSDKError(f"VILLA ROI sidecar names a different parent Zarr: {sidecar}")
    if metadata.get("parent_grid_retained") is not True:
        raise InkSDKError(f"VILLA ROI sidecar does not confirm parent grid alignment: {sidecar}")


class Ink9umAdapter(BaseAdapter):
    name = "ink9um"

    def check(
        self, segment: Segment, profile: ModelProfile, ctx: RunContext | None = None
    ) -> list[Issue]:
        issues: list[Issue] = []
        try:
            _, python_path, module = _villa_entry(ctx or RunContext())
            if ctx is not None and ctx.villa_parent_roi and not _supports_roi(python_path, module):
                issues.append(Issue("error", "villa-roi", "VILLA parent ROI requires the VILLA --roi CLI"))
        except MissingDependencyError as exc:
            issues.append(Issue("error", "missing-villa", str(exc)))
        try:
            import imagecodecs  # noqa: F401
        except ImportError:
            issues.append(
                Issue(
                    "error",
                    "missing-imagecodecs",
                    "9 um inference needs imagecodecs to read/write upstream TIFF maps; "
                    "install ink-sdk[ink9um]",
                )
            )
        checkpoint = profile.checkpoint_path(
            (ctx.models_dir if ctx and ctx.models_dir else Path(os.environ.get("INK_SDK_MODELS", Path.home() / ".cache" / "ink-sdk" / "models")))
        )
        if not checkpoint.is_file():
            issues.append(Issue("error", "missing-checkpoint", f"checkpoint not found: {checkpoint}"))
        scale_issue = source_scale_issue(segment, profile, ctx)
        if scale_issue:
            issues.append(scale_issue)
        if profile.execution.direction not in {"forward", "reverse", "both"}:
            issues.append(Issue("error", "direction", f"unknown direction {profile.execution.direction}"))
        return issues

    def run(
        self, prepared: PreparedInput, profile: ModelProfile, ctx: RunContext
    ) -> RawOutput:
        started = time.time()
        layers = int(prepared.array.shape[0])
        if layers < int(profile.input.depth):
            # Upstream infer does not refuse a short stack; it would run on too few layers.
            raise InkSDKError(
                f"{profile.id} needs {profile.input.depth} layers, the prepared volume has {layers}"
            )
        models_dir = ctx.models_dir or Path(
            os.environ.get("INK_SDK_MODELS", Path.home() / ".cache" / "ink-sdk" / "models")
        )
        checkpoint = profile.verify_checkpoint(models_dir)
        villa_root, python_path, module = _villa_entry(ctx)
        work = Path(ctx.workdir or ".") / "ink9um"
        work.mkdir(parents=True, exist_ok=True)
        input_path = Path(prepared.path)
        is_zarr = input_path.is_dir() and (
            (input_path / "0" / ".zarray").is_file()
            or (input_path / "zarr.json").is_file()
            or (input_path / "0" / "zarr.json").is_file()
        )
        if ctx.villa_parent_roi and (
            not is_zarr or prepared.roi is None or prepared.path != prepared.source
            or not prepared.receipt.get("villa_parent_roi") or not _supports_roi(python_path, module)
        ):
            raise InkSDKError("VILLA parent ROI requires the original Zarr and a VILLA --roi CLI")
        if not is_zarr:
            # Upstream reads OME-Zarr only; npy/TIFF inputs must be materialised.
            input_path = work / "prepared.zarr"
            write_zarr(
                input_path,
                prepared.array,
                attrs={"pixel_um": list(prepared.pixel_um)},
                overwrite=True,
            )
        output = work / "ink.tif"
        if output.exists():
            output.unlink()
        reverse_output = work / "ink_reverse.tif"
        if reverse_output.exists():
            reverse_output.unlink()
        if ctx.villa_parent_roi:
            for path in (output, reverse_output):
                _roi_sidecar(path).unlink(missing_ok=True)

        interpreter = model_python(ctx)
        amp = str(ctx.amp or profile.execution.amp)
        # Upstream has no "fp32" choice; on villa main CUDA, "default" passes dtype=None
        # to torch.autocast("cuda", dtype=None), which runs FP16 autocast rather than FP32.
        upstream_amp = "default" if amp == "fp32" else amp
        amp_caveat = None
        if amp == "fp32" and module == MAIN_MODULE:
            amp_caveat = (
                "villa main maps --amp-dtype default to torch.autocast('cuda', dtype=None) "
                "(FP16 autocast on CUDA, not strict FP32)"
            )
            ctx.say(f"warning: {amp_caveat}")
        command = [
            interpreter,
            "-m",
            module,
            str(input_path),
            str(checkpoint),
            str(output),
            "--overlap",
            str(profile.input.overlap),
            "--blend-mode",
            str(profile.execution.blend),
            "--direction",
            str(profile.execution.direction),
            "--batch-size",
            str(batch_size(profile, ctx)),
            "--amp-dtype",
            upstream_amp,
            "--no-compile",
        ]
        if ctx.villa_parent_roi:
            command += ["--roi", *map(str, prepared.roi)]
        device_args, device_env = _device_args(python_path, module, ctx.device, ctx.say)
        command += device_args
        command += _loader_args(python_path, module)
        env = dict(os.environ)
        env.update(device_env)
        env["PYTHONPATH"] = str(python_path) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        ctx.say(f"infer: {' '.join(command)}")
        completed = subprocess.run(
            command, capture_output=True, text=True, timeout=6 * 3600, env=env
        )
        if completed.returncode != 0:
            tail = (completed.stderr or completed.stdout)[-3000:]
            hint = ""
            if "No module named 'vesuvius'" in tail:
                hint = (
                    " The VILLA inference environment needs the `vesuvius` package "
                    "importable (the 9 um model builder imports it); activate the "
                    "VILLA environment or add it to PYTHONPATH."
                )
            raise InkSDKError(
                f"{module} failed with exit {completed.returncode}: "
                f"{tail}{hint}"
            )
        maps: dict[str, np.ndarray] = {}
        expected_shape = prepared.array.shape[1:]
        if profile.execution.direction in {"forward", "both"}:
            if ctx.villa_parent_roi:
                _check_roi_sidecar(output, prepared, input_path, "forward")
            forward = _read_map(output)
            if forward.shape != expected_shape:
                raise InkSDKError(f"forward map {forward.shape} != prepared {expected_shape}")
            maps["forward"] = forward
        if profile.execution.direction == "both":
            if not reverse_output.is_file():
                raise InkSDKError("direction=both produced no ink_reverse.tif")
            if ctx.villa_parent_roi:
                _check_roi_sidecar(reverse_output, prepared, input_path, "reverse")
            reverse = _read_map(reverse_output)
            if reverse.shape != expected_shape:
                raise InkSDKError(f"reverse map {reverse.shape} != prepared {expected_shape}")
            maps["reverse"] = reverse
            maps["mean"] = (maps["forward"] + maps["reverse"]) / 2.0
        elif profile.execution.direction == "reverse":
            reverse_path = reverse_output if reverse_output.is_file() else output
            if ctx.villa_parent_roi:
                _check_roi_sidecar(reverse_path, prepared, input_path, "reverse")
            reverse = _read_map(reverse_path)
            if reverse.shape != expected_shape:
                raise InkSDKError(f"reverse map {reverse.shape} != prepared {expected_shape}")
            maps["reverse"] = reverse

        villa_revision = ""
        try:
            completed_git = subprocess.run(
                ["git", "-C", str(villa_root), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if completed_git.returncode == 0:
                villa_revision = completed_git.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
        return RawOutput(
            maps=maps,
            # The 9 um lane has a legitimate 0.25 no-ink floor; do not exclude
            # zeros from liveness as if they were missing coverage. Pixels with
            # no scan under them are, though: upstream writes 0 there.
            valid=prepared.valid if prepared.valid is not None else np.ones_like(next(iter(maps.values())), dtype=bool),
            quantisation={
                "source_dtype": "uint8",
                "levels": 255,
                "scale": 255.0,
                "display_rescale": False,
                "note": "upstream writes uint8 = round(255 * probability); no (p-0.25)/0.5 display rescale",
            },
            receipt={
                "adapter": "ink9um",
                "command": command,
                "input": str(input_path),
                "villa": str(villa_root),
                "villa_revision": villa_revision,
                "villa_module": module,
                "checkpoint": str(checkpoint),
                "direction": profile.execution.direction,
                "blend": profile.execution.blend,
                "batch": batch_size(profile, ctx),
                "amp": upstream_amp,
                "amp_requested": amp,
                **({"amp_caveat": amp_caveat} if amp_caveat else {}),
                "runtime_seconds": round(time.time() - started, 2),
                "statistics": {key: stats(value) for key, value in maps.items()},
                "non_claims": [
                    "A probability map is not OCR and does not prove ink or letters.",
                    "This lane is screening-only and target-uncalibrated.",
                ],
            },
        )
