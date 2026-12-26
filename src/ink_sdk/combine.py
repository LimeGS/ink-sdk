"""Combine the maps of two or more profiles run on the same segment.

product  pixel-wise product of the probabilities: ink only where every model agrees. This is the rule of the
         PHerc. 0306B First Letters claim (Liam Warner & Nicola Bodill): TRACE v3B x A-hn, pixel by pixel
         (https://github.com/SirProdigle/pherc0306b-first-letters). On PHerc. 0841 known text their records give
         TRACE v3B x A-hn AUC 0.874 / 6.1 % false ink and TRACE v3B x v8-in 0.871 / 5.9 %, against 0.840 / 12.1 %
         for v8-in alone.
mean     pixel-wise mean, e.g. the mean of A-hn's three seeds (the claim's A-hn map).

Inputs are `ink-sdk infer` output folders; the side (forward/reverse) is read from each folder's
probability.npy / probability_reverse.npy. Maps are resized bilinearly to the first map's grid. Probabilities are
used as written (no floor subtraction), as in the claim.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np

from .ensemble import _FILES, resize_bilinear
from .errors import ValidationError

MODES = ("product", "mean")
SIDES = ("forward", "reverse", "primary")


def _read_receipt(run_dir: Path) -> dict | None:
    path = run_dir / "INK_SDK_RECEIPT.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _resolve_map_path(run_dir: Path, side: str, receipt: dict | None) -> tuple[Path, str]:
    if side == "primary":
        primary_path = run_dir / "probability_primary.npy"
        if primary_path.is_file():
            resolved = str((receipt or {}).get("primary") or "primary")
            return primary_path, resolved
        resolved = str((receipt or {}).get("primary") or "forward")
        if resolved in _FILES and (run_dir / _FILES[resolved]).is_file():
            return run_dir / _FILES[resolved], resolved
        return run_dir / _FILES["forward"], "forward"
    return run_dir / _FILES[side], side


def combine(run_dirs: Sequence[Path], mode: str, side: str, out_dir: Path) -> dict:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
    if side not in SIDES:
        raise ValueError(f"side must be one of {SIDES}, not {side!r}")
    if len(run_dirs) < 2:
        raise ValueError("combine needs at least two infer folders")
    maps, shape = [], None
    warnings: list[str] = []
    resolved_sides: list[str] = []
    origins: set[tuple[int, int]] = set()
    rois: set[tuple[int, ...] | None] = set()
    for d in run_dirs:
        run_dir = Path(d)
        receipt = _read_receipt(run_dir)
        if receipt is not None:
            inp = receipt.get("input") or {}
            origin = inp.get("origin_px")
            if isinstance(origin, (list, tuple)) and len(origin) == 2:
                origins.add((int(origin[0]), int(origin[1])))
            roi = inp.get("roi")
            rois.add(tuple(int(v) for v in roi) if isinstance(roi, (list, tuple)) else None)
            if side in _FILES and receipt.get("primary") and receipt.get("primary") != side:
                warnings.append(
                    f"{run_dir}: combining side {side!r} but receipt primary is {receipt.get('primary')!r}"
                )
        if (run_dir / "LANE_NOT_USABLE").is_file():
            warnings.append(f"{run_dir}: LANE_NOT_USABLE is present (degenerate run)")
        path, used_side = _resolve_map_path(run_dir, side, receipt)
        if not path.is_file():
            raise FileNotFoundError(f"no {side} map in {d} ({path.name})")
        resolved_sides.append(used_side)
        m = np.load(path).astype(np.float32)
        shape = shape or m.shape
        maps.append(resize_bilinear(m, shape))
    if len(origins) > 1:
        raise ValidationError(f"cannot combine runs with different origin_px: {sorted(origins)}")
    if len(rois) > 1:
        raise ValidationError(f"cannot combine runs with different ROIs: {sorted(str(r) for r in rois)}")
    out = np.prod(maps, axis=0) if mode == "product" else np.mean(maps, axis=0)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_name = "probability_primary.npy" if side == "primary" else _FILES[side]
    np.save(out_dir / out_name, out.astype(np.float32))
    receipt_out: dict = {
        "mode": mode,
        "side": side,
        "resolved_sides": resolved_sides,
        "inputs": [str(Path(d)) for d in run_dirs],
        "shape": list(shape),
        "p50": float(np.percentile(out, 50)),
        "p99": float(np.percentile(out, 99)),
        "max": float(out.max()),
    }
    if warnings:
        receipt_out["warnings"] = warnings
    (out_dir / f"combine_{side}.json").write_text(json.dumps(receipt_out, indent=2), encoding="utf-8")
    return receipt_out
