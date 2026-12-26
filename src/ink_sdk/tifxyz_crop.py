"""Cut a rectangular piece out of a tifxyz mesh.

A winding-field-cli export holds one tifxyz per connected piece, often tens of thousands
of pixels wide; copying CT and inferring on all of it takes tens of GB and hours on CPU.
A crop keeps the same coordinates (voxel indices into the same CT), so ct-copy, render
and infer work on it unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import tifffile

from .errors import ValidationError
from .renderers.vc_render_tifxyz import _mesh_arrays


def _valid(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    ok = np.ones(x.shape, dtype=bool)
    for array in (x, y, z):
        ok &= np.isfinite(array) & (array >= 0)
    return ok


def densest_window(valid: np.ndarray, size: int) -> tuple[int, int, int, int]:
    """The ``size`` x ``size`` window (y0, y1, x0, x1) with the most valid points.

    Ties go to the smallest row, then column, so the choice is reproducible. A mesh
    smaller than ``size`` along an axis is kept whole along it.
    """
    height, width = valid.shape
    h, w = min(size, height), min(size, width)
    # Summed-area table with a zero first row and column.
    table = np.zeros((height + 1, width + 1), dtype=np.int64)
    np.cumsum(np.cumsum(valid, axis=0, dtype=np.int64), axis=1, out=table[1:, 1:])
    counts = table[h:, w:] - table[:-h, w:] - table[h:, :-w] + table[:-h, :-w]
    y0, x0 = np.unravel_index(int(np.argmax(counts)), counts.shape)
    return int(y0), int(y0) + h, int(x0), int(x0) + w


def crop_tifxyz(
    mesh: Path,
    out: Path,
    *,
    size: int | None = None,
    roi: tuple[int, int, int, int] | None = None,
) -> dict[str, Any]:
    """Write the ``roi`` (y0, y1, x0, x1, half-open grid pixels) of ``mesh`` to ``out``.

    Without ``roi``, crops the ``size`` x ``size`` window with the most valid points.
    meta.json is copied with ``shape_yx`` and ``uv_min_um`` updated when present.
    """
    mesh, out = Path(mesh), Path(out)
    if (roi is None) == (size is None):
        raise ValidationError("give exactly one of --size or --roi")
    if size is not None and size < 3:
        raise ValidationError("--size must be at least 3")
    x, y, z = _mesh_arrays(mesh)
    valid = _valid(x, y, z)
    mask_path = mesh / "mask.tif"
    mask = tifffile.imread(mask_path) if mask_path.is_file() else None
    if mask is not None:
        if mask.shape != x.shape:
            raise ValidationError(f"mask.tif shape {mask.shape} != mesh shape {x.shape}")
        valid &= mask > 0
    height, width = x.shape
    if roi is None:
        roi = densest_window(valid, int(size))  # type: ignore[arg-type]
    y0, y1, x0, x1 = roi
    if not (0 <= y0 < y1 <= height and 0 <= x0 < x1 <= width):
        raise ValidationError(f"ROI {roi} is outside the {height} x {width} mesh")
    if min(y1 - y0, x1 - x0) < 3:
        raise ValidationError(f"ROI {roi} is smaller than 3 x 3")
    kept = int(valid[y0:y1, x0:x1].sum())
    if kept == 0:
        raise ValidationError(f"ROI {roi} holds no valid points")
    if out.exists() and any(out.iterdir()):
        raise ValidationError(f"{out} already exists and is not empty; choose another --out")
    out.mkdir(parents=True, exist_ok=True)
    for name, array in zip("xyz", (x, y, z)):
        tifffile.imwrite(out / f"{name}.tif", np.ascontiguousarray(array[y0:y1, x0:x1]))
    if mask is not None:
        tifffile.imwrite(out / "mask.tif", np.ascontiguousarray(mask[y0:y1, x0:x1]))
    meta_path = mesh / "meta.json"
    meta: dict[str, Any] = json.loads(meta_path.read_text()) if meta_path.is_file() else {"format": "tifxyz"}
    if "shape_yx" in meta:
        meta["shape_yx"] = [y1 - y0, x1 - x0]
    pitch = meta.get("pitch_um")
    if isinstance(meta.get("uv_min_um"), list) and len(meta["uv_min_um"]) == 2 and pitch:
        # winding-field-cli writes uv_min_um as [u, v] = [x, y] in micrometres.
        u, v = meta["uv_min_um"]
        meta["uv_min_um"] = [float(u) + x0 * float(pitch), float(v) + y0 * float(pitch)]
    meta["ink_sdk_crop"] = {"source": str(mesh), "roi_yx": [y0, y1, x0, x1]}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return {
        "out": str(out),
        "source": str(mesh),
        "roi_yx": [y0, y1, x0, x1],
        "shape_yx": [y1 - y0, x1 - x0],
        "valid_fraction": kept / ((y1 - y0) * (x1 - x0)),
    }
