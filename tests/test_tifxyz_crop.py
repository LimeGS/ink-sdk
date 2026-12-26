from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import tifffile
from typer.testing import CliRunner

from ink_sdk.cli import app
from ink_sdk.errors import ValidationError
from ink_sdk.tifxyz_crop import crop_tifxyz, densest_window


def _mesh(path: Path, valid: np.ndarray) -> Path:
    """A mesh whose x/y/z encode the grid position; invalid points are -1."""
    path.mkdir(parents=True)
    rows, cols = np.indices(valid.shape).astype(np.float32)
    for name, array in zip("xyz", (cols + 100, rows + 200, rows + cols + 300)):
        array = array.copy()
        array[~valid] = -1
        tifffile.imwrite(path / f"{name}.tif", array)
    meta = {"format": "tifxyz", "shape_yx": list(valid.shape), "uv_min_um": [10.0, 20.0], "pitch_um": 9.6}
    (path / "meta.json").write_text(json.dumps(meta))
    return path


def test_densest_window_prefers_valid_points_then_the_first_position():
    valid = np.zeros((10, 12), dtype=bool)
    valid[4:9, 6:11] = True
    assert densest_window(valid, 4) == (4, 8, 6, 10)
    assert densest_window(np.ones((10, 12), dtype=bool), 4) == (0, 4, 0, 4)
    assert densest_window(np.ones((5, 12), dtype=bool), 8) == (0, 5, 0, 8)  # short axis kept whole


def test_crop_keeps_coordinates_and_updates_meta(tmp_path):
    valid = np.zeros((20, 30), dtype=bool)
    valid[5:15, 12:28] = True
    mesh = _mesh(tmp_path / "mesh", valid)
    result = crop_tifxyz(mesh, tmp_path / "crop", size=8)
    assert result["roi_yx"] == [5, 13, 12, 20] and result["valid_fraction"] == 1.0
    x = tifffile.imread(tmp_path / "crop" / "x.tif")
    y = tifffile.imread(tmp_path / "crop" / "y.tif")
    assert x.shape == (8, 8) and x[0, 0] == 112 and y[0, 0] == 205
    meta = json.loads((tmp_path / "crop" / "meta.json").read_text())
    assert meta["shape_yx"] == [8, 8]
    assert meta["uv_min_um"] == pytest.approx([10 + 12 * 9.6, 20 + 5 * 9.6])
    assert meta["ink_sdk_crop"]["roi_yx"] == [5, 13, 12, 20]


def test_crop_refuses_bad_requests(tmp_path):
    mesh = _mesh(tmp_path / "mesh", np.ones((10, 10), dtype=bool))
    with pytest.raises(ValidationError, match="exactly one"):
        crop_tifxyz(mesh, tmp_path / "a", size=4, roi=(0, 4, 0, 4))
    with pytest.raises(ValidationError, match="outside"):
        crop_tifxyz(mesh, tmp_path / "b", roi=(0, 11, 0, 4))
    crop_tifxyz(mesh, tmp_path / "c", roi=(0, 4, 0, 4))
    with pytest.raises(ValidationError, match="not empty"):
        crop_tifxyz(mesh, tmp_path / "c", roi=(0, 4, 0, 4))
    empty = _mesh(tmp_path / "empty", np.eye(10, dtype=bool))
    with pytest.raises(ValidationError, match="no valid points"):
        crop_tifxyz(empty, tmp_path / "d", roi=(0, 4, 5, 9))


def test_cli_crop(tmp_path):
    mesh = _mesh(tmp_path / "mesh", np.ones((12, 12), dtype=bool))
    result = CliRunner().invoke(app, ["crop", "--tifxyz", str(mesh), "--size", "5", "--out", str(tmp_path / "crop"), "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["roi_yx"] == [0, 5, 0, 5]
    refused = CliRunner().invoke(app, ["crop", "--tifxyz", str(mesh), "--out", str(tmp_path / "x")])
    assert refused.exit_code == 2


def test_crop_preserves_and_respects_mask_tif(tmp_path):
    mesh = _mesh(tmp_path / "mesh", np.ones((12, 12), dtype=bool))
    mask = np.zeros((12, 12), dtype=np.uint8)
    mask[4:10, 5:11] = 255
    tifffile.imwrite(mesh / "mask.tif", mask)
    result = crop_tifxyz(mesh, tmp_path / "crop", size=4)
    assert result["roi_yx"] == [4, 8, 5, 9]
    cropped_mask = tifffile.imread(tmp_path / "crop" / "mask.tif")
    assert cropped_mask.shape == (4, 4) and np.all(cropped_mask == 255)
