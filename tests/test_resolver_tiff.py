from __future__ import annotations

import numpy as np
import pytest
import tifffile

from ink_sdk import resolver
from ink_sdk.contracts import RunContext
from ink_sdk.errors import ValidationError
from ink_sdk.registry import get_profile


def _no_pixel_reads(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("surface metadata must not read TIFF pixels")

    monkeypatch.setattr(tifffile, "imread", refuse)
    monkeypatch.setattr(tifffile.TiffFile, "asarray", refuse)
    monkeypatch.setattr(tifffile.TiffPage, "asarray", refuse)


@pytest.mark.parametrize("shape", [(26, 48, 40), (40, 32)])
def test_tiff_surface_metadata_matches_the_pixels_without_reading_them(tmp_path, monkeypatch, shape):
    path = tmp_path / "volume.tif"
    tifffile.imwrite(path, np.zeros(shape, np.uint8))
    expected = tifffile.imread(path)
    _no_pixel_reads(monkeypatch)
    fmt, got_shape, dtype, scale = resolver._surface_metadata(path, (7.91, 7.91, 7.91))
    assert (fmt, got_shape, dtype, scale) == ("tiff-stack", expected.shape, str(expected.dtype), (7.91,) * 3)


def test_tiff_directory_uses_first_slice_headers_and_sidecar(tmp_path, monkeypatch):
    for index in (1, 2, 3):
        tifffile.imwrite(tmp_path / f"{index}.tiff", np.zeros((32, 48), np.uint8), compression="deflate")
    (tmp_path / "meta.json").write_text('{"pixel_um": [7.91, 7.91, 7.91]}')
    _no_pixel_reads(monkeypatch)
    assert resolver._surface_metadata(tmp_path, None) == ("tiff-stack", (3, 32, 48), "uint8", (7.91,) * 3)


def test_tiff_metadata_uses_first_series(tmp_path, monkeypatch):
    path = tmp_path / "multi.tif"
    with tifffile.TiffWriter(path) as writer:
        writer.write(np.zeros((8, 32, 48), np.uint8))
        writer.write(np.zeros((16, 24), np.uint16))
    _no_pixel_reads(monkeypatch)
    assert resolver._surface_metadata(path, None) == ("tiff-stack", (8, 32, 48), "uint8", None)


def test_empty_tiff_raises_validation_error(tmp_path):
    path = tmp_path / "empty.tif"
    with tifffile.TiffWriter(path):
        pass
    with pytest.raises(ValidationError):
        resolver.build_segment(
            surface_volume=path, profile=get_profile("timesformer@gp-scroll1"), ctx=RunContext(), voxel_um=7.91
        )


def test_choose_volume_screens_tiff_candidates_from_headers(tmp_path, monkeypatch):
    volumes = tmp_path / "segment" / "surface-volumes"
    volumes.mkdir(parents=True)
    tifffile.imwrite(volumes / "a_16bit.tif", np.zeros((26, 64, 64), np.uint16))
    tifffile.imwrite(volumes / "b_8bit.tif", np.zeros((26, 64, 64), np.uint8))
    _no_pixel_reads(monkeypatch)
    profile = get_profile("timesformer@gp-scroll1")
    chosen = resolver.choose_volume(tmp_path / "segment", profile, (7.91, 7.91, 7.91), RunContext())
    assert chosen.name == "b_8bit.tif"
