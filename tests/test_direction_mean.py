from __future__ import annotations

import tracemalloc

import numpy as np
import pytest
import tifffile

from ink_sdk.adapters.base import direction_mean
from ink_sdk.adapters.ink9um import _read_map

SHAPE = (512, 512)
MAP_BYTES = SHAPE[0] * SHAPE[1] * 4


def _peak_maps(fn, *args):
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        result = fn(*args)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return result, peak / MAP_BYTES


def test_direction_mean_matches_the_expression_and_keeps_inputs():
    rng = np.random.default_rng(0)
    forward = rng.random(SHAPE, dtype=np.float32)
    reverse = rng.random(SHAPE, dtype=np.float32)
    before = forward.copy(), reverse.copy()
    mean, peak = _peak_maps(direction_mean, forward, reverse)
    assert mean.dtype == np.float32
    assert np.array_equal(mean, (before[0] + before[1]) / 2.0)
    assert np.array_equal(forward, before[0]) and np.array_equal(reverse, before[1])
    assert not np.shares_memory(mean, forward) and not np.shares_memory(mean, reverse)
    assert peak < 1.1  # one output map; the expression holds a temporary sum as well


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
def test_read_map_holds_one_float_map(tmp_path, dtype):
    rng = np.random.default_rng(1)
    values = rng.random(SHAPE, dtype=np.float32)
    path = tmp_path / "ink.tif"
    tifffile.imwrite(path, (values * 255).astype(np.uint8) if dtype == np.uint8 else values)
    expected = tifffile.imread(path).astype(np.float32)
    if dtype == np.uint8:
        expected = expected / 255.0
    result, peak = _peak_maps(_read_map, path)
    assert result.dtype == np.float32
    assert np.array_equal(result, expected)
    assert peak < 1.5  # was 2.0 (float32 copied) and 2.25 (uint8, then a second float map)
