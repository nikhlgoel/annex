"""The native index used on its own (not through ``Collection``) refuses what the reference refuses (L47).

``Collection`` checks width and finiteness before the index sees a vector; a direct caller has only the index.
"""

from __future__ import annotations

import numpy as np
import pytest

from annex.index.hnsw_native import NativeHNSWIndex
from annex.index.space import ExactSpace
from annex.types import Metric

pytest.importorskip("annex_kernel")

DIM = 8


def _index():
    return NativeHNSWIndex(ExactSpace(DIM, Metric("l2")))


@pytest.mark.parametrize("bad", [[1.0], 1.0, [1.0] * 9, [[1.0] * DIM] * 2])
def test_add_refuses_a_vector_of_the_wrong_shape_and_stores_nothing(bad):
    index = _index()
    index.add(0, np.zeros(DIM, dtype=np.float32))
    with pytest.raises(ValueError, match="shape"):
        index.add(1, bad)
    assert len(index.space.data) == 1  # a 1-element vector used to be copied across a whole new row
    assert [k for k, _ in index.search(np.zeros(DIM, dtype=np.float32), 5)] == [0]


def test_add_many_refuses_rows_of_the_wrong_width():
    index = _index()
    with pytest.raises(ValueError, match="shape"):
        index.add_many([0, 1, 2], [[1.0], [2.0], [3.0]])
    assert index.search(np.zeros(DIM, dtype=np.float32), 5) == []


def test_nan_rows_do_not_panic_the_kernel():
    """A comparison that calls NaN equal to everything is not a total order, and Rust's sort panics on it."""
    rng = np.random.default_rng(0)
    index = _index()
    finite = set()
    for key in range(1500):
        row = rng.standard_normal(DIM).astype(np.float32)
        if rng.random() < 0.3:
            row[:] = np.nan
        else:
            finite.add(key)
        index.add(key, row)
    for _ in range(20):
        found = index.search(rng.standard_normal(DIM).astype(np.float32), 50)
        assert (
            found and {k for k, _ in found} <= finite
        )  # NaN ranks last, so it never displaces a row
