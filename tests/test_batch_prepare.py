"""``search_many`` prepares its queries as one matrix; it must give what preparing them one by one gives, bit for bit,
and refuse what that refuses with the same error."""

from __future__ import annotations

import numpy as np
import pytest

import annex
from annex.db import UNIT_TOLERANCE


def _collection(path, dim: int, metric: str):
    return annex.Database(str(path)).create_collection("s", dim=dim, metric=metric, index="hnsw")


def _rows(dim: int) -> np.ndarray:
    rng = np.random.default_rng(dim)
    plain = rng.normal(size=(64, dim)).astype(np.float32)
    unit = plain / np.linalg.norm(plain, axis=1, keepdims=True)
    # lengths on and either side of the unit-length line, where the two ways of summing could disagree
    line = [
        unit[:16] * np.float32(1.0 + s * UNIT_TOLERANCE * f)
        for s in (1, -1)
        for f in (0.5, 0.99, 1.0, 1.01, 2.0)
    ]
    tiny, huge = plain[:4] * np.float32(1e-8), plain[:4] * np.float32(1e16)
    return np.concatenate([plain, unit, *line, tiny, huge]).astype(np.float32)


@pytest.mark.parametrize("metric", ["cosine", "l2", "dot"])
@pytest.mark.parametrize("dim", [2, 3, 7, 16, 31, 128, 129, 384, 1536])
def test_rows_prepared_together_match_rows_prepared_alone(tmp_path, dim, metric):
    c = _collection(tmp_path, dim, metric)
    matrix = _rows(dim)
    together = c._prepare_rows(matrix)
    alone = np.array([c._prepare(row) for row in matrix], dtype=np.float32)
    assert together.tobytes() == alone.tobytes()
    assert not np.shares_memory(together, matrix)


@pytest.mark.parametrize("bad", [0.0, np.nan, np.inf])
def test_a_bad_row_is_refused_as_it_is_alone(tmp_path, bad):
    c = _collection(tmp_path, 8, "cosine")
    matrix = np.ones((5, 8), dtype=np.float32)
    matrix[3] = bad
    with pytest.raises(annex.SchemaError) as alone:
        c._prepare(matrix[3])
    with pytest.raises(annex.SchemaError) as together:
        c._prepare_rows(matrix)
    assert str(together.value) == str(alone.value)
