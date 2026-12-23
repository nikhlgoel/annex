"""`Collection._prepare` computes the norm once; its output must equal the earlier three-norm version bit for bit.

The reference below is a frozen copy of the logic before the norms were fused (`check_normalizable`, a float64
norm, `l2_normalize`), so these tests keep holding if the helpers in `annex.util.math` change again.
"""

import numpy as np
import pytest

from annex import Database
from annex.db import UNIT_TOLERANCE
from annex.errors import SchemaError
from annex.types import Metric
from annex.util.math import NORM_FLOOR, validate_vector


def _old_check(vec):
    if not vec.any():
        raise SchemaError("a zero vector has no direction: cosine similarity is undefined for it")
    with np.errstate(over="ignore", under="ignore"):
        norm = float(np.linalg.norm(vec, axis=-1))
    if not norm >= NORM_FLOOR:
        raise SchemaError(
            f"a vector this short (norm {norm:.3g}, below {NORM_FLOOR:g}) cannot be scaled to unit "
            "length: its direction is lost to rounding"
        )
    if not np.isfinite(norm):
        raise SchemaError("a vector this long cannot be scaled to unit length: its norm overflows")


def _old_prepare(col, vector):
    vec = validate_vector(vector, col.config.dim, col.config.dtype)
    if not col.metric.normalizes:
        return vec
    _old_check(vec)
    norm = float(np.sqrt(np.dot(vec.astype(np.float64), vec.astype(np.float64))))
    if abs(norm - 1.0) <= UNIT_TOLERANCE:
        return vec
    norm = np.linalg.norm(vec, axis=-1, keepdims=True)
    return vec / np.maximum(norm, NORM_FLOOR)


def _same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _both(col, vector):
    try:
        old = _old_prepare(col, vector)
    except SchemaError as exc:
        with pytest.raises(SchemaError) as got:
            col._prepare(vector)
        assert str(got.value) == str(exc)
        return None
    new = col._prepare(vector)
    assert _same(old, new), (old.dtype, new.dtype)
    return new


@pytest.fixture(params=[Metric.COSINE, Metric.L2, Metric.DOT], ids=lambda m: m.value)
def col(request, tmp_path):
    db = Database(tmp_path / "db")
    return db.create_collection("c", dim=24, index="flat", metric=request.param.value)


def test_random_vectors_prepare_to_the_same_bits(col):
    rng = np.random.RandomState(7)
    for _ in range(400):
        scale = 10.0 ** rng.uniform(-6, 6)
        _both(col, (rng.normal(size=24) * scale).astype(np.float32))


def test_vectors_at_the_unit_tolerance_edge_keep_their_bits(col):
    rng = np.random.RandomState(8)
    for _ in range(300):
        v = rng.normal(size=24).astype(np.float32)
        v /= np.float32(np.linalg.norm(v))
        for k in (
            1.0,
            1.0 + 2e-7,
            1.0 - 2e-7,
            1.0 + 2.4e-7,
            1.0 + 2.5e-7,
            1.0 - 2.5e-7,
            1.0 + 3e-7,
        ):
            _both(col, (v * np.float32(k)).astype(np.float32))


def test_refused_vectors_are_refused_with_the_same_message(col):
    n = 24
    _both(col, np.zeros(n, dtype=np.float32))
    _both(col, np.full(n, 1e-30, dtype=np.float32))  # norm below the floor
    _both(col, np.full(n, 1e-13, dtype=np.float32))
    _both(col, np.full(n, 1e-12, dtype=np.float32))  # near the floor
    _both(col, np.full(n, 3e38, dtype=np.float32))  # the norm overflows
    _both(col, np.full(n, 1e19, dtype=np.float32))  # squares overflow float32
    _both(col, np.full(n, 1e-20, dtype=np.float32))  # squares underflow
    one_hot = np.zeros(n, dtype=np.float32)
    one_hot[3] = 1e-6
    _both(col, one_hot)


def test_the_result_stays_float32(col):
    v = np.random.RandomState(9).normal(size=24).astype(np.float32) * np.float32(5)
    out = col._prepare(v)
    assert out.dtype == np.float32 and out.shape == (24,)
