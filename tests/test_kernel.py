"""The native and NumPy backends must be numerically interchangeable.

These tests run whether or not ``annex-kernel`` is installed: the NumPy
assertions always run, and the cross-backend comparisons are skipped when the
extension is absent (as it is on a pure-Python install).
"""

from __future__ import annotations

import numpy as np
import pytest

from annex import kernel
from annex.types import Metric
from annex.util.math import l2_normalize

native_only = pytest.mark.skipif(not kernel.HAS_NATIVE, reason="annex-kernel not installed")


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(17)
    return np.ascontiguousarray(l2_normalize(rng.normal(size=(2000, 32)).astype("float32")))


@pytest.mark.parametrize("metric", list(Metric))
def test_gather_matches_the_definition(data, metric):
    keys = np.array([3, 17, 512, 1999], dtype=np.int64)
    got = kernel.gather(data, keys, data[5], metric)
    rows = data[keys]
    if metric is Metric.L2:
        want = np.sum((rows - data[5]) ** 2, axis=1)
    elif metric is Metric.COSINE:
        want = 1 - rows @ data[5]
    else:
        want = -(rows @ data[5])
    assert np.allclose(got, want, atol=1e-4)


def test_gather_of_no_keys_is_empty(data):
    assert kernel.gather(data, np.array([], dtype=np.int64), data[0], Metric.COSINE).size == 0


def test_scan_matches_the_definition(data):
    assert np.allclose(kernel.scan(data, data[9], Metric.COSINE), 1 - data @ data[9], atol=1e-4)


def test_scan_of_an_empty_matrix_is_empty():
    empty = np.zeros((0, 4), dtype="float32")
    assert kernel.scan(empty, np.zeros(4, "float32"), Metric.L2).size == 0


def test_select_returns_the_k_smallest(data):
    dists = kernel.scan(data, data[11], Metric.COSINE)
    idx, val = kernel.select(dists, 5)
    assert idx[0] == 11
    assert list(val) == sorted(val)
    assert np.allclose(val, dists[idx], atol=1e-6)


def test_select_clamps_k_and_handles_zero(data):
    dists = kernel.scan(data[:3], data[0], Metric.COSINE)
    assert kernel.select(dists, 99)[0].size == 3
    assert kernel.select(dists, 0)[0].size == 0


def test_select_is_stable_on_ties():
    idx, _ = kernel.select(np.ones(5, dtype="float32"), 3)
    assert list(idx) == [0, 1, 2]


def test_info_describes_the_backend():
    payload = kernel.info()
    assert payload["backend"] in ("numpy", "rust")
    assert payload["native_available"] is kernel.HAS_NATIVE


def test_metric_tags_are_stable():
    assert [kernel.metric_tag(m) for m in (Metric.L2, Metric.COSINE, Metric.DOT)] == [0, 1, 2]


# --------------------------------------------------------- cross-backend
@native_only
@pytest.mark.parametrize("n_keys", [1, 8, 47, 48, 49, 200, 2000])
@pytest.mark.parametrize("metric", list(Metric))
def test_backends_agree_across_the_gather_threshold(data, n_keys, metric):
    """The dispatcher switches backends at NATIVE_GATHER_MAX; results must not."""
    rng = np.random.default_rng(n_keys)
    keys = rng.choice(data.shape[0], n_keys, replace=False).astype(np.int64)
    native = kernel._native.gather(  # noqa: SLF001 - deliberately bypassing the dispatcher
        data, keys.astype(np.uint32), np.ascontiguousarray(data[1]), kernel.metric_tag(metric)
    )
    numpy_ = kernel._numpy_distances(data[1], data[keys], metric)  # noqa: SLF001
    assert np.allclose(native, numpy_, atol=1e-4)


@native_only
def test_native_scan_agrees_with_numpy(data):
    assert np.allclose(
        kernel.native_scan(data, data[3], Metric.COSINE),
        kernel._numpy_distances(data[3], data, Metric.COSINE),  # noqa: SLF001
        atol=1e-4,
    )


@native_only
def test_native_select_agrees_with_argpartition(data):
    dists = kernel.scan(data, data[42], Metric.COSINE)
    idx, _ = kernel.select(dists, 20)
    part = np.argpartition(dists, 19)[:20]
    assert set(idx.tolist()) == set(part[np.argsort(dists[part])].tolist())


@native_only
def test_native_gather_rejects_an_out_of_bounds_key(data):
    with pytest.raises(IndexError):
        kernel._native.gather(  # noqa: SLF001
            data,
            np.array([10_000], dtype=np.uint32),
            np.ascontiguousarray(data[0]),
            1,
        )


@native_only
def test_native_gather_rejects_an_unknown_metric(data):
    with pytest.raises(ValueError, match="unknown metric tag"):
        kernel._native.gather(  # noqa: SLF001
            data,
            np.array([0], dtype=np.uint32),
            np.ascontiguousarray(data[0]),
            9,
        )


@native_only
def test_native_gather_rejects_a_dimension_mismatch(data):
    with pytest.raises(ValueError, match="dimensions"):
        kernel._native.gather(  # noqa: SLF001
            data,
            np.array([0], dtype=np.uint32),
            np.zeros(7, dtype="float32"),
            1,
        )


@native_only
def test_engine_search_is_identical_with_the_native_backend(tmp_path, data):
    """End to end: the same query must return the same ids under both backends."""
    from annex import Database

    coll = Database(tmp_path / "kb").create_collection("c", dim=32)
    for i, vec in enumerate(data[:800]):
        coll.upsert(f"d{i}", vec)
    query = data[900]

    with_native = coll.search(query, k=10, ef=128).ids()
    original = kernel.HAS_NATIVE
    try:
        kernel.HAS_NATIVE = False
        without = coll.search(query, k=10, ef=128).ids()
    finally:
        kernel.HAS_NATIVE = original
    assert with_native == without
