"""The native and NumPy kernels must return the same canonical bits.

These tests run whether or not ``annex-kernel`` is installed: the NumPy assertions always run, and
the cross-backend comparisons are skipped when the extension is absent (as on a pure-Python
install).  The canonical definition is restated here in plain Python so neither backend is its
own oracle.
"""

from __future__ import annotations

import numpy as np
import pytest

from annex import kernel
from annex.types import Metric

native_only = pytest.mark.skipif(not kernel.HAS_NATIVE, reason="annex-kernel not installed")

METRICS = list(Metric)


def canon_ref(row, query, metric: Metric) -> float:
    """The canonical distance by definition: sequential float64, one rounding per operation."""
    total = 0.0
    if metric is Metric.L2:
        for a, b in zip(row.tolist(), query.tolist(), strict=True):
            t = a - b
            total += t * t
        return total
    for a, b in zip(row.tolist(), query.tolist(), strict=True):
        total += a * b
    return 1.0 - total if metric is Metric.COSINE else -total


def make_rows(seed: int, n: int, dim: int, *, wild: bool = False) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rows = rng.normal(size=(n, dim)).astype(np.float32)
    if wild:  # exponents spanning 1e-18..1e18 inside one vector
        rows *= (10.0 ** rng.integers(-18, 19, size=(n, dim))).astype(np.float32)
    return np.ascontiguousarray(rows)


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("dim", [1, 2, 3, 7, 16, 33, 64, 257])
@pytest.mark.parametrize("wild", [False, True])
def test_canonical_gather_is_the_definition_bit_for_bit(metric, dim, wild):
    data = make_rows(dim, 23, dim, wild=wild)
    query = make_rows(100 + dim, 1, dim, wild=wild)[0]
    keys = np.array([22, 0, 5, 5, 11, 7, 3], dtype=np.int64)
    got = kernel.canon_gather(data, keys, query, metric)
    assert got.dtype == np.float64
    want = [canon_ref(data[k], query, metric) for k in keys]
    assert [float(g).hex() for g in got] == [float(w).hex() for w in want]
    rows = kernel.canon_rows(data, query, metric)
    assert [float(g).hex() for g in rows] == [
        float(canon_ref(r, query, metric)).hex() for r in data
    ]


@pytest.mark.parametrize("metric", METRICS)
def test_signed_zero_sums_match_the_definition(metric):
    data = np.zeros((3, 5), dtype=np.float32)
    query = np.array([-1, 2, -3, 0, -0.0], dtype=np.float32)
    got = kernel.canon_rows(data, query, metric)
    want = [canon_ref(r, query, metric) for r in data]
    assert [float(g).hex() for g in got] == [float(w).hex() for w in want]


def test_canonical_sum_is_sequential_not_pairwise():
    h = np.float32(2.0**-53)
    row = np.array([1.0, h, h], dtype=np.float32)
    one = np.ones(3, dtype=np.float32)
    assert kernel.canon_rows(row.reshape(1, -1), one, Metric.DOT)[0] == -1.0
    swapped = np.array([h, h, 1.0], dtype=np.float32)
    assert kernel.canon_rows(swapped.reshape(1, -1), one, Metric.DOT)[0] == -(1.0 + 2.0**-52)


@pytest.mark.parametrize("dim", [1, 5, 40])
def test_row_norms_are_canonical(dim):
    data = make_rows(3, 17, dim)
    want = [canon_ref(r, r, Metric.DOT) for r in data]
    got = kernel.row_norms(data)
    assert [float(g).hex() for g in got] == [float(np.sqrt(-w)).hex() for w in want]


def test_canonical_of_no_keys_is_empty():
    data = make_rows(1, 4, 8)
    empty = np.array([], dtype=np.int64)
    assert kernel.canon_gather(data, empty, data[0], Metric.L2).size == 0
    assert kernel.fast_gather(data, empty, data[0], Metric.L2).size == 0
    assert kernel.canon_rows(data[:0], data[0], Metric.L2).size == 0
    assert kernel.fast_scan(data[:0], data[0], Metric.L2).size == 0


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("dim", [1, 7, 33, 128, 257])
def test_fast_pass_is_within_its_bound_of_the_canonical_value(metric, dim):
    data = make_rows(dim, 200, dim)
    query = make_rows(9, 1, dim)[0]
    norms = kernel.row_norms(data)
    qn = float(kernel.row_norms(query.reshape(1, -1))[0])
    canon = kernel.canon_rows(data, query, metric)
    keys = np.arange(0, 200, 3, dtype=np.int64)
    for fast, idx in (
        (kernel.fast_scan(data, query, metric), np.arange(200)),
        (kernel.fast_gather(data, keys, query, metric), keys),
    ):
        err = np.abs(fast.astype(np.float64) - canon[idx])
        if metric is Metric.L2:
            g, a = kernel.l2_bound(dim)
            bound = g * canon[idx] + a
        else:
            g, a = kernel.dot_bound(dim)
            bound = (
                g * norms[idx] * qn
                + a
                + (2.0**-23 * np.abs(canon[idx]) * (metric is Metric.COSINE))
            )
        assert np.all(err <= bound)


def test_select_returns_the_k_smallest():
    dists = np.array([5, 1, 4, 0.5, 9], dtype=np.float32)
    idx, val = kernel.select(dists, 3)
    assert list(idx) == [3, 1, 2]
    assert list(val) == [0.5, 1.0, 4.0]


def test_select_clamps_k_and_handles_zero():
    dists = np.arange(3, dtype=np.float32)
    assert kernel.select(dists, 99)[0].size == 3
    assert kernel.select(dists, 0)[0].size == 0


def test_select_is_stable_on_ties():
    idx, _ = kernel.select(np.ones(5, dtype="float32"), 3)
    assert list(idx) == [0, 1, 2]


def test_info_describes_the_backend():
    payload = kernel.info()
    assert payload["backend"] in ("numpy", "rust")
    assert payload["native_available"] is kernel.HAS_NATIVE
    assert "canonical_candidates_last" in payload
    assert (payload["isa"] is not None) is kernel.HAS_NATIVE


def test_metric_tags_are_stable():
    assert [kernel.metric_tag(m) for m in (Metric.L2, Metric.COSINE, Metric.DOT)] == [0, 1, 2]


# --------------------------------------------------------- cross-backend
@native_only
@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("dim", [1, 3, 16, 65, 200])
def test_native_and_numpy_canonical_values_are_the_same_bits(metric, dim):
    data = make_rows(dim, 301, dim, wild=dim % 2 == 1)
    query = make_rows(77, 1, dim, wild=dim % 2 == 1)[0]
    keys = np.random.default_rng(dim).choice(301, 120, replace=False).astype(np.int64)
    native = kernel._native.canon_gather(  # noqa: SLF001 - deliberately bypassing the dispatcher
        data, keys.astype(np.uint32), query, kernel.metric_tag(metric)
    )
    numpy_ = kernel._canon_rows_numpy(data[keys], query, metric)  # noqa: SLF001
    assert native.tobytes() == numpy_.tobytes()
    assert kernel._native.row_norms(data).tobytes() == (  # noqa: SLF001
        np.array([np.sqrt(-canon_ref(r, r, Metric.DOT)) for r in data]).tobytes()
    )


@native_only
@pytest.mark.parametrize("metric", METRICS)
def test_every_forced_isa_stays_inside_the_bound(metric, monkeypatch):
    """The ISA is fixed per process, so ask a subprocess for each available one."""
    import subprocess
    import sys

    code = (
        "import numpy as np; from annex import kernel; from annex.types import Metric;"
        f"m = Metric({metric.value!r});"
        "rng = np.random.default_rng(1); d = rng.normal(size=(300, 77)).astype('float32');"
        "q = d[3].copy(); f = kernel.fast_scan(d, q, m).astype('float64');"
        "c = kernel.canon_rows(d, q, m); print(kernel.info()['isa'], float(abs(f - c).max()))"
    )
    for isa in kernel._native.available_isa_names():  # noqa: SLF001
        import os

        env = {**os.environ, "ANNEX_KERNEL_ISA": isa}
        out = subprocess.run(
            [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
        ).stdout.split()
        assert out[0] == isa
        assert float(out[1]) < 1e-3


@native_only
def test_native_select_agrees_with_argpartition():
    rng = np.random.default_rng(5)
    dists = rng.normal(size=5000).astype(np.float32)
    idx, _ = kernel.select(dists, 20)
    part = np.argpartition(dists, 19)[:20]
    assert set(idx.tolist()) == set(part.tolist())


@native_only
def test_native_gather_rejects_an_out_of_bounds_key():
    data = make_rows(1, 4, 3)
    with pytest.raises(IndexError):
        kernel._native.canon_gather(  # noqa: SLF001
            data, np.array([10_000], dtype=np.uint32), data[0], 1
        )
    with pytest.raises(IndexError):
        kernel._native.fast_gather(  # noqa: SLF001
            data, np.array([10_000], dtype=np.uint32), data[0], 1
        )


@native_only
def test_native_rejects_an_unknown_metric_and_a_dimension_mismatch():
    data = make_rows(1, 4, 3)
    keys = np.array([0], dtype=np.uint32)
    with pytest.raises(ValueError, match="unknown metric tag"):
        kernel._native.canon_gather(data, keys, data[0], 9)  # noqa: SLF001
    with pytest.raises(ValueError, match="dimensions"):
        kernel._native.fast_gather(data, keys, np.zeros(7, dtype="float32"), 1)  # noqa: SLF001


@native_only
def test_native_rejects_a_non_contiguous_matrix():
    data = make_rows(1, 8, 6)[:, ::2]
    with pytest.raises(ValueError, match="C-contiguous"):
        kernel._native.fast_scan(data, np.zeros(3, dtype="float32"), 0)  # noqa: SLF001
