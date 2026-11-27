"""Every score the engine returns is the canonical float64 value, whatever produced it.

The oracle below restates the definition in plain Python (sequential float64 sums, one rounding
per operation) and is compared with ``float.hex()``, so a single differing bit fails.  Everything
here must pass with and without the native extension.
"""

from __future__ import annotations

import functools
import zlib

import numpy as np
import pytest

from annex import kernel
from annex.index.space import ExactSpace
from annex.types import Metric

METRICS = [Metric.L2, Metric.COSINE, Metric.DOT]


# ---------------------------------------------------------------------------------------------
# the oracle
# ---------------------------------------------------------------------------------------------
def canon_ref(row: np.ndarray, query: np.ndarray, metric: Metric) -> float:
    total = 0.0
    if metric is Metric.L2:
        for a, b in zip(row.tolist(), query.tolist(), strict=True):
            t = a - b
            total += t * t
        return total
    for a, b in zip(row.tolist(), query.tolist(), strict=True):
        total += a * b
    return 1.0 - total if metric is Metric.COSINE else -total


def oracle(rows: np.ndarray, query: np.ndarray, metric: Metric, k: int, keys=None):
    """Brute force over ``keys`` (default: every row): ``[(key, distance hex)]`` by (dist, key)."""
    pool = range(len(rows)) if keys is None else [int(x) for x in keys]
    scored = sorted((canon_ref(rows[i], query, metric), i) for i in pool)
    return [(i, d.hex()) for d, i in scored[:k]]


def as_hex(result) -> list[tuple[int, str]]:
    return [(int(key), float(d).hex()) for key, d in result]


def build_space(rows: np.ndarray, metric: Metric) -> ExactSpace:
    space = ExactSpace(rows.shape[1], metric, capacity=max(len(rows), 1))
    for i, row in enumerate(rows):
        space.set(i, row)
    return space


@functools.cache
def random_case(n: int, dim: int, seed: int = 0):
    rng = np.random.default_rng(seed * 1_000_003 + n * 131 + dim)
    rows = np.ascontiguousarray(rng.normal(size=(n, dim)).astype(np.float32))
    query = np.ascontiguousarray(rng.normal(size=dim).astype(np.float32))
    return rows, query


@functools.cache
def full_oracle(n: int, dim: int, metric: Metric):
    rows, query = random_case(n, dim)
    return oracle(rows, query, metric, n)


# ---------------------------------------------------------------------------------------------
# 1. oracle
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("dim", [1, 3, 7, 16, 33, 128, 257])
@pytest.mark.parametrize("n", [1, 5, 300, 3000])
def test_exact_topk_equals_the_brute_force_oracle(metric, dim, n):
    rows, query = random_case(n, dim)
    space = build_space(rows, metric)
    ranked = full_oracle(n, dim, metric)
    for k in (1, 10, n, n + 5):
        assert as_hex(space.exact_topk(query, k, count=n)) == ranked[:k], (k, n)
    keys = np.arange(0, n, 2, dtype=np.int64)  # a filtered scan: fast_gather
    want = oracle(rows, query, metric, 10, keys)
    assert as_hex(space.exact_topk(query, 10, keys)) == want


# ---------------------------------------------------------------------------------------------
# 2. adversarial data
# ---------------------------------------------------------------------------------------------
def _ulp_up(v: np.float32) -> np.float32:
    return np.nextafter(v, np.float32(np.inf))


def family(name: str, rng: np.random.Generator, dim: int):
    """``(rows, query)`` for one adversarial family."""
    n = 80
    query = rng.normal(size=dim).astype(np.float32)
    if name == "identical":
        base = rng.normal(size=dim).astype(np.float32)
        rows = np.vstack([np.tile(base, (50, 1)), rng.normal(size=(30, dim))]).astype(np.float32)
        rows = rows[rng.permutation(len(rows))]
    elif name == "one_ulp":
        base = rng.normal(size=dim).astype(np.float32)
        rows = np.tile(base, (n, 1))
        for i in range(n):
            rows[i, i % dim] = _ulp_up(rows[i, i % dim]) if i % 3 else rows[i, i % dim]
    elif name == "query_duplicates":
        rows = rng.normal(size=(n, dim)).astype(np.float32)
        rows[::7] = query
    elif name == "wide_exponents":
        scale = 10.0 ** rng.integers(-18, 19, size=(n, dim))
        rows = (rng.normal(size=(n, dim)) * scale).astype(np.float32)
        query = (query * 10.0 ** rng.integers(-18, 19, size=dim)).astype(np.float32)
    elif name == "near_f32_max":
        big = np.float32(3.0e38)
        rows = rng.uniform(0.5, 1.0, size=(n, dim)) * rng.choice([-1, 1], size=(n, dim)) * big
        rows = rows.astype(np.float32)
        query = (rng.uniform(0.5, 1.0, size=dim) * big).astype(np.float32)
    elif name == "denormal":
        rows = (rng.normal(size=(n, dim)) * 1e-40).astype(np.float32)
        query = (rng.normal(size=dim) * 1e-40).astype(np.float32)
    elif name == "zeros":
        rows = np.zeros((n, dim), dtype=np.float32)
        rows[::5] = rng.normal(size=(len(rows[::5]), dim))
        query = np.zeros(dim, dtype=np.float32) if dim % 2 else query
    else:  # pragma: no cover
        raise AssertionError(name)
    return np.ascontiguousarray(rows), np.ascontiguousarray(query)


FAMILIES = [
    "identical",
    "one_ulp",
    "query_duplicates",
    "wide_exponents",
    "near_f32_max",
    "denormal",
    "zeros",
]


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("name", FAMILIES)
@pytest.mark.parametrize("dim", [1, 2, 9, 40])
def test_adversarial_families_match_the_oracle(metric, name, dim):
    rng = np.random.default_rng(zlib.crc32(f"{name}/{dim}".encode()))
    rows, query = family(name, rng, dim)
    space = build_space(rows, metric)
    for k in (1, 7, 50, 200):
        assert as_hex(space.exact_topk(query, k)) == oracle(rows, query, metric, k), (name, k)
    keys = np.arange(1, len(rows), 3, dtype=np.int64)
    assert as_hex(space.exact_topk(query, 5, keys)) == oracle(rows, query, metric, 5, keys)


def test_ties_resolve_by_ascending_key():
    row = np.arange(8, dtype=np.float32)
    rows = np.tile(row, (20, 1))
    space = build_space(rows, Metric.L2)
    got = space.exact_topk(row + 1, 5)
    assert [key for key, _ in got] == [0, 1, 2, 3, 4]
    assert len({d for _, d in got}) == 1


def test_an_unknown_norm_is_always_a_candidate():
    """A row whose norm was never recorded (+inf) can be neither dropped nor trusted."""
    rows, query = random_case(300, 16)
    space = build_space(rows, Metric.DOT)
    space._norms[:] = np.inf  # noqa: SLF001 - simulate rows written without norms
    assert as_hex(space.exact_topk(query, 10)) == oracle(rows, query, Metric.DOT, 10)
    assert kernel.info()["canonical_candidates_last"] == 300


def test_the_candidate_set_stays_small_on_ordinary_data():
    rows, query = random_case(3000, 128)
    for metric in METRICS:
        space = build_space(rows, metric)
        space.exact_topk(query, 10)
        assert 10 <= kernel.info()["canonical_candidates_last"] < 60


# ---------------------------------------------------------------------------------------------
# 3. bound soundness
# ---------------------------------------------------------------------------------------------
_RATIOS: list[float] = []


def _bound_ratio(fast, canon, norms, qnorm, metric, dim) -> float:
    """Largest ``|fast - canonical| / bound`` over rows whose fast value is finite."""
    ok = np.isfinite(fast)
    err = np.abs(fast[ok].astype(np.float64) - canon[ok])
    if metric is Metric.L2:
        g, a = kernel.l2_bound(dim)
        bound = g * canon[ok] + a
    else:
        g, a = kernel.dot_bound(dim)
        bound = g * norms[ok] * qnorm + a
        if metric is Metric.COSINE:
            bound = bound + 2.0**-23 * np.abs(canon[ok])
    return float(np.max(err / bound)) if err.size else 0.0


@pytest.mark.parametrize("metric", METRICS)
def test_the_fast_pass_never_exceeds_its_bound(metric):
    rng = np.random.default_rng(2024)
    worst = 0.0
    dims = [1, 2, 3, 5, 8, 17, 33, 64, 128, 257]
    for draw in range(200):
        dim = dims[draw % len(dims)]
        if draw % 4 == 0:
            rows, query = random_case(60, dim, seed=draw)
        else:
            rows, query = family(FAMILIES[draw % len(FAMILIES)], rng, dim)
        canon = kernel.canon_rows(rows, query, metric)
        norms = kernel.row_norms(rows)
        qnorm = float(kernel.row_norms(query.reshape(1, -1))[0])
        keys = np.arange(0, len(rows), 2, dtype=np.int64)
        passes = [
            (kernel.fast_scan(rows, query, metric), canon),
            (kernel.fast_gather(rows, keys, query, metric), canon[keys]),
            (np.concatenate([kernel._fast_rows(query, rows, metric)]), canon),  # noqa: SLF001
        ]
        if kernel.HAS_NATIVE:
            passes.append((kernel._native.fast_scan(rows, query, kernel.metric_tag(metric)), canon))  # noqa: SLF001
        for fast, want in passes:
            sel = norms if len(want) == len(norms) else norms[keys]
            ratio = _bound_ratio(fast, want, sel, qnorm, metric, dim)
            assert ratio <= 1.0, (draw, dim, ratio)
            worst = max(worst, ratio)
    _RATIOS.append(worst)
    print(f"\nmax |fast - canonical| / bound [{metric.value}, {kernel.BACKEND}]: {worst:.4f}")
    # the bound used is twice the textbook one, so at tiny dimensions the ratio can approach 0.5;
    # anything above that means the textbook bound itself was violated
    assert worst <= 0.5 + 1e-9, "bound is within 2x of being violated: investigate"
