"""The graph a build gives is fixed: the digests were made by the build that measured one candidate at a time.

A faster build must give the same links in the same order, levels, entry point, tree, distance count and answers. The
rows are integers and PCG64 uniforms and are not normalised, so every distance is the same on every machine.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from annex import kernel
from annex.config import HNSWConfig, PQConfig
from annex.index.hnsw import HNSWIndex
from annex.index.space import ExactSpace, PQSpace
from annex.types import Metric

DIM = 12
ROWS = 240

#: (metric, rows, M, ef_construction) -> digest. ``ties`` has exact ties everywhere, ``copies`` many rows per node.
DIGESTS = {
    (Metric.L2, "ties", 2, 80): "eb692e59f706ba89ee26fa28",
    (Metric.L2, "copies", 8, 100): "4f51436ff3ee4071477c27ed",
    (Metric.L2, "uniform", 16, 200): "a56a604f53c38e956ee1ccc1",
    (Metric.COSINE, "ties", 8, 100): "592d9309e999c66e7a104959",
    (Metric.COSINE, "copies", 16, 200): "5b9ee243a291c4455c5296af",
    (Metric.COSINE, "uniform", 2, 80): "4d9e0a761841c05a5098dc15",
    (Metric.DOT, "ties", 16, 200): "1638aa46db21476d7ce9990a",
    (Metric.DOT, "copies", 2, 80): "bfa6aab922c4bc440d10809d",
    (Metric.DOT, "uniform", 8, 100): "0e6bea0133687cf61481e476",
}


def _rows(kind: str, n: int = ROWS) -> np.ndarray:
    rng = np.random.default_rng(5)
    if kind == "ties":
        return rng.integers(-2, 3, size=(n, DIM)).astype(np.float32)
    if kind == "copies":
        base = rng.integers(-40, 41, size=(n // 3, DIM)).astype(np.float32)
        return base[rng.integers(0, len(base), n)]
    return rng.random((n, DIM), dtype=np.float32)


def _digest(index: HNSWIndex, queries: np.ndarray) -> str:
    out = [index.entry_point, index.max_level, index.stats()["distance_calls"]]
    for key in sorted(index._levels):  # noqa: SLF001 - the graph itself is what must not change
        level = index.levels_of(key)
        out.append(
            (
                key,
                level,
                index.parent_of(key),
                [index.neighbors(key, lv) for lv in range(level + 1)],
            )
        )
    for mode in ("traverse", "acorn"):
        for q in queries:
            found = index.search(q, 7, ef=20, allow=lambda k: k % 3 == 0, filter_mode=mode)
            out.append([(k, d.hex()) for k, d in found])
            out.append([(k, d.hex()) for k, d in index.search(q, 7, ef=20)])
    return hashlib.sha256(repr(out).encode()).hexdigest()[:24]


def _build(metric: Metric, kind: str, m: int, ef: int) -> str:
    """Single adds, a bulk load, purges and an overwrite: every path that chooses neighbours."""
    rows = _rows(kind)
    config = HNSWConfig(m=m, ef_construction=ef, seed=11)
    index = HNSWIndex(ExactSpace(DIM, metric, capacity=16), config)
    for key in range(ROWS - 80):
        index.add(key, rows[key])
    index.add_many(range(ROWS - 80, ROWS), rows[ROWS - 80 :], share=2, max_batch=64)
    for key in range(0, ROWS, 17):
        index.purge(key)
    index.add(1, rows[0])
    return _digest(index, _rows("uniform", 6) * 4 - 2)


@pytest.mark.parametrize("case", DIGESTS, ids=lambda c: f"{c[0].value}-{c[1]}-M{c[2]}")
def test_the_graph_is_the_one_the_old_build_made(case):
    assert _build(*case) == DIGESTS[case]


@pytest.mark.parametrize("metric", list(Metric), ids=lambda m: m.value)
def test_pairs_at_least_is_the_canonical_comparison(metric):
    # far from the origin, so the fast estimate cancels badly; each limit is on, or one float from, a canonical value
    data = (1000 + np.random.default_rng(3).random((40, 64))).astype(np.float32)
    a, b = np.arange(20), np.arange(20, 40)
    exact = np.array([kernel.canon_gather(data, b, data[i], metric) for i in a])
    for j in range(len(b)):
        for limits in (
            exact[:, j],
            np.nextafter(exact[:, j], np.inf),
            np.nextafter(exact[:, j], -np.inf),
        ):
            found = kernel.pairs_at_least(data, a, b, limits, metric)
            assert np.array_equal(found, exact >= limits[:, None])


@pytest.mark.parametrize("trained", [True, False], ids=["trained", "untrained"])
@pytest.mark.parametrize("keep", [True, False], ids=["originals", "codes"])
def test_a_quantised_space_builds_the_same_graph_one_candidate_at_a_time(keep, trained):
    rows = _rows("uniform")

    def build(block: int | None) -> str:
        space = PQSpace(DIM, Metric.L2, PQConfig(subvectors=4, bits=4), keep_originals=keep)
        if trained:
            space.train(rows)
        if block is not None:
            space.pairs_block = block
        index = HNSWIndex(space, HNSWConfig(m=4, ef_construction=60, seed=11))
        for key, row in enumerate(rows[:120]):
            index.add(key, row)
        return _digest(index, rows[:4])

    assert build(None) == build(1)
