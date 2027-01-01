"""The native graph over a product-quantised space against the Python graph, which is the specification.

Both indexes are given the same writes, and everything that is made of them has to be equal: codes, entry point, levels,
neighbour lists, the layer-0 tree, which rows share a node, the distance count, and every answer with its score. The two
kinds of distance are both here: with the originals kept a pair is measured by its vectors, without them by its codes."""

from __future__ import annotations

import numpy as np
import pytest

from annex import Database, kernel
from annex.config import CollectionConfig, HNSWConfig, PQConfig
from annex.errors import IndexError_
from annex.index import build_index
from annex.index.hnsw import HNSWIndex
from annex.index.pq_native import NativePQIndex
from annex.index.space import PQSpace
from annex.types import IndexKind, Metric
from annex.util.math import l2_normalize

pytestmark = pytest.mark.skipif(
    not kernel.HAS_PQ_GRAPH, reason="the installed annex-kernel has no product-quantised graph"
)

DIM = 16
GRAPH = HNSWConfig(m=5, ef_construction=30, ef_search=24, seed=11)
METRICS = list(Metric)
KINDS = ("clustered", "grid", "duplicates")


def rows_of(kind: str, metric: Metric, n: int, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if kind == "clustered":
        rows = rng.normal(size=(8, DIM))[rng.integers(0, 8, n)] + 0.2 * rng.normal(size=(n, DIM))
    elif kind == "grid":  # small integers: distances tie, and centroids are met exactly
        rows = rng.integers(-1, 2, size=(n, DIM))
    else:
        rows = rng.normal(size=(n // 5, DIM))[rng.integers(0, n // 5, n)]
    rows = rows.astype(np.float32)
    return l2_normalize(rows) if metric is Metric.COSINE else rows


def pair(metric: Metric, keep: bool, sample: np.ndarray | None, **pq) -> tuple:
    """A Python and a native index, empty, trained on ``sample`` (``None``: not trained)."""
    config = PQConfig(**{"subvectors": 8, "bits": 4, "train_iters": 4, **pq})
    made = []
    for kind in (HNSWIndex, NativePQIndex):
        space = PQSpace(DIM, metric, config, capacity=16, keep_originals=keep)
        if sample is not None:
            space.train(sample)
        made.append(kind(space, GRAPH, rerank_factor=3))
    return tuple(made)


def both(indexes: tuple, call: str, *args) -> None:
    for index in indexes:
        getattr(index, call)(*args)


def assert_same(py: HNSWIndex, nat: NativePQIndex) -> None:
    count = py.space.count
    assert np.array_equal(py.space._codes[:count], nat.space._codes[: nat.space.count])
    assert (nat.entry_point, nat.max_level) == (py.entry_point, py.max_level)
    for key in range(count):
        try:
            node = py.node_of(key)
        except KeyError:
            with pytest.raises(KeyError):
                nat.node_of(key)
            continue
        assert nat.node_of(key) == node
        assert nat.parent_of(key) == py.parent_of(key)
        assert nat.levels_of(key) == py.levels_of(key)
        for level in range(py.levels_of(key) + 1):
            assert nat.neighbors(key, level) == py.neighbors(key, level), (key, level)
    want, got = py.stats(), nat.stats()
    assert {field: got[field] for field in want} == want


def assert_same_answers(py: HNSWIndex, nat: NativePQIndex, queries: np.ndarray) -> None:
    keep = np.random.default_rng(5).random(py.space.count) < 0.3

    def allow(key: int) -> bool:
        return key < len(keep) and bool(keep[key])

    def masked(key: int) -> bool:
        raise AssertionError("a filter with a mask is not called")

    masked.mask = keep  # type: ignore[attr-defined]
    for q in queries:
        for k, ef in ((1, 4), (7, 24), (7, 90)):
            assert nat.search(q, k, ef=ef) == py.search(q, k, ef=ef)
        for mode in ("traverse", "acorn"):
            for native_filter in (
                allow,
                masked,
            ):  # the reference walks as often, so the distance counts stay equal
                want = py.search(q, 7, allow=allow, filter_mode=mode)
                assert nat.search(q, 7, allow=native_filter, filter_mode=mode) == want


@pytest.mark.parametrize("keep", [True, False], ids=["originals", "codes"])
@pytest.mark.parametrize("metric", METRICS, ids=lambda m: m.value)
@pytest.mark.parametrize("kind", KINDS)
def test_writes_of_every_kind_leave_the_two_graphs_equal(kind, metric, keep):
    data = rows_of(kind, metric, 330)
    queries = np.vstack([data[:3], rows_of(kind, metric, 3 * 5, seed=9)[:3]])
    indexes = pair(metric, keep, data[:200])
    for key in range(240):
        both(indexes, "add", key, data[key])
    assert_same(*indexes)
    assert_same_answers(*indexes, queries)

    rng = np.random.default_rng(8)
    for key in rng.choice(240, 40, replace=False).tolist():
        both(indexes, "remove", key)
    assert_same_answers(*indexes, queries)
    for key in [indexes[0].entry_point, *rng.choice(240, 30, replace=False).tolist()]:
        if key in indexes[0]._levels or key in indexes[0]._carrier:
            both(indexes, "purge", key)
    assert_same(*indexes)
    for i, key in enumerate(rng.choice(240, 30, replace=False).tolist()):  # purged keys among them
        both(indexes, "add", key, data[240 + i])
    for key in range(240, 260):
        both(indexes, "add", key, data[key + 30])
    for key in indexes[0].neighbors(indexes[0].entry_point):
        both(indexes, "relink", key)
    assert_same(*indexes)
    assert_same_answers(*indexes, queries)


@pytest.mark.parametrize("keep", [True, False], ids=["originals", "codes"])
@pytest.mark.parametrize("metric", METRICS, ids=lambda m: m.value)
def test_a_graph_begun_before_training_goes_on_the_same_after_it(metric, keep):
    data = rows_of("duplicates", metric, 260)
    indexes = pair(metric, keep, None)
    for key in range(120):
        both(indexes, "add", key, data[key])
    both(indexes, "purge", 4)
    assert_same(*indexes)
    assert_same_answers(*indexes, data[200:204])
    for index in indexes:
        index.space.train(data[:120])
        assert index.space.is_trained and (index.space._raw is not None) == keep
    for key in range(120, 220):
        both(indexes, "add", key, data[key])
    both(indexes, "purge", 9)
    assert_same(*indexes)
    assert_same_answers(*indexes, data[200:204])


@pytest.mark.parametrize("keep", [True, False], ids=["originals", "codes"])
@pytest.mark.parametrize("shape", [(1, 8), (2, 8), (3, 4), (16, 8)], ids=str)
def test_every_shape_of_quantiser_gives_the_same_graph(shape, keep):
    """With 8 bits there are fewer rows than centroids, so centroids repeat."""
    subvectors, bits = shape
    dim = DIM - DIM % subvectors
    data = rows_of("clustered", Metric.L2, 150)[:, :dim]
    config = PQConfig(subvectors=subvectors, bits=bits, train_iters=3)
    indexes = []
    for kind in (HNSWIndex, NativePQIndex):
        space = PQSpace(dim, Metric.L2, config, keep_originals=keep)
        space.train(data[:100])
        indexes.append(kind(space, GRAPH))
    for key, row in enumerate(data):
        both(tuple(indexes), "add", key, row)
    assert_same(*indexes)
    assert_same_answers(*indexes, data[:4])


def test_bad_arguments_are_refused_and_change_nothing():
    data = rows_of("clustered", Metric.L2, 60)
    py, nat = pair(Metric.L2, False, data)
    assert nat.search(data[0], 3) == []
    both((py, nat), "add_many", range(40), data[:40])
    with pytest.raises(ValueError):
        nat.add(40, data[40][:1])
    with pytest.raises(ValueError):
        nat.search(data[0][:8], 3)
    with pytest.raises(ValueError):
        nat.search(data[0], 3, filter_mode="neither")
    for call in ("purge", "remove"):
        with pytest.raises(IndexError_):
            getattr(nat, call)(50)
    rows, (codes, table, books, pairs) = nat.space.graph_arrays(nat.space.query_context(data[0])[1])
    for arrays in (
        (codes, None, books, pairs),
        (codes, table[:, :8].copy(), books, pairs),
        (codes[:, :4].copy(), table, books, pairs),
    ):
        with pytest.raises(ValueError, match="do not fit"):
            nat._graph.search_rows(rows, data[0], 3, 9, 24, pq=arrays)
    with pytest.raises(IndexError, match="outside the matrix"):
        nat._graph.search_rows(rows, data[0], 3, 9, 24, pq=(codes[:20], table, books, pairs))

    assert_same(py, nat)
    assert_same_answers(py, nat, data[:3])

    def fails(key: int) -> bool:
        raise RuntimeError("from the filter")

    with pytest.raises(RuntimeError, match="from the filter"):
        nat.search(data[0], 3, allow=fails)


def test_the_kernel_decides_which_graph_a_collection_gets(monkeypatch):
    config = CollectionConfig(name="c", dim=DIM, index=IndexKind.HNSW_PQ)
    assert type(build_index(config)) is NativePQIndex
    monkeypatch.setattr(kernel, "HAS_PQ_GRAPH", False)
    assert type(build_index(config)) is HNSWIndex
    monkeypatch.undo()
    monkeypatch.setenv("ANNEX_NATIVE_GRAPH", "0")
    assert type(build_index(config)) is HNSWIndex


@pytest.mark.parametrize("keep", [True, False], ids=["originals", "codes"])
def test_a_collection_answers_the_same_on_both_graphs(tmp_path, monkeypatch, keep):
    data = rows_of("clustered", Metric.L2, 420)
    answers = []
    for native in ("1", "0"):
        monkeypatch.setenv("ANNEX_NATIVE_GRAPH", native)
        pq = PQConfig(subvectors=4, bits=4, train_sample=150, train_iters=4, keep_originals=keep)
        with Database(tmp_path / native) as db:
            c = db.create_collection(
                "c", DIM, index="hnsw_pq", metric="l2", pq=pq, enable_text_index=False
            )
            c.planner.small_collection_threshold = 0
            c.planner.scan_speedup = 0.001
            for i, row in enumerate(data[:400]):
                c.upsert(f"d{i}", row, {"g": i % 3})
            c.upsert("d7", data[401])
            c.delete("d8")
            c.erase("d9")
            found = []
            for q in (data[3], data[410], data[415]):
                for where in (None, {"g": 1}):
                    hits = c.search(q, k=6, filter=where)
                    found.append([(hit.id, hit.score) for hit in hits])
            answers.append(found)
    assert answers[0] == answers[1]
    assert all(answers[0])


def test_arrays_annex_never_passes_are_refused_or_survived_not_panicked_on():
    # a panic is no ``Exception``, and one under the write lock leaves the graph unusable
    rng = np.random.default_rng(0)
    dim, m, k = 16, 8, 16
    codes = rng.integers(0, k, (50, m), dtype=np.uint8)
    table = rng.random((m, k), dtype=np.float32)
    books = rng.random((m, k, dim // m), dtype=np.float32)
    pairs = rng.random((m, k, k), dtype=np.float32)
    good = (codes, table, books, pairs)
    none = np.empty((0, dim), np.float32)
    query = np.zeros(dim, np.float32)
    graph = kernel.HnswGraph(dim, kernel.metric_tag(Metric.L2), 4, 8, 20)
    for key in range(30):
        graph.add(none, key, key % 3, good)

    out_of_range = (np.full_like(codes, 200), table, books, pairs)
    graph.search_rows(none, query, 3, 9, 20, pq=out_of_range)
    graph.add(none, 30, 1, out_of_range)
    graph.purge(none, 5, (out_of_range[0], None, books, pairs))

    empty = (codes, None, books[:, :0], pairs[:, :0, :0])
    with pytest.raises(Exception, match="quantiser"):
        graph.purge(none, 3, empty)
    # m * k wraps to zero, the length of an empty table
    huge = (np.zeros((50, 16), np.uint8), np.empty((0, 2**60), np.float32), None, None)
    with pytest.raises(Exception, match="quantiser"):
        graph.add(none, 31, 1, huge)

    assert len(graph.search_rows(none, query, 0, 0, 0, pq=good)) == 0
    assert len(graph.search_rows(none, query, 3, 9, 20, pq=good)) > 0
