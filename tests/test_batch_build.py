"""The bulk build (``add_many``): planned batches, committed in key order, on every core.

Three things are asserted, none of them "it is faster":

* the native build equals the pure-Python reference (the specification), neighbour list for neighbour list, on data that
  ties on purpose, in every metric and for several batch plans;
* the graph does not depend on how many threads planned it, or on which thread won which point;
* the graph is as good as the one ``add`` makes (recall at equal beam width), with every degree inside its cap.
"""

from __future__ import annotations

import threading

import numpy as np
import pytest

from annex import Database, kernel
from annex.config import HNSWConfig
from annex.errors import IndexError_
from annex.index import hnsw as hnsw_module
from annex.index.hnsw import HNSWIndex
from annex.index.hnsw_native import NativeHNSWIndex
from annex.index.space import ExactSpace
from annex.types import Metric

try:  # CI's pure-Python jobs have no native kernel; the whole module is skipped there
    import annex_kernel
except ImportError:  # pragma: no cover - exercised only without the kernel
    annex_kernel = None

pytestmark = pytest.mark.skipif(
    not kernel.HAS_NATIVE_GRAPH, reason="the installed annex-kernel has no native graph"
)

CFG = HNSWConfig(m=8, ef_construction=40, ef_search=32, seed=11)
KINDS = ("gaussian", "clustered", "duplicates", "grid")
METRICS = (Metric.L2, Metric.COSINE, Metric.DOT)
PLANS = {
    "default": {},
    "wide": {"share": 2, "max_batch": 64},
    "narrow": {"share": 4, "max_batch": 16},
}


def _data(kind: str, n: int, dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if kind == "gaussian":
        return rng.standard_normal((n, dim)).astype(np.float32)
    if kind == "clustered":
        centres = rng.standard_normal((6, dim)) * 3
        return (centres[rng.integers(0, 6, n)] + rng.standard_normal((n, dim)) * 0.3).astype(
            np.float32
        )
    if kind == "duplicates":
        base = rng.standard_normal((n // 6 + 1, dim)).astype(np.float32)
        return base[rng.integers(0, len(base), n)]
    if kind == "grid":
        return rng.integers(-2, 3, size=(n, dim)).astype(np.float32)
    raise AssertionError(kind)


def _prepared(kind: str, metric: Metric, n: int, dim: int, seed: int = 3) -> np.ndarray:
    data = _data(kind, n, dim, seed)
    if metric is Metric.COSINE:
        norms = np.linalg.norm(data, axis=1, keepdims=True)
        data = np.where(norms > 0, data / np.where(norms > 0, norms, 1), data).astype(np.float32)
    return data


def _graphs(data: np.ndarray, metric: Metric, **plan):
    n, dim = data.shape
    py = HNSWIndex(ExactSpace(dim, metric, capacity=16), CFG)
    nat = NativeHNSWIndex(ExactSpace(dim, metric, capacity=16), CFG)
    py.add_many(np.arange(n), data, **plan)
    nat.add_many(np.arange(n), data, **plan)
    return py, nat


def _same(py: HNSWIndex, nat: NativeHNSWIndex) -> None:
    assert nat.entry_point == py.entry_point
    assert nat.max_level == py.max_level
    assert nat.size == py.size
    for key, level in py._levels.items():  # noqa: SLF001 - the reference's internals
        assert nat.levels_of(key) == level, key
        for lv in range(level + 1):
            assert nat.neighbors(key, lv) == py.neighbors(key, lv), (key, lv)
    a, b = py.stats(), nat.stats()
    for field in ("size", "nodes", "deleted", "levels", "avg_degree_l0", "distance_calls"):
        assert a[field] == b[field], field


# every kind in every metric under the default plan; the other plans (bigger and smaller batches) on the tie-heaviest kinds in L2
CASES = [(k, m, "default") for k in KINDS for m in METRICS] + [
    (k, Metric.L2, plan) for k in ("duplicates", "grid", "clustered") for plan in ("wide", "narrow")
]


@pytest.mark.parametrize(("kind", "metric", "plan"), CASES, ids=lambda x: getattr(x, "value", x))
def test_the_native_bulk_build_equals_the_python_reference(kind, metric, plan):
    data = _prepared(kind, metric, 320, 12)
    py, nat = _graphs(data, metric, **PLANS[plan])
    _same(py, nat)
    rng = np.random.default_rng(5)
    for q in [data[i] for i in rng.integers(0, len(data), 3)] + [
        rng.standard_normal(12).astype(np.float32)
    ]:
        for k, ef in ((1, 8), (10, 64)):
            assert nat.search(q, k, ef=ef) == py.search(q, k, ef=ef)


def test_the_plan_constants_of_the_reference_and_the_kernel_are_the_same():
    """Every other test names its plan, so a reference and a kernel with different defaults would pass them; this one does not."""
    assert annex_kernel.batch_plan() == (hnsw_module.BATCH_SHARE, hnsw_module.BATCH_MAX)


@pytest.mark.parametrize("kind", ("gaussian", "duplicates"))
def test_the_graph_is_the_same_for_every_number_of_threads(kind):
    data = _prepared(kind, Metric.L2, 1500, 16, seed=8)
    n, dim = data.shape
    digests = []
    for threads in (
        1,
        2,
        3,
        8,
        16,
        1,
        8,
    ):  # and again: who wins which point changes from run to run
        nat = NativeHNSWIndex(ExactSpace(dim, Metric.L2, capacity=16), CFG)
        nat.add_many(np.arange(n), data, threads=threads)
        digests.append(
            (
                nat.entry_point,
                tuple(
                    tuple(nat.neighbors(k, lv))
                    for k in range(n)
                    for lv in range(nat.levels_of(k) + 1)
                ),
                nat.stats()["distance_calls"],
            )
        )
    assert all(d == digests[0] for d in digests)


def test_the_environment_sets_the_default_number_of_threads(monkeypatch):
    data = _prepared("gaussian", Metric.L2, 800, 8)
    n, dim = data.shape
    graphs = []
    for threads in ("1", "4"):
        monkeypatch.setenv("ANNEX_BUILD_THREADS", threads)
        nat = NativeHNSWIndex(ExactSpace(dim, Metric.L2, capacity=16), CFG)
        nat.add_many(np.arange(n), data)
        graphs.append([nat.neighbors(k, 0) for k in range(n)])
    assert graphs[0] == graphs[1]


def test_a_batch_of_one_key_is_add_and_calls_can_be_mixed_and_split():
    data = _prepared("clustered", Metric.L2, 400, 12)
    n, dim = data.shape
    seq = NativeHNSWIndex(ExactSpace(dim, Metric.L2, capacity=16), CFG)
    for i, v in enumerate(data):
        seq.add(i, v)
    one = NativeHNSWIndex(ExactSpace(dim, Metric.L2, capacity=16), CFG)
    for i, v in enumerate(data):
        one.add_many(
            np.array([i]), v[None, :]
        )  # one key per call: `add`, neighbour list for neighbour list
    assert [one.neighbors(k, 0) for k in range(n)] == [seq.neighbors(k, 0) for k in range(n)]
    # the reference and the native build agree on a sequence of calls of every size, with `add` among them
    py = HNSWIndex(ExactSpace(dim, Metric.L2, capacity=16), CFG)
    nat = NativeHNSWIndex(ExactSpace(dim, Metric.L2, capacity=16), CFG)
    cuts = [0, 1, 30, 31, 200, 201, 400]
    for lo, hi in zip(cuts, cuts[1:], strict=False):
        if hi - lo == 1:
            py.add(lo, data[lo])
            nat.add(lo, data[lo])
        else:
            py.add_many(np.arange(lo, hi), data[lo:hi])
            nat.add_many(np.arange(lo, hi), data[lo:hi])
    _same(py, nat)


def _recall(index, data, queries, truth, ef):
    hit = 0
    for q, want in zip(queries, truth, strict=True):
        hit += len({k for k, _ in index.search(q, 10, ef=ef)} & set(want))
    return hit / (10 * len(queries))


@pytest.mark.parametrize("kind", ("clustered", "gaussian"))
def test_the_bulk_graph_is_as_good_as_the_sequential_one(kind):
    n, dim = 5000, 24
    data = _prepared(kind, Metric.L2, n, dim, seed=21)
    rng = np.random.default_rng(22)
    queries = (data[rng.integers(0, n, 100)] + 0.05 * rng.standard_normal((100, dim))).astype(
        np.float32
    )
    d2 = ((queries[:, None, :] - data[None, :, :]) ** 2).sum(-1)
    truth = np.argsort(d2, axis=1, kind="stable")[:, :10]
    seq = NativeHNSWIndex(ExactSpace(dim, Metric.L2, capacity=16), CFG)
    for i, v in enumerate(data):
        seq.add(i, v)
    bulk = NativeHNSWIndex(ExactSpace(dim, Metric.L2, capacity=16), CFG)
    bulk.add_many(np.arange(n), data)
    for ef in (16, 32, 64, 128):
        a, b = _recall(seq, data, queries, truth, ef), _recall(bulk, data, queries, truth, ef)
        assert b >= a - 0.01, f"ef {ef}: bulk {b:.4f} against sequential {a:.4f}"
    # structure: every degree inside its cap (on layer 0 the links of the spanning tree may come on top of it: at most
    # one parent and M children), no node without any link
    parent = [bulk.parent_of(k) for k in range(n)]
    for key in range(n):
        for lv in range(bulk.levels_of(key) + 1):
            links = bulk.neighbors(key, lv)
            tree = sum(parent[key] == x or parent[x] == key for x in links)
            assert tree <= CFG.m + 1
            assert len(links) <= (CFG.m_max0 + tree if lv == 0 else CFG.m)
    assert all(bulk.neighbors(k, 0) for k in range(n))


def test_bad_input_is_refused_and_changes_nothing():
    data = _prepared("gaussian", Metric.L2, 100, 8)
    nat = NativeHNSWIndex(ExactSpace(8, Metric.L2, capacity=16), CFG)
    nat.add_many(np.arange(50), data[:50])
    before = [nat.neighbors(k, 0) for k in range(50)]
    for keys, rows in (
        (np.array([10, 60]), data[:2]),  # a key already in the graph
        (np.array([60, 60]), data[:2]),  # a key twice
        (np.array([60, 61, 62]), data[:2]),  # too few rows
    ):
        with pytest.raises((IndexError_, ValueError)):
            nat.add_many(keys, rows)
        assert [nat.neighbors(k, 0) for k in range(50)] == before
        assert nat.stats()["nodes"] == 50
    nat.add_many(np.array([], dtype=np.int64), np.zeros((0, 8), dtype=np.float32))
    nat.add_many(np.arange(50, 100), data[50:])  # and a good call still works afterwards
    assert nat.stats()["nodes"] == 100
    py = HNSWIndex(ExactSpace(8, Metric.L2, capacity=16), CFG)
    py.add_many(np.arange(5), data[:5])
    with pytest.raises(IndexError_):
        py.add_many(np.array([3, 9]), data[:2])


# ---- the collection ------------------------------------------------------------------------------------------


def _collection(tmp_path, dim=16, metric="l2"):
    db = Database(tmp_path / "db")
    return db, db.create_collection("c", dim, metric=metric, index="hnsw")


def _records(data, offset=0):
    return [
        {"id": f"d{offset + i}", "vector": v, "metadata": {"g": (offset + i) % 5}}
        for i, v in enumerate(data)
    ]


def test_a_bulk_upsert_gives_a_searchable_collection_and_survives_reopen(tmp_path):
    data = _prepared("clustered", Metric.L2, 2500, 16, seed=4)
    db, c = _collection(tmp_path)
    assert c._index.bulk_build  # noqa: SLF001
    assert c.upsert_many(_records(data)) == len(data)
    assert len(c) == len(data)
    rng = np.random.default_rng(6)
    qs = data[rng.integers(0, len(data), 40)] + 0.02 * rng.standard_normal((40, 16)).astype(
        np.float32
    )
    d2 = ((qs[:, None, :] - data[None, :, :]) ** 2).sum(-1)
    truth = np.argsort(d2, axis=1, kind="stable")[:, :10]

    def recall(col):
        hit = 0
        for q, want in zip(qs, truth, strict=True):
            hit += len(
                {int(h.id[1:]) for h in col.search(q, k=10, ef=64).hits} & set(want.tolist())
            )
        return hit / (10 * len(qs))

    before = recall(c)
    assert before >= 0.95, before
    exact = c.search(
        qs[0], k=10, filter={"g": {"$lt": 5}}, certify=True
    )  # the exact path is untouched by how the graph was built
    assert c.verify(exact.certificate, qs[0])["ok"]
    db.close()
    db = Database(tmp_path / "db")  # reopen: the graph is rebuilt, in bulk, from the stored records
    c = db.open_collection("c")
    assert c._index.bulk_build  # noqa: SLF001
    assert recall(c) >= 0.95
    assert c.get("d7").metadata == {"g": 2}
    db.close()


def test_single_upserts_bulk_upserts_deletes_and_overwrites_mix(tmp_path):
    data = _prepared("gaussian", Metric.L2, 900, 16, seed=2)
    db, c = _collection(tmp_path)
    for i in range(40):
        c.upsert(f"d{i}", data[i], {"g": i % 5})
    c.upsert_many(_records(data[40:700], 40))
    for i in range(0, 700, 11):
        c.delete(f"d{i}")
    c.upsert_many(_records(data[:30] + 1.0, 0))  # overwrites: new versions of d0..d29
    c.upsert_many(_records(data[700:], 700))
    live = [i for i in range(900) if not (i % 11 == 0 and i >= 30 and i < 700)]
    assert sorted(h.id for h in c.search(data[500], k=10, filter={"g": {"$lt": 9}}).hits)
    hit = c.search(data[800], k=1, ef=64).hits[0]
    assert hit.id == "d800"
    gone = c.search(data[11], k=5, ef=64).hits  # d11 was deleted and not rewritten
    assert "d11" not in [h.id for h in gone]
    assert c.get("d5") is not None and live
    db.close()


def test_readers_never_see_a_row_that_is_not_written_yet(tmp_path):
    """While a bulk upsert is running, every hit a reader gets has its real vector (a version is visible only after its row is)."""
    data = _prepared("gaussian", Metric.L2, 6000, 16, seed=9) + 5.0  # no all-zero row exists
    db, c = _collection(tmp_path)
    c.upsert_many(_records(data[:500]))
    stop, bad, seen = threading.Event(), [], []

    def reader():
        rng = np.random.default_rng(1)
        while not stop.is_set():
            try:
                res = c.search(data[int(rng.integers(0, 500))], k=5, ef=32, include_vectors=True)
                for h in res.hits:
                    if not np.any(h.vector):
                        bad.append(("zero vector", h.id))
                seen.append(len(res.hits))
            except Exception as exc:  # noqa: BLE001
                bad.append(repr(exc))

    t = threading.Thread(target=reader)
    t.start()
    try:
        for lo in range(500, 6000, 1100):
            c.upsert_many(_records(data[lo : lo + 1100], lo))
    finally:
        stop.set()
        t.join()
    assert not bad, bad[:3]
    assert len(seen) > 5
    db.close()


# ---- two defects of the kernel the bulk build brought to light (RESULTS R51) --------------------------------------------------


def _index_with_a_hot_reader(n0=1500, extra=250, dim=16):
    rng = np.random.default_rng(0)
    data = rng.standard_normal((n0 + extra, dim)).astype(np.float32)
    idx = NativeHNSWIndex(ExactSpace(dim, Metric.L2, capacity=16), CFG)
    for i in range(n0):
        idx.add(i, data[i])
    return idx, data


def test_a_writer_is_not_starved_by_a_tight_loop_of_searches():
    """With a polling lock, 300 single adds took 28.5 s behind one reader doing searches back to back (RESULTS R51); with a
    writer that is let in, they take milliseconds. The bound is generous: this guards against minutes, not against a slow CI."""
    import time

    idx, data = _index_with_a_hot_reader()
    stop, errors = threading.Event(), []

    def reader():
        while not stop.is_set():
            try:
                idx.search(data[1], 5, ef=32)
            except Exception as exc:  # noqa: BLE001
                errors.append(repr(exc))

    t = threading.Thread(target=reader)
    t.start()
    time.sleep(0.1)
    t0 = time.perf_counter()
    for i in range(1500, 1750):
        idx.add(i, data[i])
    elapsed = time.perf_counter() - t0
    stop.set()
    t.join()
    assert elapsed < 10, f"250 adds took {elapsed:.1f} s behind a reader"
    assert not errors, errors[
        :3
    ]  # and the reader, whose view of the matrix goes stale as rows are added, never fails


def test_a_bulk_write_is_not_starved_either_and_readers_see_a_consistent_graph():
    import time

    idx, data = _index_with_a_hot_reader(n0=1500, extra=250)
    stop, errors = threading.Event(), []

    def reader():
        while not stop.is_set():
            try:
                for key, dist in idx.search(data[2], 5, ef=32):
                    assert 0 <= key < 1750 and np.isfinite(dist)
            except Exception as exc:  # noqa: BLE001
                errors.append(repr(exc))

    t = threading.Thread(target=reader)
    t.start()
    time.sleep(0.1)
    t0 = time.perf_counter()
    idx.add_many(np.arange(1500, 1750), data[1500:])
    elapsed = time.perf_counter() - t0
    stop.set()
    t.join()
    assert elapsed < 10, f"a bulk add of 250 took {elapsed:.1f} s behind a reader"
    assert not errors, errors[:3]


class _StaleOnce(ExactSpace):
    """A space whose next ``data`` is the matrix as it was a moment ago: what a search sees when a writer slips in between its
    looking at the matrix and its taking the graph's lock."""

    stale = None

    @property
    def data(self):
        if self.stale is not None:
            view, self.stale = self.stale, None
            return view
        return ExactSpace.data.fget(self)


def test_a_search_with_a_stale_view_of_the_matrix_takes_a_fresh_one():
    rng = np.random.default_rng(1)
    data = rng.standard_normal((101, 8)).astype(np.float32)
    space = _StaleOnce(8, Metric.L2, capacity=16)
    idx = NativeHNSWIndex(space, CFG)
    for i in range(100):
        idx.add(i, data[i])
    stale = space.data  # 100 rows
    idx.add(
        100, data[100]
    )  # a writer got in: the graph now has a key the stale view has no row for
    space.stale = stale
    found = idx.search(
        data[100], 1, ef=32
    )  # the first attempt uses the stale view, is refused, and goes again
    assert found[0][0] == 100
    assert space.stale is None  # the stale view was the one that was tried first
    # an error that is not about a stale view is not swallowed
    with pytest.raises(ValueError):
        idx.search(data[0], 1, ef=32, filter_mode="no-such-mode")
