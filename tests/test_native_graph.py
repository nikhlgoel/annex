"""The native HNSW graph (ADR 0009) against the Python graph it is a port of.

The Python implementation is the specification: a graph built in Rust must equal the one built in
Python, neighbour list for neighbour list, and answer every query identically. The data below includes
the cases that expose a wrong port: duplicate vectors and an integer grid make distances tie, so a
different heap order, a different tie-break or a different entry point after a purge shows up at once.
"""

from __future__ import annotations

import threading

import numpy as np
import pytest

from annex import Database, kernel
from annex.config import HNSWConfig
from annex.index.hnsw import HNSWIndex
from annex.index.hnsw_native import NativeHNSWIndex
from annex.index.space import ExactSpace
from annex.types import Metric

pytestmark = pytest.mark.skipif(
    not kernel.HAS_NATIVE_GRAPH, reason="the installed annex-kernel has no native graph"
)

CFG = HNSWConfig(m=8, ef_construction=40, ef_search=32, seed=11)


def _data(kind: str, n: int, dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if kind == "gaussian":
        return rng.standard_normal((n, dim)).astype(np.float32)
    if kind == "clustered":
        centres = rng.standard_normal((6, dim)) * 3
        return (centres[rng.integers(0, 6, n)] + rng.standard_normal((n, dim)) * 0.3).astype(
            np.float32
        )
    if kind == "duplicates":  # many identical vectors: every distance among them ties
        base = rng.standard_normal((n // 6 + 1, dim)).astype(np.float32)
        return base[rng.integers(0, len(base), n)]
    if kind == "grid":  # small integers: exact ties everywhere
        return rng.integers(-2, 3, size=(n, dim)).astype(np.float32)
    raise AssertionError(kind)


def _pair(kind: str, metric: Metric, n: int = 240, dim: int = 12, seed: int = 3):
    data = _data(kind, n, dim, seed)
    if metric is Metric.COSINE:  # the engine normalises at insert
        norms = np.linalg.norm(data, axis=1, keepdims=True)
        data = np.where(norms > 0, data / np.where(norms > 0, norms, 1), data).astype(np.float32)
    py = HNSWIndex(ExactSpace(dim, metric, capacity=16), CFG)
    nat = NativeHNSWIndex(ExactSpace(dim, metric, capacity=16), CFG)
    for i, v in enumerate(data):
        py.add(i, v)
        nat.add(i, v)
    return py, nat, data


def _assert_same_graph(py: HNSWIndex, nat: NativeHNSWIndex) -> None:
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


def _queries(data: np.ndarray, count: int = 12) -> list[np.ndarray]:
    rng = np.random.default_rng(99)
    picked = [data[i] for i in rng.integers(0, len(data), count // 2)]
    return picked + [
        rng.standard_normal(data.shape[1]).astype(np.float32) for _ in range(count - len(picked))
    ]


KINDS = ("gaussian", "clustered", "duplicates", "grid")
METRICS = (Metric.L2, Metric.COSINE, Metric.DOT)


@pytest.mark.parametrize("metric", METRICS, ids=lambda m: m.value)
@pytest.mark.parametrize("kind", KINDS)
def test_the_native_graph_equals_the_python_graph(kind, metric):
    py, nat, data = _pair(kind, metric)
    _assert_same_graph(py, nat)
    for q in _queries(data):
        for k, ef in ((1, 8), (10, 32), (10, 100)):
            assert nat.search(q, k, ef=ef) == py.search(q, k, ef=ef)


@pytest.mark.parametrize("kind", KINDS)
def test_filters_masks_and_acorn_agree(kind):
    py, nat, data = _pair(kind, Metric.L2)
    rng = np.random.default_rng(5)
    keep = rng.random(len(data)) < 0.4
    bits = list(keep)

    def predicate(key: int) -> bool:
        try:
            return bits[key]
        except IndexError:
            return False

    def masked(key: int) -> bool:  # what the engine's unfiltered predicate looks like
        return predicate(key)

    masked.mask = keep  # type: ignore[attr-defined]
    for q in _queries(data, 8):
        for mode in ("traverse", "acorn"):
            want = py.search(q, 10, ef=48, allow=predicate, filter_mode=mode)
            assert nat.search(q, 10, ef=48, allow=predicate, filter_mode=mode) == want
            assert nat.search(q, 10, ef=48, allow=masked, filter_mode=mode) == want
        assert all(keep[k] for k, _ in want)


def test_a_mask_shorter_than_the_key_range_refuses_the_newer_keys():
    py, nat, data = _pair("gaussian", Metric.L2, n=120)
    short = np.ones(60, dtype=bool)  # keys 60 and above were born after the snapshot

    def allow(key: int) -> bool:
        return key < 60

    allow_masked = lambda key: key < 60  # noqa: E731
    allow_masked.mask = short  # type: ignore[attr-defined]
    q = data[100]
    assert nat.search(q, 8, ef=60, allow=allow_masked) == py.search(q, 8, ef=60, allow=allow)


def test_remove_purge_and_overwrite_keep_the_graphs_equal():
    py, nat, data = _pair("clustered", Metric.L2, n=260)
    rng = np.random.default_rng(8)
    for key in rng.choice(260, 30, replace=False).tolist():
        py.remove(key)
        nat.remove(key)
    _assert_same_graph(py, nat)
    for q in _queries(data, 6):
        assert nat.search(q, 10, ef=60) == py.search(q, 10, ef=60)
    # purge, the entry point included: the first-inserted key of the highest level takes over
    for key in [py.entry_point, *rng.choice(260, 20, replace=False).tolist()]:
        if key in py._levels:  # noqa: SLF001
            py.purge(key)
            nat.purge(key)
    _assert_same_graph(py, nat)
    for q in _queries(data, 6):
        assert nat.search(q, 10, ef=60) == py.search(q, 10, ef=60)
    # overwrite: re-adding an existing key unlinks it first, and a deleted key comes back
    for key in (3, 40, 41):
        if key in py._levels:  # noqa: SLF001
            v = (data[key] + 0.5).astype(np.float32)
            py.add(key, v)
            nat.add(key, v)
    _assert_same_graph(py, nat)
    for q in _queries(data, 6):
        assert nat.search(q, 10, ef=60) == py.search(q, 10, ef=60)


def test_relinking_a_deleted_row_leaves_it_deleted():
    """It gets new links and is still never returned: only ``add`` brings a row back."""
    # rows that are nodes, and copies carried by them
    py, nat, data = _pair("duplicates", Metric.L2, n=120)
    for index in (py, nat):
        for key in range(0, 120, 3):
            index.remove(key)
        for key in range(40):
            index.relink(key)
    _assert_same_graph(py, nat)
    for q in _queries(data, 6):
        found = nat.search(q, 120, ef=240)
        assert found == py.search(q, 120, ef=240)
        assert all(key % 3 for key, _ in found)
    for index in (py, nat):
        index.add(3, data[3])
    _assert_same_graph(py, nat)
    assert 3 in [key for key, _ in nat.search(data[3], 120, ef=240)]


def test_unknown_keys_raise_what_the_python_index_raises():
    py, nat, _ = _pair("gaussian", Metric.L2, n=30)
    with pytest.raises(Exception) as a:
        py.remove(999)
    with pytest.raises(type(a.value)):
        nat.remove(999)
    with pytest.raises(type(a.value)):
        nat.purge(999)
    with pytest.raises(KeyError):
        py.levels_of(999)
    with pytest.raises(KeyError):
        nat.levels_of(999)


def test_empty_index_and_nonpositive_k_return_nothing():
    nat = NativeHNSWIndex(ExactSpace(4, Metric.L2), CFG)
    q = np.zeros(4, dtype=np.float32)
    assert nat.search(q, 5) == []
    nat.add(0, np.ones(4, dtype=np.float32))
    assert nat.search(q, 0) == []
    assert nat.search(q, 5) == [(0, 4.0)]


def _results(db: Database, name: str, queries, filt=None):
    coll = db.open_collection(name)
    return [[(h.id, h.score) for h in coll.search(q, k=10, filter=filt).hits] for q in queries]


def test_a_collection_gives_identical_answers_with_the_native_graph_on_and_off(
    tmp_path, monkeypatch
):
    data = _data("clustered", 300, 12, 21)
    queries = _queries(data, 8)
    out = {}
    for label, flag in (("native", "1"), ("python", "0")):
        monkeypatch.setenv("ANNEX_NATIVE_GRAPH", flag)
        with Database(tmp_path / label) as db:
            coll = db.create_collection("c", dim=12, index="hnsw", metric="l2")
            assert isinstance(coll._index, NativeHNSWIndex) == (flag == "1")  # noqa: SLF001
            coll.upsert_many(
                {"id": f"d{i}", "vector": v, "metadata": {"g": i % 5, "n": i}}
                for i, v in enumerate(data)
            )
            for i in range(0, 300, 7):
                coll.delete(f"d{i}")
            out[label] = (
                _results(db, "c", queries),
                _results(db, "c", queries, {"g": 2}),
                _results(db, "c", queries, {"$or": [{"g": 1}, {"n": {"$gte": 250}}]}),
            )
    assert out["native"] == out["python"]
    assert any(out["native"][0])


def test_concurrent_searches_and_writes_do_not_collide():
    nat = NativeHNSWIndex(ExactSpace(8, Metric.L2, capacity=16), CFG)
    data = _data("gaussian", 400, 8, 1)
    for i in range(100):
        nat.add(i, data[i])
    errors: list[BaseException] = []
    stop = threading.Event()

    def reader():
        rng = np.random.default_rng(2)
        try:
            while not stop.is_set():
                q = rng.standard_normal(8).astype(np.float32)
                nat.search(q, 5, ef=20, allow=lambda k: k % 2 == 0)  # a callback, GIL held in Rust
                nat.search(q, 5, ef=20)
        except BaseException as exc:  # noqa: BLE001 - the test reports whatever happened
            errors.append(exc)

    threads = [threading.Thread(target=reader) for _ in range(3)]
    for t in threads:
        t.start()
    try:
        for i in range(100, 400):
            nat.add(i, data[i])
    except BaseException as exc:  # noqa: BLE001
        errors.append(exc)
    stop.set()
    for t in threads:
        t.join(timeout=30)
    assert not errors, errors
    assert nat.size == 400
