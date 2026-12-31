"""Every row stays within reach of the graph walk, whatever is written (L53), and copies do not hide their neighbours (L44).

Pruning alone promises neither. Each node keeps the links the heuristic likes best, so a node can lose its last inbound
link, and rows with equal vectors used to link only to each other. Two rules make the promise, and these tests hold them
to it in both backends: layer 0 holds a spanning tree whose links are never pruned, and rows with the same bytes share
one node. ``m`` is 2 to 5 here because that is where pruning cuts nodes off most readily.
"""

from __future__ import annotations

import sys
from collections import deque

import numpy as np
import pytest

from annex import Database, kernel
from annex.config import HNSWConfig, PQConfig
from annex.coverage import graph_coverage, repair_graph
from annex.errors import CorruptionError
from annex.index.hnsw import HNSWIndex
from annex.index.space import ExactSpace, PQSpace
from annex.types import Metric

DIM = 3
KINDS = ("gaussian", "duplicates", "one vector", "grid")
METRICS = (Metric.L2, Metric.COSINE, Metric.DOT)

native = pytest.param(
    "native",
    marks=pytest.mark.skipif(
        not kernel.HAS_NATIVE_GRAPH, reason="the installed annex-kernel has no native graph"
    ),
)


def _index(backend: str, metric: Metric, m: int, seed: int, dim: int = DIM):
    if backend == "python":
        cls = HNSWIndex
    else:
        from annex.index.hnsw_native import NativeHNSWIndex as cls
    return cls(ExactSpace(dim, metric, capacity=4), HNSWConfig(m=m, ef_construction=12, seed=seed))


def _pool(kind: str, metric: Metric, rng, n: int = 300) -> np.ndarray:
    if kind == "duplicates":
        base = rng.normal(size=(8, DIM))
        rows = base[rng.integers(0, 8, n)]
    elif kind == "one vector":  # three rows in four are the same
        rows = rng.normal(size=(n, DIM))
        rows[rng.random(n) < 0.75] = rows[0]
    elif kind == "grid":
        rows = rng.integers(-1, 2, size=(n, DIM)).astype(float)
    else:
        rows = rng.normal(size=(n, DIM))
    rows = rows.astype(np.float32)
    if metric is Metric.COSINE:  # the engine normalises at insert
        norms = np.linalg.norm(rows, axis=1, keepdims=True)
        rows = (rows / np.where(norms > 0, norms, 1)).astype(np.float32)
    return rows


def _node(index, key: int) -> int:
    """The node that carries a row (before L44 every row was its own)."""
    return index.node_of(key) if hasattr(index, "node_of") else key


def _cut_off(index, keys) -> set[int]:
    """Rows the walk cannot reach from the entry point, or from which it cannot reach the entry point, on layer 0."""
    nodes = {_node(index, k) for k in keys}
    out = {n: index.neighbors(n, 0) for n in nodes}
    into: dict[int, list[int]] = {n: [] for n in nodes}
    for n, links in out.items():
        for x in links:
            into[x].append(n)
    whole = nodes
    for links in (out, into):
        seen, todo = {index.entry_point}, deque([index.entry_point])
        while todo:
            for x in links[todo.popleft()]:
                if x not in seen:
                    seen.add(x)
                    todo.append(x)
        whole = whole & seen
    return {k for k in keys if _node(index, k) not in whole}


def _check(index, rows: dict[int, np.ndarray], deleted: set[int], query: np.ndarray, rng) -> None:
    assert index.size == len(rows) - len(deleted)
    if not rows:
        assert index.entry_point is None
        return
    assert _cut_off(index, rows) == set()
    live = set(rows) - deleted
    # a walk as wide as the collection returns all of it, and a filtered one all that passes
    found = [k for k, _ in index.search(query, len(rows), ef=len(rows))]
    assert set(found) == live and len(found) == len(live)
    keep = {k for k in rows if rng.random() < 0.3}
    wide = [k for k, _ in index.search(query, len(rows), ef=len(rows), allow=keep.__contains__)]
    assert set(wide) == live & keep
    # and at any width a walk is short only when fewer rows may be returned
    assert len(index.search(query, 5, ef=5, allow=keep.__contains__)) == min(5, len(live & keep))
    if hasattr(index, "_parent"):
        _check_tree(index, rows)


def _check_tree(index: HNSWIndex, rows: dict[int, np.ndarray]) -> None:
    """The invariants of the class docstring, from scratch."""
    layer, parent = index._links[0], index._parent
    assert set(parent) == set(layer) == set(index._levels)
    assert [p for p in parent.values() if p == -1] == [-1]
    for node, links in layer.items():
        kids = [n for n in links if parent[n] == node]
        assert len(kids) <= index.cfg.m and node not in links and len(set(links)) == len(links)
        assert len(links) <= index.cfg.m_max0 + len(kids) + 1
        up, steps = node, 0
        while parent[up] != -1:
            assert parent[up] in layer[up] and up in layer[parent[up]]
            up, steps = parent[up], steps + 1
            assert steps < len(layer), "a circle"
    carried: dict[bytes, set[int]] = {}
    for key, row in rows.items():
        carried.setdefault(row.tobytes(), set()).add(index.node_of(key))
    assert all(len(nodes) == 1 for nodes in carried.values()), "one node for equal rows"
    assert len(carried) == len(layer), "and another for others"
    held: dict[int, list[int]] = {}
    for key, shared in index._carrier.items():
        assert index._shared[shared.node] is shared
        held.setdefault(shared.node, []).append(key)
    assert {n: s.rows for n, s in index._shared.items()} == {
        n: sorted([n, *copies]) for n, copies in held.items()
    }
    # nothing derived from a row that has gone
    assert set(index._print) == set(layer)
    assert sorted(n for peers in index._by_print.values() for n in peers) == sorted(layer)


def _churn(index, kind: str, metric: Metric, seed: int, steps: int = 40, each=None) -> None:
    """Single and bulk inserts, overwrites, erasures, reinsertions and tombstones, then everything erased."""
    rng = np.random.default_rng(seed)
    pool = _pool(kind, metric, rng)
    rows: dict[int, np.ndarray] = {}
    deleted: set[int] = set()
    gone: list[np.ndarray] = []
    after = 0

    def check():
        if each is not None:
            each()
        else:
            _check(index, rows, deleted, pool[rng.integers(len(pool))], rng)

    for _ in range(steps):
        r, keys = rng.random(), sorted(rows)
        if r < 0.3 or not rows:
            n = int(rng.integers(2, 25))
            batch = pool[rng.integers(0, len(pool), n)]
            index.add_many(np.arange(after, after + n), batch, share=2, max_batch=8)
            rows.update(zip(range(after, after + n), batch, strict=True))
            after += n
        elif r < 0.45:
            back = gone.pop(int(rng.integers(len(gone)))) if gone and r < 0.4 else pool[after % 300]
            index.add(after, back)
            rows[after] = back
            after += 1
        elif r < 0.6:
            key = int(rng.choice(keys))
            rows[key] = pool[rng.integers(len(pool))]
            index.add(key, rows[key])
            deleted.discard(key)
        elif r < 0.7:
            key = int(rng.choice(keys))
            index.remove(key)
            deleted.add(key)
        else:
            entry = index.entry_point if r > 0.95 else None
            for key in {int(k) for k in rng.choice(keys, 4)} | ({entry} - {None}):
                index.purge(key)
                gone.append(rows.pop(key))
                deleted.discard(key)
        check()
    for key in rng.permutation(sorted(rows)).tolist():
        index.purge(key)
        del rows[key]
        deleted.discard(key)
    check()


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("backend", ["python", native])
def test_every_row_is_within_reach_after_every_write(backend, kind):
    for seed in range(24):
        metric = METRICS[seed % 3]
        _churn(_index(backend, metric, 2 + seed % 4, seed), kind, metric, seed)


class _Together:
    """The reference and two native graphs given the same calls; the native ones plan their batches on 1 and 6 threads."""

    def __init__(self, metric: Metric, m: int, seed: int) -> None:
        self.py = _index("python", metric, m, seed)
        self.nats = [_index("native", metric, m, seed) for _ in range(2)]

    @property
    def entry_point(self):
        return self.py.entry_point

    def __getattr__(self, name):
        def call(*args, **kw):
            for threads, nat in zip((1, 6), self.nats, strict=True):
                more = {"threads": threads} if name == "add_many" else {}
                getattr(nat, name)(*args, **kw, **more)
            return getattr(self.py, name)(*args, **kw)

        return call

    def check(self) -> None:
        py = self.py
        for nat in self.nats:
            assert nat.entry_point == py.entry_point and nat.size == py.size
            for key in [*py._levels, *py._carrier]:
                assert nat.node_of(key) == py.node_of(key)
                assert nat.parent_of(key) == py.parent_of(key)
                assert nat.levels_of(key) == py.levels_of(key)
                for lv in range(py.levels_of(key) + 1):
                    assert nat.neighbors(key, lv) == py.neighbors(key, lv)
            a, b = py.stats(), nat.stats()
            assert all(a[f] == b[f] for f in ("nodes", "copies", "distance_calls"))


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.skipif(not kernel.HAS_NATIVE_GRAPH, reason="no native graph")
def test_both_backends_keep_the_same_tree_and_the_same_copies(kind):
    for seed in range(8):
        metric = METRICS[seed % 3]
        both = _Together(metric, 2 + seed % 4, seed)
        _churn(both, kind, metric, seed, steps=25, each=both.check)


# ---- copies ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("bulk", [True, False])
@pytest.mark.parametrize("backend", ["python", native])
def test_a_clump_of_copies_does_not_hide_the_rows_beside_it(backend, bulk):
    """L44: 400 copies of one vector, and a view that cannot see them asks beside them."""
    rng = np.random.default_rng(3)
    dim = 8
    rows = rng.normal(size=(1000, dim)).astype(np.float32)
    rows[300:700] = rows[0]
    hidden = np.zeros(1000, bool)
    hidden[[0, *range(300, 700)]] = True
    index = _index(backend, Metric.L2, 8, 1, dim)
    if bulk:
        index.add_many(np.arange(1000), rows)
    else:
        for key, row in enumerate(rows):
            index.add(key, row)
    seen = np.flatnonzero(~hidden)
    hit = 0
    for _ in range(30):
        q = (rows[0] + 0.2 * rng.normal(size=dim)).astype(np.float32)
        found = [k for k, _ in index.search(q, 10, ef=64, allow=lambda k: not hidden[k])]
        assert len(found) == 10
        d = ((rows[seen] - q) ** 2).sum(1)
        hit += len(set(found) & set(seen[np.argsort(d)[:10]].tolist()))
    assert hit >= 0.95 * 300, hit
    # nor do they cost the other rows anything when they are visible
    own = sum(index.search(rows[k], 1, ef=64)[0][0] == k for k in seen.tolist())
    assert own == len(seen)


@pytest.mark.parametrize("backend", ["python", native])
def test_equal_rows_are_returned_in_key_order_each_one_checked_against_the_filter(backend):
    index = _index(backend, Metric.L2, 4, 1)
    a, b = np.ones(DIM, np.float32), np.full(DIM, 2, np.float32)
    for key, row in ((7, a), (3, b), (9, a), (1, a), (5, a), (4, b)):
        index.add(key, row)
    assert index.stats()["nodes"] == 2 and index.stats()["copies"] == 4 and index.size == 6
    assert index.search(a, 6) == [(1, 0.0), (5, 0.0), (7, 0.0), (9, 0.0), (3, 3.0), (4, 3.0)]
    assert index.search(a, 3) == [(1, 0.0), (5, 0.0), (7, 0.0)]
    index.remove(1)
    index.remove(7)  # the row whose key names the node: its copies are still there
    for mode in ("traverse", "acorn"):
        got = index.search(a, 3, allow=lambda k: k != 5, filter_mode=mode)
        assert got == [(9, 0.0), (3, 3.0), (4, 3.0)]
    with pytest.raises(Exception, match="new and distinct"):
        index.add_many([9, 20], np.stack([b, b]))  # a copy is in the graph like any other row


@pytest.mark.parametrize("backend", ["python", native])
def test_a_copy_takes_the_node_over_without_moving_a_link(backend):
    rng = np.random.default_rng(5)
    index = _index(backend, Metric.L2, 4, 1)
    rows = rng.normal(size=(60, DIM)).astype(np.float32)
    index.add_many(np.arange(60), rows)
    first = index.entry_point  # the hardest one to replace
    index.add(80, rows[first])
    index.add(70, rows[first])
    links = {k: index.neighbors(k, 0) for k in range(60)}
    calls = index.stats()["distance_calls"]

    index.purge(first)

    assert index.stats()["distance_calls"] == calls
    assert index.entry_point == index.node_of(70) == index.node_of(80) == 70
    links[70] = links.pop(first)
    for key, before in links.items():
        assert index.neighbors(key, 0) == [70 if n == first else n for n in before]
    assert _cut_off(index, [*links, 80]) == set()
    with pytest.raises(KeyError):
        index.node_of(first)
    assert [k for k, _ in index.search(rows[first], 2)] == [70, 80]
    # an overwrite moves a row between nodes, although its old bytes are gone from the store by then
    index.add(80, rows[0] if first != 0 else rows[1])
    assert index.node_of(80) == (0 if first != 0 else 1)
    index.add(70, rows[2] + 1)
    assert index.node_of(70) == 70 and index.stats()["copies"] == 1


def test_a_quantised_graph_shares_nodes_too_and_scores_every_row_itself():
    rng = np.random.default_rng(2)
    base = rng.normal(size=(60, 8)).astype(np.float32)
    rows = base[rng.integers(0, 60, 400)]
    for keep in (True, False):
        space = PQSpace(8, Metric.L2, PQConfig(subvectors=4, bits=4), keep_originals=keep)
        space.train(rows)
        index = HNSWIndex(space, HNSWConfig(m=4, ef_construction=16, seed=1))
        for key, row in enumerate(rows):
            index.add(key, row)
        assert len(index._levels) <= 60
        assert _cut_off(index, range(400)) == set()
        q = base[7]
        found = index.search(q, 12, ef=60)
        exact = space.exact_distances(q, np.arange(400))
        assert [d for _, d in found] == sorted(exact.tolist())[:12]
        assert all(d == exact[k] for k, d in found)


@pytest.mark.parametrize("flag", ["1", "0"])
def test_erasing_one_of_two_equal_documents_keeps_the_other_and_reopening_does_too(
    tmp_path, monkeypatch, flag
):
    monkeypatch.setenv("ANNEX_NATIVE_GRAPH", flag)
    rows = np.random.default_rng(1).normal(size=(40, DIM)).astype(np.float32)
    rows[20:30] = rows[4]
    with Database(tmp_path / "db") as db:
        c = db.create_collection("c", DIM, index="hnsw", metric="l2", hnsw=HNSWConfig(m=2))
        c.upsert_many({"id": f"d{i}", "vector": rows[i]} for i in range(40))
        c.erase("d4")
        c.erase("d25")
    with Database(tmp_path / "db") as db:
        c = db.open_collection("c")
        for _ in range(2):
            cov = graph_coverage(c)
            assert cov["ok"] and cov["rows"] == cov["in_graph"] == 38
            ids = {c._versions[k].doc_id for k, _ in c._index.search(rows[4], 40, ef=64)}
            assert ids == {f"d{i}" for i in range(40)} - {"d4", "d25"}
            c.rebuild_index()


def _scores(col, query) -> tuple[dict, dict]:
    """What the graph and the certified scan answer, asked for all 39 documents that are left."""
    col.planner.small_collection_threshold, col.planner.scan_speedup = 0, 1e-6  # use the graph
    found = (col.search(query, k=39, ef=100, certify=c) for c in (False, True))
    walked, certified = ({h.id: h.score for h in result.hits} for result in found)
    return walked, certified


def _on_disk(path, data: bytes) -> bool:
    files = (f for f in path.rglob("*") if f.is_file() and f.name != "annex.lock")
    return any(data in f.read_bytes() for f in files)


@pytest.mark.parametrize("backend", ["python", native])
def test_an_erasure_the_graph_fails_leaves_equal_documents_their_scores(
    tmp_path, monkeypatch, backend
):
    """The erased row can be the one a shared node is scored by: wiping it while the node stays would give every document
    with the same vector the score of a zero vector. The purge fails at its start, and in Python at every line in turn."""
    monkeypatch.setenv("ANNEX_NATIVE_GRAPH", "0" if backend == "python" else "1")
    rows = np.random.default_rng(1).normal(size=(40, DIM)).astype(np.float32)
    rows[20:] = rows[:20]
    at = 0
    while True:
        at += 1
        with Database(tmp_path / f"db{at}") as db:
            c = db.create_collection("c", DIM, index="hnsw", metric="l2", hnsw=HNSWConfig(m=4))
            c.upsert_many(
                {"id": f"d{i}", "vector": rows[i], "text": f"<text {i}>"} for i in range(40)
            )
            c.flush()
            assert _on_disk(tmp_path / f"db{at}", b"<text 3>")
            if backend == "python":
                if not _stopped(lambda c=c: c.erase("d3"), at):
                    break
            else:
                real = c._index._graph
                c._index._graph = _NoPurge(real)
                with pytest.raises(MemoryError):  # no receipt
                    c.erase("d3")
                c._index._graph = real
            assert c.get("d3") is None
            assert not _on_disk(tmp_path / f"db{at}", b"<text 3>")
            assert _on_disk(tmp_path / f"db{at}", b"<text 23>")
            walked, certified = _scores(c, rows[3])
            assert set(certified) == {f"d{i}" for i in range(40)} - {"d3"}
            assert walked == certified, at
            with pytest.raises(CorruptionError, match="reopen"):
                c.upsert("new", rows[0])
            with pytest.raises(CorruptionError, match="reopen"):
                repair_graph(c)
        if at == 1:
            with Database(tmp_path / "db1") as db:
                c = db.open_collection("c")
                assert graph_coverage(c)["ok"] and _scores(c, rows[3]) == (certified, certified)
                c.upsert("new", rows[0])
        if backend != "python":
            return
    assert at > 20


class _NoPurge:
    """A native graph that has no memory for a purge."""

    def __init__(self, real) -> None:
        self._real = real

    def __getattr__(self, name):
        return getattr(self._real, name)

    def purge(self, *args):
        raise MemoryError("no memory for the purge")


def test_a_write_the_graph_fails_is_repaired_by_a_reopen(tmp_path, monkeypatch):
    """The collection refuses writes, and ``repair_graph`` is one; the reopen builds a whole graph without the write."""
    db, c, rows = _collection(tmp_path, monkeypatch)

    def boom(*args):
        raise MemoryError("no memory for the insert")

    with monkeypatch.context() as m:
        m.setattr(HNSWIndex, "_room", boom)
        with pytest.raises(MemoryError):
            c.upsert("new", rows[0] + 1)
    with pytest.raises(CorruptionError, match="reopen"):
        repair_graph(c)
    db.close()
    with Database(tmp_path / "db") as db:
        c = db.open_collection("c")
        assert c.get("new") is None
        assert graph_coverage(c)["ok"] and graph_coverage(c)["rows"] == 120


# ---- a write that did not finish -----------------------------------------------------------------------------------


def _collection(tmp_path, monkeypatch):
    monkeypatch.setenv("ANNEX_NATIVE_GRAPH", "0")
    rng = np.random.default_rng(6)
    rows = rng.normal(size=(120, DIM)).astype(np.float32)
    rows[100:] = rows[:20]
    db = Database(tmp_path / "db")
    c = db.create_collection(
        "c", DIM, index="hnsw", metric="l2", hnsw=HNSWConfig(m=2, ef_construction=12, seed=3)
    )
    c.upsert_many({"id": f"d{i}", "vector": rows[i]} for i in range(120))
    return db, c, rows


class _Stop(Exception):
    pass


def _stopped(write, at: int) -> bool:
    """Run ``write``, raising at the ``at``-th line of the graph's own code; whether it got that far."""
    left = at
    writes = {
        getattr(HNSWIndex, name).__code__
        for name in ("_detach", "_uproot", "_hand_over", "_join", "_insert", "_commit_batch")
        + ("_share", "_claim", "_unclaim", "_place")
    }

    def trace(frame, event, arg):
        nonlocal left
        if frame.f_code not in writes:
            return None
        if event == "line":
            left -= 1
            if left == 0:
                raise _Stop
        return trace

    sys.settrace(trace)
    try:
        write()
    except _Stop:
        return True
    finally:
        sys.settrace(None)
    return False


@pytest.mark.parametrize("key", [0, 2, 12, 15])
def test_a_write_stopped_at_any_line_is_mended(key):
    """Every line in turn, for the first row, for a row that names a node with copies, and for two of its copies."""
    rows = np.random.default_rng(6).normal(size=(16, DIM)).astype(np.float32)
    rows[10:] = rows[2]
    at = 0
    while True:
        at += 1
        index = _index("python", Metric.L2, 2, 3)
        index.add_many(range(16), rows)
        if not _stopped(lambda index=index: index.relink(key), at):
            break
        index.mend()
        for k in range(
            16
        ):  # what repair_graph does next: put back the rows that are not in the graph
            try:
                index.node_of(k)
            except KeyError:
                index.relink(k)
        _check_tree(index, dict(enumerate(rows)))
        assert sorted(k for k, _ in index.search(rows[2], 32, ef=64)) == list(range(16)), at
    assert at > 20  # (3.10 and 3.11 report fewer line events than later interpreters)


def test_repair_joins_the_parts_an_unfinished_write_left(tmp_path, monkeypatch):
    """Whatever line of a reinsertion an exception comes from (an interrupted repair), the next repair makes the graph whole
    again."""
    db, c, rows = _collection(tmp_path, monkeypatch)
    index, broken = c._index, 0
    for step in range(260):
        keys = sorted(c._versions)
        key = keys[step * 7 % len(keys)]
        # rows are never lost here: whatever is taken out or put in half-way is a row the collection still shows
        broken += _stopped(lambda key=key: index.relink(key), 1 + step * 13 % 400)
        report = repair_graph(c)
        assert report["remaining"] == [], step
        assert graph_coverage(c)["ok"], step
        _check_tree(index, {k: np.array(index.space.get(k)) for k in keys})
        found = sorted(k for k, _ in index.search(rows[step % 120], 200, ef=200))
        assert found == keys, step
    assert broken > 100
    db.close()


def test_repair_leaves_a_whole_graph_as_it_is(tmp_path, monkeypatch):
    db, c, _ = _collection(tmp_path, monkeypatch)
    index = c._index

    def state():
        return (
            [{k: list(v) for k, v in layer.items()} for layer in index._links],
            dict(index._parent),
            {k: s.node for k, s in index._carrier.items()},
            index._entry,
            dict(index._print),
        )

    before = state()
    assert index.mend() is False
    assert repair_graph(c)["rounds"] == 0
    assert state() == before
    db.close()
