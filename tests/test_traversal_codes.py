"""S5 wired into the engine (L43, L47): with the 8-bit codes on, every answer is bit for bit what it is with them off.

Needs a kernel built with the ``s5`` feature; skipped otherwise. A stale code would drop a true neighbour without any
error, so the comparison runs after every kind of write.
"""

from __future__ import annotations

import numpy as np
import pytest

from annex import Database

kernel = pytest.importorskip("annex_kernel")

DIM, N = 48, 1500


def _has_codes() -> bool:
    graph = getattr(kernel, "HnswGraph", None)
    if graph is None or not hasattr(graph, "enable_codes"):
        return False
    return bool(graph(4, 0, 4, 8, 16).enable_codes(np.zeros((0, 4), dtype=np.float32)))


pytestmark = pytest.mark.skipif(not _has_codes(), reason="kernel built without the s5 feature")


def _rows(n, seed):
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(12, DIM))
    return (centres[rng.integers(0, 12, n)] + 0.3 * rng.normal(size=(n, DIM))).astype(np.float32)


def _build(path, monkeypatch, on, metric):
    monkeypatch.setenv("ANNEX_S5", "1" if on else "0")
    db = Database(path)
    col = db.create_collection("c", DIM, index="hnsw", metric=metric)
    assert col._index.stats()["traversal_codes"] is on
    return db, col


def _answers(col, queries, **kw):
    return [[(h.id, h.score) for h in col.search(q, k=10, **kw)] for q in queries]


@pytest.mark.parametrize("metric", ["l2", "cosine", "dot"])
def test_answers_are_identical_after_every_kind_of_write(tmp_path, monkeypatch, metric):
    rows, queries = _rows(N, 1), _rows(40, 2)
    plain_db, plain = _build(tmp_path / "plain", monkeypatch, False, metric)
    coded_db, coded = _build(tmp_path / "coded", monkeypatch, True, metric)

    def both(write):
        write(plain)
        write(coded)
        assert _answers(coded, queries) == _answers(plain, queries)
        keep = {"g": {"$lt": 6}}
        assert _answers(coded, queries, filter=keep) == _answers(plain, queries, filter=keep)

    both(
        lambda c: c.upsert_many(
            {"id": f"d{i}", "vector": rows[i], "metadata": {"g": i % 7}} for i in range(1000)
        )
    )
    both(lambda c: [c.upsert(f"d{i}", rows[i], metadata={"g": i % 7}) for i in range(1000, N)])
    both(
        lambda c: [
            c.upsert(f"d{i}", rows[(i * 7) % N], metadata={"g": 1}) for i in range(0, 200, 3)
        ]
    )
    both(lambda c: [c.delete(f"d{i}") for i in range(200, 300)])
    both(lambda c: c.erase_many([f"d{i}" for i in range(300, 380)]))
    both(lambda c: c.rebuild_index())
    both(lambda c: c.upsert_many({"id": f"n{i}", "vector": rows[i] * 1.5} for i in range(200)))

    assert coded._index.stats()["codes_skipped"] > 0, "the codes were never used"
    plain_db.close()
    coded_db.close()


def test_codes_are_off_unless_asked_for(tmp_path, monkeypatch):
    monkeypatch.delenv("ANNEX_S5", raising=False)
    with Database(tmp_path / "db") as db:
        col = db.create_collection("c", DIM, index="hnsw", metric="l2")
        col.upsert_many({"id": f"d{i}", "vector": v} for i, v in enumerate(_rows(600, 1)))
        col.search(_rows(1, 2)[0], k=5)
        assert col._index.stats()["traversal_codes"] is False
        assert col._index.stats()["codes_skipped"] == 0


def test_a_write_that_fails_switches_the_codes_off(tmp_path, monkeypatch):
    db, col = _build(tmp_path / "db", monkeypatch, True, "l2")
    index = col._index
    index.add(0, _rows(1, 1)[0])

    def boom(*args):
        raise MemoryError("add failed")

    real = index._graph

    class Failing:
        def __getattr__(self, name):
            return boom if name == "add" else getattr(real, name)

    monkeypatch.setattr(index, "_graph", Failing())
    with pytest.raises(MemoryError):
        index.add(0, _rows(1, 3)[0])
    assert index.stats()["traversal_codes"] is False
    db.close()


@pytest.mark.parametrize("on", [True, False])
def test_a_broken_graph_reports_the_original_panic_and_keeps_no_codes(tmp_path, monkeypatch, on):
    """The codes are copies of the vectors: a graph that can no longer be written must still give them up, or an
    erasure would leave the erased vector's code in memory while reporting success (review of T123).

    A panicking write leaves the kernel refusing every other write but ``disable_codes`` (``gate.rs``). The stand-in
    does the same: the guard must ask for nothing more, or its own failure would hide the panic.
    """
    db, col = _build(tmp_path / "db", monkeypatch, on, "l2")
    col.upsert_many({"id": f"d{i}", "vector": v} for i, v in enumerate(_rows(1100, 1)))
    real = col._index._graph

    class Panic(BaseException):
        pass

    class Panicking:
        broken = False

        def __getattr__(self, name):
            def add(*args):
                Panicking.broken = True
                raise Panic

            def refused(*args):
                raise RuntimeError("the graph is broken")

            if name == "add":
                return add
            return getattr(real, name) if name == "disable_codes" or not self.broken else refused

    monkeypatch.setattr(col._index, "_graph", Panicking())
    with pytest.raises(Panic):
        col._index.add(3000, _rows(1, 9)[0])

    assert real.has_codes is False
    with pytest.raises(RuntimeError, match="the graph is broken"):
        col.erase("d5")
    # the erasure is done all the same; only the graph is left to rebuild
    assert col.get("d5") is None


def test_a_purge_that_fails_drops_the_codes(tmp_path, monkeypatch):
    db, col = _build(tmp_path / "db", monkeypatch, True, "l2")
    col.upsert_many({"id": f"d{i}", "vector": v} for i, v in enumerate(_rows(600, 1)))
    index, real = col._index, col._index._graph

    class Failing:
        def __getattr__(self, name):
            def boom(*args):
                raise RuntimeError("purge failed")

            return boom if name == "purge" else getattr(real, name)

    monkeypatch.setattr(index, "_graph", Failing())
    with pytest.raises(RuntimeError, match="purge failed"):
        col.erase("d5")

    assert real.has_codes is False and index.stats()["traversal_codes"] is False
    db.close()


def _direct_index(monkeypatch):
    from annex.index.hnsw_native import NativeHNSWIndex
    from annex.index.space import ExactSpace
    from annex.types import Metric

    monkeypatch.setenv("ANNEX_S5", "1")
    rows = _rows(600, 3)
    index = NativeHNSWIndex(ExactSpace(DIM, Metric("l2")))
    for key, row in enumerate(rows):
        index.add(key, row)
    assert index.stats()["traversal_codes"]
    return index, rows


def test_an_overwrite_never_shows_a_search_the_old_code(monkeypatch):
    """Between the new row being written and the graph relinking it, the old code must be gone: it describes a vector
    that is no longer there, and the walk would drop the row on its say-so."""
    index, rows = _direct_index(monkeypatch)
    real = index._graph
    rng = np.random.default_rng(5)
    moves = []
    for key in range(
        0, 600, 20
    ):  # a new place a little way off: the walk still meets the node, its old code says far
        ranked = np.argsort(((rows - rows[key]) ** 2).sum(axis=1))
        moves.append((key, (rows[ranked[25]] + 0.01 * rng.normal(size=DIM)).astype(np.float32)))
    same = []

    class InTheWindow:
        def __init__(self, query):
            self.query = query

        def __getattr__(self, name):
            return getattr(real, name)

        def add(self, data, key, level):  # the row is written, the graph not yet told
            index._graph = real
            with_codes = index.search(self.query, 10, ef=10)
            real.disable_codes()
            same.append(with_codes == index.search(self.query, 10, ef=10))
            real.enable_codes(data)
            return real.add(data, key, level)

    for key, new in moves:
        index._graph = InTheWindow(new)
        index.add(key, new)
    assert len(same) == len(moves)
    assert all(same), f"{same.count(False)} of {len(same)} overwrites were visible wrongly"


def test_a_refused_add_leaves_the_codes_on(monkeypatch):
    index, _ = _direct_index(monkeypatch)
    with pytest.raises(ValueError):
        index.add(5, [1.0, 2.0])
    assert index.stats()["traversal_codes"]
