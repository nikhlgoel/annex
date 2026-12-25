"""A row that is not in the graph, or that no walk can reach, is put back on request (R67, L53).

The engine no longer makes such a row by itself (``tests/test_graph_reachable.py``): the two cases in which it did are
kept here as cases that must stay covered, and the damage the repair is tested on is done behind the engine's back.
"""

from __future__ import annotations

import numpy as np
import pytest

from annex import Database
from annex.config import HNSWConfig, PQConfig
from annex.coverage import _reinsert, graph_coverage, repair_graph

N, DIM, SEED = 12, 2, 95


def _rows() -> np.ndarray:
    return np.random.default_rng(SEED).normal(size=(N, DIM)).astype(np.float32)


@pytest.fixture(params=["native", "python"])
def col(request, tmp_path, monkeypatch):
    if request.param == "python":
        monkeypatch.setenv("ANNEX_NATIVE_GRAPH", "0")
    rows = _rows()
    db = Database(tmp_path / "db")
    c = db.create_collection(
        "c", DIM, index="hnsw", metric="l2", hnsw=HNSWConfig(m=2, ef_construction=16, seed=2)
    )
    c.upsert_many({"id": f"d{i}", "vector": rows[i]} for i in range(N))
    yield c
    db.close()


def _walk(col, query):
    """Ids the graph itself returns, asked for every row: below the planner's threshold ``col.search`` scans instead."""
    return [col._versions[k].doc_id for k, _ in col._index.search(query, N, ef=64)]


def _key(col, doc):
    return next(k for k, v in col._versions.items() if v.doc_id == doc)


def _lose(col, doc):
    """Take a row's node out of the graph and leave its vector: an insert that was lost."""
    index, key = col._index, _key(col, doc)
    if hasattr(index, "_graph"):
        index._graph.purge(index.space.data, key)
    else:
        index._detach(key)


def _links(col):
    return {k: list(col._index.neighbors(k, 0)) for k in col._versions}


def test_erasing_a_neighbour_orphans_no_row(col):
    """12 rows, ``m=2``, seed 95: erasing ``d0`` re-selects its neighbours' links, and no link into ``d1`` was chosen."""
    assert graph_coverage(col)["ok"]
    col.erase("d0")
    assert graph_coverage(col)["unreachable"] == []
    assert _walk(col, _rows()[1])[0] == "d1"
    assert sorted(_walk(col, _rows()[1])) == sorted(f"d{i}" for i in range(1, N))
    assert repair_graph(col)["unreachable_before"] == []


def test_a_lost_row_is_brought_back(col):
    col.erase("d0")
    _lose(col, "d1")
    assert graph_coverage(col)["missing"] == ["d1"]
    certified = col.search(_rows()[1], k=1, certify=True)
    assert certified.ids() == ["d1"]  # the exact scan still sees it
    assert "d1" not in _walk(col, _rows()[1])  # the graph walk cannot, even asked for every row

    report = repair_graph(col)

    assert report["unreachable_before"] == ["d1"] and report["remaining"] == []
    assert report["rounds"] == 1 and report["reinserted"] == 1
    assert graph_coverage(col)["ok"]
    assert _walk(col, _rows()[1])[0] == "d1"
    after = col.search(_rows()[1], k=1, certify=True)
    assert after.certificate["scope"] == certified.certificate["scope"]  # rows untouched
    assert "d0" not in _walk(col, _rows()[0])  # erased stays erased


@pytest.mark.parametrize("col", ["python"], indirect=True)
def test_a_row_whose_links_were_cut_is_joined_again(col):
    """Damage only the Python graph can have: every list has lost its link to a row that is still a node."""
    key, layer = _key(col, "d5"), col._index._links[0]
    for node, links in list(layer.items()):
        layer[node] = [n for n in links if n != key]
    assert "d5" in graph_coverage(col)["unreachable"]

    report = repair_graph(col)

    assert "d5" in report["unreachable_before"] and report["remaining"] == []
    assert graph_coverage(col)["ok"]
    assert len(_walk(col, _rows()[5])) == N


def test_a_covered_graph_is_left_exactly_as_it_was(col):
    before = _links(col)
    report = repair_graph(col)
    assert report == {"unreachable_before": [], "remaining": [], "rounds": 0, "reinserted": 0}
    assert _links(col) == before


def test_a_flat_index_has_nothing_to_repair(tmp_path):
    with Database(tmp_path / "db") as db:
        c = db.create_collection("c", DIM, index="flat", metric="l2")
        c.upsert_many({"id": f"d{i}", "vector": v} for i, v in enumerate(_rows()))
        assert repair_graph(c)["rounds"] == 0


def _stored(col):
    return {k: np.array(col._index.space.get(k)).tobytes() for k in col._versions}


def test_the_stored_vectors_are_bit_identical_afterwards(col):
    _lose(col, "d1")
    before = _stored(col)
    assert repair_graph(col)["reinserted"] >= 1
    assert _stored(col) == before


def test_repair_never_writes_the_vector_store(col, monkeypatch):
    _lose(col, "d1")

    def written(*args):
        raise AssertionError("repair wrote to the vector store")

    for name in ("set", "set_many", "wipe"):
        monkeypatch.setattr(col._index.space, name, written)
    assert repair_graph(col)["remaining"] == []


def test_no_rounds_means_no_change(col):
    _lose(col, "d1")
    before = _links(col)
    report = repair_graph(col, max_rounds=0)
    assert report["remaining"] == ["d1"] and report["rounds"] == 0 == report["reinserted"]
    assert _links(col) == before


def test_a_collection_that_refuses_writes_is_not_repaired(col, monkeypatch):
    _lose(col, "d1")

    def refuse():
        raise PermissionError("read only")

    monkeypatch.setattr(col, "_check_writable", refuse)
    with pytest.raises(PermissionError):
        repair_graph(col)


def test_reinserting_in_a_quantised_graph_changes_no_stored_vector(tmp_path, monkeypatch):
    monkeypatch.setenv("ANNEX_NATIVE_GRAPH", "0")
    rows = np.random.default_rng(3).normal(size=(1200, 8)).astype(np.float32)
    with Database(tmp_path / "db") as db:
        c = db.create_collection(
            "c", 8, index="hnsw_pq", metric="l2", pq=PQConfig(subvectors=4, train_sample=1024)
        )
        c.upsert_many({"id": f"d{i}", "vector": rows[i]} for i in range(len(rows)))
        assert c._index.space.is_trained
        before = _stored(c)
        with c._lock:
            for key in list(c._versions)[:50]:
                _reinsert(c, key)
        assert _stored(c) == before


@pytest.mark.parametrize("backend", ["1", "0"])
def test_a_row_every_neighbour_prunes_is_within_reach(tmp_path, monkeypatch, backend):
    """RESULTS R68: 40 rows, ``m=2``, seed 80. Every neighbour's pruning rejects the back-link to ``d38``, so inserting it
    again never helped."""
    monkeypatch.setenv("ANNEX_NATIVE_GRAPH", backend)
    rows = np.random.default_rng(80).normal(size=(40, 3)).astype(np.float32)
    with Database(tmp_path / "db") as db:
        c = db.create_collection(
            "c", 3, index="hnsw", metric="l2", hnsw=HNSWConfig(m=2, ef_construction=16, seed=2)
        )
        c.upsert_many({"id": f"d{i}", "vector": rows[i]} for i in range(40))
        assert graph_coverage(c)["ok"]
        assert repair_graph(c) == {
            "unreachable_before": [],
            "remaining": [],
            "rounds": 0,
            "reinserted": 0,
        }


def test_a_codes_only_pq_collection_keeps_its_codes(tmp_path):
    """Decoding a code and encoding it again need not give the same code (review of T120), so repair must not."""
    rows = (30.0 + 0.01 * np.random.default_rng(3).normal(size=(150, 8))).astype(np.float32)
    with Database(tmp_path / "db") as db:
        c = db.create_collection(
            "c", 8, index="hnsw_pq", metric="l2", pq=PQConfig(subvectors=4, keep_originals=False)
        )
        c._index.space.train(rows)
        c.upsert_many({"id": f"d{i}", "vector": rows[i]} for i in range(len(rows)))
        before = c._index.space._codes.copy()
        with c._lock:
            for key in list(c._versions):
                _reinsert(c, key)
        assert np.array_equal(c._index.space._codes, before)


def test_a_row_lost_by_a_failed_reinsertion_is_recovered_by_the_next_repair(tmp_path, monkeypatch):
    """The Python graph detaches before it inserts, so a failure between them leaves the row out of the graph."""
    monkeypatch.setenv("ANNEX_NATIVE_GRAPH", "0")
    rows = _rows()
    with Database(tmp_path / "db") as db:
        c = db.create_collection(
            "c", DIM, index="hnsw", metric="l2", hnsw=HNSWConfig(m=2, ef_construction=16, seed=2)
        )
        c.upsert_many({"id": f"d{i}", "vector": rows[i]} for i in range(N))
        _lose(c, "d1")

        def boom(*args):
            raise MemoryError("insert failed")

        with monkeypatch.context() as m:
            m.setattr(c._index, "_insert", boom)
            with pytest.raises(MemoryError):
                repair_graph(c)
        assert graph_coverage(c)["missing"] == ["d1"]

        report = repair_graph(c)

        assert report["unreachable_before"] == ["d1"] and report["remaining"] == []
        assert graph_coverage(c)["ok"]
