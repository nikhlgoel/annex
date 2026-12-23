"""The graph must reach every row a certificate would cover; this check says so, and says which rows it cannot reach.

The healthy case is compared with the certificate's own scope digest (a number computed by a different code path, from
the same rows). The two ways a row can be invisible to the walk, absent from the graph and unreachable in it, are made
on purpose by damaging the graph behind the engine's back, which is what a lost insert or a bad repair would do.
"""

from __future__ import annotations

import numpy as np
import pytest

from annex import Database
from annex.config import HNSWConfig
from annex.coverage import FORMAT, graph_coverage

DIM = 8
N = 200


@pytest.fixture(params=["native", "python"])
def col(request, tmp_path, monkeypatch):
    if request.param == "python":
        monkeypatch.setenv("ANNEX_NATIVE_GRAPH", "0")
    rng = np.random.default_rng(4)
    rows = rng.normal(size=(N, DIM)).astype(np.float32)
    db = Database(tmp_path / "db")
    c = db.create_collection(
        "c", DIM, index="hnsw", metric="l2", hnsw=HNSWConfig(m=4, ef_construction=16, seed=2)
    )
    c.upsert_many({"id": f"d{i}", "vector": rows[i], "text": f"t{i}"} for i in range(N))
    yield c
    db.close()


def test_a_healthy_graph_covers_the_certificates_scope(col):
    cov = graph_coverage(col)
    assert cov["format"] == FORMAT and cov["ok"] and cov["rows"] == N
    assert (
        cov["in_graph"] == cov["reachable"] == N and not cov["missing"] and not cov["unreachable"]
    )
    cert = col.search(np.zeros(DIM, np.float32), k=3, certify=True).certificate
    assert cov["digest"] == cov["scope_digest"] == cert["scope"]["digest"]
    assert cov["snapshot"] == cert["snapshot"]


def test_deleted_rows_and_old_versions_are_not_counted_and_do_not_break_coverage(col):
    col.delete("d3")
    col.upsert("d4", np.ones(DIM, np.float32), None, "again")  # a new version of d4
    cov = graph_coverage(col)
    assert cov["ok"] and cov["rows"] == N - 1
    cert = col.search(np.zeros(DIM, np.float32), k=3, certify=True).certificate
    assert cov["digest"] == cert["scope"]["digest"]


def test_a_row_dropped_from_the_graph_is_named(col):
    key = next(k for k, v in col._versions.items() if v.doc_id == "d17")
    col._index.purge(key)  # what a lost insert or a bad repair looks like from outside
    cov = graph_coverage(col)
    assert not cov["ok"] and cov["missing"] == ["d17"]
    assert cov["in_graph"] == N - 1 and cov["digest"] != cov["scope_digest"]


def test_a_row_nothing_links_to_is_named_unreachable(col):
    idx = col._index
    if not hasattr(idx, "_links"):
        pytest.skip("the native graph has no write access from Python")
    key = next(k for k, v in col._versions.items() if v.doc_id == "d9")
    for node, links in list(idx._links[0].items()):
        if key in links:
            idx._links[0][node] = type(links)(x for x in links if x != key)
    cov = graph_coverage(col)
    assert not cov["ok"] and cov["unreachable"] == ["d9"] and not cov["missing"]
    assert cov["in_graph"] == N and cov["reachable"] == N - 1


def test_the_digest_follows_the_data(col):
    before = graph_coverage(col)
    col.upsert("extra", np.ones(DIM, np.float32), None, "x")
    after = graph_coverage(col)
    assert after["ok"] and after["rows"] == N + 1 and after["digest"] != before["digest"]
    assert after["snapshot"] > before["snapshot"]


def test_erasure_leaves_coverage_whole(col):
    col.erase_many(["d5", "d6"])
    cov = graph_coverage(col)
    assert cov["ok"] and cov["in_graph"] == cov["rows"] == N - 2


def test_a_flat_collection_is_covered_by_construction(tmp_path):
    with Database(tmp_path / "db") as db:
        c = db.create_collection("f", DIM, index="flat", metric="l2")
        c.upsert_many({"id": f"d{i}", "vector": np.full(DIM, i, np.float32)} for i in range(10))
        cov = graph_coverage(c)
        assert cov["ok"] and cov["rows"] == cov["reachable"] == 10 and cov["entry_point"] is None


def test_an_empty_collection_is_covered(tmp_path):
    with Database(tmp_path / "db") as db:
        c = db.create_collection("e", DIM, index="hnsw", metric="l2")
        cov = graph_coverage(c)
        assert cov["ok"] and cov["rows"] == 0


def test_a_healthy_check_does_not_hold_the_lock_for_the_walk(col, monkeypatch):
    """The walk of a healthy graph runs without the collection lock."""
    import threading

    held = []
    real = type(col._index).neighbors

    def spy(self, key, level=0):
        held.append(col._lock._is_owned())  # an RLock: owned by the walking thread or not
        return real(self, key, level)

    monkeypatch.setattr(type(col._index), "neighbors", spy)
    done = threading.Event()
    threading.Thread(target=lambda: (graph_coverage(col), done.set())).start()
    assert done.wait(30)
    assert held and not any(held), "the collection lock was held during the walk of a healthy graph"
