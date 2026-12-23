"""``Collection.search_many``: row ``i`` is exactly ``search(vectors[i])`` (S2 of docs/SPEED.md, L41)."""

from __future__ import annotations

import threading

import numpy as np
import pytest

from annex import BatchResult, Database
from annex.errors import QueryError

DIM = 16


def build(tmp_path, n=3000, metric="cosine", index="hnsw"):
    rng = np.random.default_rng(3)
    data = rng.normal(size=(n, DIM)).astype(np.float32)
    db = Database(tmp_path / "db")
    c = db.create_collection("c", dim=DIM, metric=metric, index=index)
    c.upsert_many(
        {"id": f"d{i}", "vector": data[i], "metadata": {"g": i % 5, "year": 2000 + i % 20}}
        for i in range(n)
    )
    return db, c, rng.normal(size=(40, DIM)).astype(np.float32)


def single(c, queries, **kw):
    return [c.search(q, explain=False, **kw) for q in queries]


def assert_same(batch: BatchResult, singles, k=None):
    assert len(batch) == len(singles)
    for i, res in enumerate(singles):
        assert batch.ids[i] == [h.id for h in res.hits]
        assert batch.scores[i] == [
            h.score for h in res.hits
        ]  # exact float equality, not approximately
        assert batch.versions[i] == [h.version for h in res.hits]


@pytest.mark.parametrize("metric", ["cosine", "l2", "dot"])
def test_a_batch_equals_the_single_searches_on_the_graph_path(tmp_path, metric):
    db, c, qs = build(tmp_path, metric=metric)
    batch = c.search_many(qs, k=7)
    assert batch.plan["strategy"] == "ann_graph"
    assert_same(batch, single(c, qs, k=7))
    db.close()


def test_a_batch_equals_the_single_searches_with_a_filter_and_on_a_small_collection(tmp_path):
    db, c, qs = build(tmp_path)
    flt = {"g": 2}
    batch = c.search_many(qs, k=5, filter=flt)
    assert batch.plan["strategy"] == "per_query"
    assert_same(batch, single(c, qs, k=5, filter=flt))
    db.close()
    db2, small, qs2 = build(tmp_path / "small", n=60)  # under the exact-scan threshold
    assert_same(small.search_many(qs2, k=5), single(small, qs2, k=5))
    db2.close()


def test_the_batch_reads_one_snapshot_even_while_the_data_changes(tmp_path):
    db, c, qs = build(tmp_path)
    snap = c.snapshot()
    expected = single(c, qs, k=5, snapshot=snap)
    for i in range(50):
        c.upsert(f"new{i}", qs[i % len(qs)], {"g": 1})  # each new row is an exact hit for a query
    c.delete("d0")
    assert_same(c.search_many(qs, k=5, snapshot=snap), expected)
    now = c.search_many(qs, k=5)
    assert any(
        i.startswith("new") for row in now.ids for i in row
    )  # and the live view does see them
    snap.close()
    db.close()


def test_k_larger_than_the_collection_and_an_empty_batch(tmp_path):
    db, c, qs = build(tmp_path, n=30)
    assert_same(c.search_many(qs[:3], k=100), single(c, qs[:3], k=100))
    empty = c.search_many(np.zeros((0, DIM), dtype=np.float32), k=5)
    assert len(empty) == 0 and empty.ids == []
    db.close()


@pytest.mark.parametrize(
    "bad", [np.zeros(DIM), np.zeros((2, DIM + 1)), np.zeros((2, 2, DIM)), [[1, 2], [3]], "text"]
)
def test_malformed_batches_are_query_errors(tmp_path, bad):
    db, c, _ = build(tmp_path, n=30)
    with pytest.raises(QueryError):
        c.search_many(bad, k=3)
    db.close()


@pytest.mark.parametrize("k", [0, -1, True, 2.5, "3"])
def test_a_bad_k_is_a_query_error(tmp_path, k):
    db, c, qs = build(tmp_path, n=30)
    with pytest.raises(QueryError):
        c.search_many(qs[:2], k=k)
    db.close()


def test_batches_beside_a_writer_never_fail_and_always_match_their_own_snapshot(tmp_path):
    db, c, qs = build(tmp_path, n=2000)
    stop = threading.Event()
    errors: list[BaseException] = []

    def writer():
        i = 0
        try:
            while not stop.is_set():
                c.upsert(f"w{i % 300}", qs[i % len(qs)], {"g": 1})
                i += 1
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    t = threading.Thread(target=writer)
    t.start()
    try:
        for _ in range(15):
            snap = c.snapshot()
            batch = c.search_many(qs[:10], k=5, snapshot=snap)
            assert_same(batch, single(c, qs[:10], k=5, snapshot=snap))
            snap.close()
    finally:
        stop.set()
        t.join()
    assert not errors
    db.close()
