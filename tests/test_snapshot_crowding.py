"""A snapshot search is not emptied by newer rows crowding the query's neighbourhood (T101, R59).

Before: newer versions that a snapshot cannot see stay in the graph; many copies of one vector link only to each other,
so a walk that enters that clump cannot leave it, finds nothing visible and the search returned no hits at all (50 newer
copies were enough).  Now a short answer is not trusted: the engine scans the visible rows exactly, as it already did
for a filtered walk (ACORN).
"""

from __future__ import annotations

import numpy as np
import pytest

from annex import Database

DIM = 16


@pytest.fixture
def world(tmp_path):
    rng = np.random.default_rng(3)
    data = rng.normal(size=(1500, DIM)).astype(np.float32)
    query = rng.normal(size=DIM).astype(np.float32)
    db = Database(tmp_path / "db")
    c = db.create_collection("c", dim=DIM, metric="cosine", index="hnsw")
    c.upsert_many({"id": f"d{i}", "vector": data[i]} for i in range(len(data)))
    yield db, c, query
    db.close()


def crowd(c, query, n=300):
    c.upsert_many({"id": f"new{i}", "vector": query} for i in range(n))


def test_a_snapshot_search_still_finds_what_the_snapshot_holds(world):
    db, c, query = world
    snap = c.snapshot()
    before = c.search(query, k=5, snapshot=snap)
    assert len(before.hits) == 5
    crowd(c, query)
    after = c.search(query, k=5, snapshot=snap)
    assert [h.id for h in after.hits] == [h.id for h in before.hits]
    assert [h.score for h in after.hits] == [h.score for h in before.hits]
    live = c.search(query, k=3)
    assert all(h.id.startswith("new") for h in live.hits)  # the live view does see the copies
    snap.close()


def test_search_many_on_a_snapshot_agrees_with_the_single_search(world):
    db, c, query = world
    snap = c.snapshot()
    expected = [h.id for h in c.search(query, k=5, snapshot=snap).hits]
    crowd(c, query)
    batch = c.search_many(np.stack([query, query * 2]), k=5, snapshot=snap)
    assert batch.ids[0] == expected and batch.ids[1] == expected
    snap.close()
