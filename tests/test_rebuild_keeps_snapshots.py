"""An index rebuild keeps every version an open snapshot can still see (review of 5fe2fbb).

Found by a model-based run of one writer and four readers at a 10 microsecond switch interval:
``rebuild_index`` kept only the current versions, so a reader pinned before it (an explicit
snapshot, a transaction, or a search that the rebuild sent round again under the lock) lost the
old version of every document written since its snapshot and scored text with the new state's
statistics. Vacuum keeps those versions; a rebuild must too.
"""

from __future__ import annotations

import numpy as np
import pytest

from annex import Database
from annex.text import BM25Index, Tokenizer

DIM = 4


def _vec(x: float) -> np.ndarray:
    return np.array([x, 0, 0, 0], dtype=np.float32)


@pytest.mark.parametrize("index", ["flat", "hnsw"])
def test_a_snapshot_reads_the_same_before_and_after_a_rebuild(tmp_path, index):
    db = Database(tmp_path / "db")
    c = db.create_collection("c", DIM, metric="l2", index=index)
    c.upsert("a", _vec(1), {"v": 1}, text="alpha beta")
    c.upsert("b", _vec(2), {"v": 1}, text="alpha gamma")
    c.upsert("c", _vec(3), {"v": 1}, text="delta")
    snap = c.snapshot()
    before = c.search(_vec(0), k=10, snapshot=snap)
    before_text = c.search(text="alpha", k=10, snapshot=snap)
    c.upsert("a", _vec(5), {"v": 2}, text="omega")
    c.delete("b")
    c.rebuild_index()

    after = c.search(_vec(0), k=10, snapshot=snap)
    assert [(h.id, h.metadata) for h in after.hits] == [(h.id, h.metadata) for h in before.hits]
    assert [h.id for h in after.hits] == ["a", "b", "c"]
    after_text = c.search(text="alpha", k=10, snapshot=snap)
    assert [(h.id, h.score) for h in after_text.hits] == [(h.id, h.score) for h in before_text.hits]

    # the current state is unchanged by keeping the old versions, and scores as a fresh index does
    now = c.search(_vec(0), k=10)
    assert [(h.id, h.metadata) for h in now.hits] == [("c", {"v": 1}), ("a", {"v": 2})]
    fresh = BM25Index(Tokenizer())
    fresh.add(0, "omega")
    fresh.add(1, "delta")
    assert [h.score for h in c.search(text="omega", k=10).hits] == [
        s for _, s in fresh.search("omega", 10)
    ]
    assert len(c) == 2 and c.get("b") is None
    c._check_visibility_arrays()  # noqa: SLF001

    snap.close()
    assert c.vacuum() == 2  # the old a and b, once no snapshot holds them
    assert [h.id for h in c.search(_vec(0), k=10).hits] == ["c", "a"]
    db.close()


def test_a_transaction_open_across_a_rebuild_still_sees_its_start(tmp_path):
    db = Database(tmp_path / "db")
    c = db.create_collection("c", DIM, metric="l2", index="flat")
    c.upsert("a", _vec(1), {"v": 1})
    tx = c.transaction()
    c.upsert("a", _vec(2), {"v": 2})
    c.rebuild_index()
    c.vacuum()
    pinned = c._snapshots.horizon(c.current_seq)  # noqa: SLF001
    assert pinned == tx.start_seq
    assert {v.metadata["v"] for v in c._versions.values()} == {1, 2}  # noqa: SLF001
    tx.rollback()
    db.close()


def test_erasure_after_a_rebuild_reaches_kept_old_versions(tmp_path):
    db = Database(tmp_path / "db")
    c = db.create_collection("c", DIM, metric="l2", index="flat")
    c.upsert("a", _vec(1), {"secret": "old"}, text="alpha")
    snap = c.snapshot()
    c.upsert("a", _vec(2), {"secret": "new"}, text="beta")
    c.rebuild_index()
    receipt = c.erase("a")
    assert receipt.versions == 2
    assert c.search(_vec(1), k=10, snapshot=snap).hits == []
    assert c.search(text="alpha", k=10, snapshot=snap).hits == []
    snap.close()
    db.close()
