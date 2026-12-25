"""A batch a crash cut off before its commit marker stays out, also after later writes and restarts."""

from __future__ import annotations

import numpy as np
import pytest

from annex import Database
from annex.storage.codec import Frame, FrameType
from annex.storage.lsm import FLAG_TXN, LSMStore, StoredRecord
from annex.storage.wal import WriteAheadLog

V = np.arange(1, 5, dtype=np.float32)


class Killed(BaseException):
    pass


def cut_off(monkeypatch, coll, ids: list[str], torn: int = 0) -> None:
    """Write a batch of ``ids`` as a process that dies while appending it: every frame but the commit marker reaches
    the log, and ``torn`` bytes of that."""
    from annex.storage.codec import encode_frame

    def append_many(self, frames, *, fsync=False):
        assert frames[-1].type is FrameType.TXN_COMMIT
        blob = b"".join(encode_frame(f) for f in frames[:-1])
        self._fh.write(blob + encode_frame(frames[-1])[:torn])
        raise Killed

    with monkeypatch.context() as m:
        m.setattr(WriteAheadLog, "append_many", append_many)
        with pytest.raises(Killed):
            coll.upsert_many([{"id": i, "vector": V} for i in ids])


@pytest.mark.parametrize("torn", [0, 3])
@pytest.mark.parametrize("earlier", [False, True])
def test_a_batch_cut_off_by_a_crash_does_not_come_back_with_the_next_one(
    tmp_path, monkeypatch, earlier, torn
):
    # before: its frames stayed in the log, the next batch's commit marker committed them too, and after one more
    # restart the documents of a write that was never acknowledged were there
    db = Database(tmp_path / "db")
    c = db.create_collection("c", 4, metric="l2", index="flat")
    if earlier:
        c.upsert("base", V)
    base = ["base"] if earlier else []
    cut_off(monkeypatch, c, ["lost1", "lost2"], torn)
    c._store.wal._fh.close()  # what the end of a process does: its files are closed and its lock is freed
    db._release_lock()

    with Database(tmp_path / "db") as db:
        c = db.open_collection("c")
        assert sorted(c._current) == base
        assert b"lost1" not in (tmp_path / "db" / "c" / "data" / "wal.log").read_bytes()
        c.upsert_many([{"id": "next", "vector": V}])
    with Database(tmp_path / "db") as db:
        assert sorted(db.open_collection("c")._current) == [*base, "next"]


def test_a_log_that_already_holds_a_cut_off_batch_before_a_committed_one_drops_it(tmp_path):
    # what an earlier version of the library could leave behind: the numbering starting again marks the cut
    store = LSMStore(tmp_path / "s", 4)
    frames = [
        store.frame_of(StoredRecord(i, V, {}, None, seq), txn=True)
        for i, seq in (("lost1", 1), ("lost2", 2), ("kept1", 1), ("kept2", 2))
    ]
    assert all(f.flags & FLAG_TXN for f in frames)
    store.wal.append_many([*frames, Frame(FrameType.TXN_COMMIT, 2, b"")])
    store.close()
    with LSMStore(tmp_path / "s", 4) as store:
        assert sorted(r.id for r in store.iter_live()) == ["kept1", "kept2"]


def test_an_unfinished_batch_is_dropped_without_writing_anything_new(tmp_path, monkeypatch):
    # a full disk: the database must still open, and cutting the log needs no new space
    db = Database(tmp_path / "db")
    c = db.create_collection("c", 4, metric="l2", index="flat")
    c.upsert("base", V)
    cut_off(monkeypatch, c, ["lost1", "lost2"])
    c._store.wal._fh.close()
    db._release_lock()

    def full(*args, **kwargs):
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as m:
        m.setattr("annex.storage.lsm.SegmentWriter", full)
        m.setattr("annex.storage.lsm.write_sealed", full)
        db = Database(tmp_path / "db")
        assert sorted(db.open_collection("c")._current) == ["base"]
    db.close()
    assert b"lost1" not in (tmp_path / "db" / "c" / "data" / "wal.log").read_bytes()
