"""Losses a durability study reproduced at 6c7d4b6: a lock dropped while a collection could still write, a missing
manifest taken for a new store, interrupted writes and rebuilds, damage after a clean close taken for a torn write,
an unchecked erasure journal, and a close or drop that stopped half way."""

from __future__ import annotations

import gc
import os
from pathlib import Path

import numpy as np
import pytest

from annex import Database
from annex.activation import LOG_FILE, log_for
from annex.errors import CorruptionError, DatabaseLockedError
from annex.storage.lsm import JOURNAL, LSMStore
from annex.storage.wal import WriteAheadLog

DIM = 4


def vec(i: int) -> np.ndarray:
    return np.array([i + 1, 1, 0, 0], dtype=np.float32)


def make(root: Path, n: int = 3, *, flush: bool = False) -> None:
    with Database(root) as db:
        c = db.create_collection("c", DIM, metric="l2", index="flat")
        for i in range(n):
            c.upsert(f"d{i}", vec(i), {"n": i})
        if flush:
            c.flush()


def ids(root: Path) -> list[str]:
    with Database(root) as db:
        return sorted(db.open_collection("c")._current)


def test_a_collection_keeps_its_database_locked(tmp_path: Path) -> None:
    db = Database(tmp_path / "db")
    c = db.create_collection("c", DIM, metric="l2", index="flat")
    del db
    gc.collect()
    with pytest.raises(DatabaseLockedError):
        Database(tmp_path / "db")
    c.upsert("a", vec(0))
    c.close()
    del c
    gc.collect()
    Database(tmp_path / "db").close()


def test_a_missing_manifest_is_refused_and_the_segments_stay(tmp_path: Path) -> None:
    make(tmp_path / "db", 5, flush=True)
    data = tmp_path / "db" / "c" / "data"
    manifest = (data / "MANIFEST.json").read_bytes()
    segments = {p.name: p.read_bytes() for p in data.glob("seg-*.aseg")}
    assert segments
    (data / "MANIFEST.json").unlink()
    with Database(tmp_path / "db") as db, pytest.raises(CorruptionError, match="MANIFEST"):
        db.open_collection("c")
    assert {p.name: p.read_bytes() for p in data.glob("seg-*.aseg")} == segments
    (data / "MANIFEST.json").write_bytes(manifest)
    assert len(ids(tmp_path / "db")) == 5


@pytest.mark.parametrize("stop", [KeyboardInterrupt, SystemExit])
def test_a_write_interrupted_right_after_the_log_append_leaves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stop: type[BaseException]
) -> None:
    make(tmp_path / "db")
    with Database(tmp_path / "db") as db:
        c = db.open_collection("c")
        real = LSMStore.log

        def interrupted(self, *args, **kwargs):
            real(self, *args, **kwargs)
            raise stop

        with monkeypatch.context() as m:
            m.setattr(LSMStore, "log", interrupted)
            with pytest.raises(stop):
                c.upsert("x", vec(9))
        assert "x" not in c._current
        c.upsert("later", vec(7))
    assert ids(tmp_path / "db") == ["d0", "d1", "d2", "later"]


def test_an_interrupted_rebuild_leaves_every_document_as_it_was(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import annex.db

    with Database(tmp_path / "db") as db:
        c = db.create_collection("c", DIM, metric="l2", index="hnsw")
        for i in range(9):
            c.upsert(f"d{i}", vec(i), {"n": i})
        for i in (0, 3, 4):
            c.delete(f"d{i}")
        real = annex.db.PayloadIndex
        calls = []

        def once(*args, **kwargs):
            calls.append(1)
            if len(calls) == 1:
                raise KeyboardInterrupt
            return real(*args, **kwargs)

        with monkeypatch.context() as m:
            m.setattr(annex.db, "PayloadIndex", once)
            with pytest.raises(KeyboardInterrupt):
                c.rebuild_index()
        for i in (1, 2, 5, 6, 7, 8):
            assert c.get(f"d{i}").metadata == {"n": i}
            assert c.search(vec(i), k=1)[0].id == f"d{i}"


@pytest.mark.parametrize("damage", ["shorten", "delete", "flip"])
def test_damage_to_the_log_after_a_clean_close_is_not_taken_for_a_torn_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    make(tmp_path / "db")
    log = tmp_path / "db" / "c" / "data" / "wal.log"
    raw = log.read_bytes()
    if damage == "delete":
        log.unlink()
    else:
        log.write_bytes(
            raw[:-5] if damage == "shorten" else raw[:-3] + bytes([raw[-3] ^ 1]) + raw[-2:]
        )
    with (
        Database(tmp_path / "db") as db,
        pytest.raises(CorruptionError, match="ANNEX_ACCEPT_LOG_LOSS"),
    ):
        db.open_collection("c")
    monkeypatch.setenv("ANNEX_ACCEPT_LOG_LOSS", "1")
    assert len(ids(tmp_path / "db")) < 3


def test_a_stop_without_a_close_after_a_clean_one_still_recovers(tmp_path: Path) -> None:
    make(tmp_path / "db")
    db = Database(tmp_path / "db")
    c = db.open_collection("c")
    c.upsert("more", vec(5))
    c.flush()  # the log is replaced: what was recorded about the old one no longer applies
    c.upsert("last", vec(6))
    c._store.wal._fh.write(b"torn")
    c._store.wal._fh.close()
    db._release_lock()
    assert ids(tmp_path / "db") == ["d0", "d1", "d2", "last", "more"]


@pytest.mark.parametrize("damage", ["flip", "empty", "delete", "shorten"])
def test_a_damaged_erasure_journal_is_refused(tmp_path: Path, damage: str) -> None:
    make(tmp_path / "db")
    with Database(tmp_path / "db") as db:
        c = db.open_collection("c")
        c.erase_many(["d0"])
        c.erase_many(["d1"])
    journal = tmp_path / "db" / "c" / "data" / JOURNAL
    raw = journal.read_bytes()
    if damage == "delete":
        journal.unlink()
    elif damage == "flip":
        journal.write_bytes((b"1" if raw[:1] == b"0" else b"0") + raw[1:])
    else:
        journal.write_bytes(b"" if damage == "empty" else raw[: raw.index(b"\n") + 1])
    with Database(tmp_path / "db") as db, pytest.raises(CorruptionError, match="journal"):
        db.open_collection("c")


def test_one_collection_failing_to_close_does_not_leave_the_others_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = Database(tmp_path / "db")
    a = db.create_collection("a", DIM, metric="l2", index="flat")
    b = db.create_collection("b", DIM, metric="l2", index="flat")

    def full(**kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(a._store, "_write_manifest", full)
    with pytest.raises(OSError, match="No space"):
        db.close()
    assert a._closed and b._closed and b._store.wal._fh.closed and a._store.wal._fh.closed
    with pytest.raises(DatabaseLockedError):
        b.upsert("x", vec(0))
    Database(tmp_path / "db").close()


def test_a_drop_cut_off_half_way_does_not_bring_the_collection_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import annex.db

    make(tmp_path / "db", 5, flush=True)
    real = annex.db.shred
    calls = []

    def stops(path, *args, **kwargs):
        calls.append(path)
        if len(calls) > 1:
            raise KeyboardInterrupt
        real(path, *args, **kwargs)

    with Database(tmp_path / "db") as db, monkeypatch.context() as m:
        m.setattr(annex.db, "shred", stops)
        with pytest.raises(KeyboardInterrupt):
            db.drop_collection("c")
    with Database(tmp_path / "db") as db:
        assert db.list_collections() == []
        assert len(db.create_collection("c", 8, metric="l2", index="flat")) == 0
    assert not (tmp_path / "db" / ".import-staging").exists()


def test_close_makes_the_log_durable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db = Database(tmp_path / "db")
    db.create_collection("c", DIM, metric="l2", index="flat").upsert("a", vec(0))
    log = os.stat(tmp_path / "db" / "c" / "data" / "wal.log").st_ino
    synced = []
    real = os.fsync

    def record(fd):
        synced.append(os.fstat(fd).st_ino)
        real(fd)

    monkeypatch.setattr(os, "fsync", record)
    db.close()
    assert log in synced


def test_a_write_that_could_not_be_removed_is_not_called_rolled_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = Database(tmp_path / "db")
    c = db.create_collection("c", DIM, metric="l2", index="flat")

    def broken(*args, **kwargs):
        raise OSError(5, "I/O error")

    with monkeypatch.context() as m:
        m.setattr(os, "fsync", broken)
        m.setattr(WriteAheadLog, "_truncate", broken)
        with pytest.raises(OSError, match="I/O error"):
            c.upsert_many([{"id": "x", "vector": vec(0)}])
    with pytest.raises(CorruptionError) as refused:
        c.upsert("y", vec(1))
    assert "was rolled back" not in str(refused.value)
    db.close()


def test_a_crash_while_creating_a_collection_does_not_tie_its_name_to_a_dimension(
    tmp_path: Path,
) -> None:
    Database(tmp_path / "db").close()
    LSMStore(
        tmp_path / "db" / "c" / "data", DIM
    ).close()  # all a crash before collection.json leaves
    with Database(tmp_path / "db") as db:
        assert db.create_collection("c", 8, metric="l2", index="flat").config.dim == 8


def test_listeners_hear_of_an_erasure_the_graph_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = Database(tmp_path / "db")
    c = db.create_collection("c", DIM, metric="l2", index="hnsw")
    for i in range(3):
        c.upsert(f"doc-{i}-x", vec(i))
    heard: list[str] = []
    c.add_erase_listener(heard.extend)
    log_for(c).mark("tester", ["doc-1-x"], "session-1")

    def broken(key: int) -> None:
        raise MemoryError

    monkeypatch.setattr(c._index, "purge", broken)
    with pytest.raises(MemoryError):
        c.erase("doc-1-x")
    assert heard == ["doc-1-x"]
    log = tmp_path / "db" / "c" / LOG_FILE
    assert not log.exists() or b"doc-1-x" not in log.read_bytes()
    db.close()
