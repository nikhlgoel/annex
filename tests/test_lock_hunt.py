"""Locks and lock-like mechanisms (the directory lock, snapshot pins, the registry lock) held and released correctly.

Found by the lock audit of 2026-12-16 (docs/CONCURRENCY.md): a collection handle kept after its Database closed could
still rewrite the store another Database now held (its manifest, its log) and lose that holder's data; a transaction or
snapshot dropped without being closed pinned the vacuum horizon for the life of the process; a signing key set while a
collection was being opened did not reach that collection.
"""

from __future__ import annotations

import gc
import threading

import numpy as np
import pytest

from annex import Database, DatabaseLockedError
from annex.signing import SigningKey

DIM = 4


def vec(i: float) -> np.ndarray:
    return np.arange(DIM, dtype=np.float32) + i


def test_a_stale_close_does_not_rewrite_a_store_another_database_holds(tmp_path):
    path = tmp_path / "db"
    first = Database(path)
    stale = first.create_collection("c", DIM, index="flat", metric="l2")
    stale.upsert("a", vec(1))
    first.close()  # closes `stale` and releases the directory lock; the object lives on

    second = Database(path)
    live = second["c"]
    for i in range(5):
        live.upsert(f"n{i}", vec(i + 2))
    live.flush()  # the records now live in a segment the stale handle has never seen
    second.close()

    stale.close()  # used to write its own manifest (no segments) over the newer one

    with Database(path) as third:
        assert len(third["c"]) == 6  # was 0: recovery shredded the segment as an orphan


def test_a_stale_handle_cannot_flush_into_or_truncate_the_new_holders_log(tmp_path):
    path = tmp_path / "db"
    first = Database(path)
    stale = first.create_collection("c", DIM, index="flat", metric="l2")
    stale.upsert("a", vec(1))  # still in the stale handle's memtable
    first.close()

    second = Database(path)
    live = second["c"]
    live.upsert("b", vec(2))  # acknowledged, in the log only
    with pytest.raises(DatabaseLockedError):
        stale.flush()  # used to write a segment, a manifest, and empty the live log
    with pytest.raises(DatabaseLockedError):
        stale.upsert("x", vec(3))
    second.close()
    with Database(path) as third:
        assert sorted(third["c"]._current) == ["a", "b"]  # noqa: SLF001


def test_an_abandoned_transaction_does_not_pin_vacuum_forever(tmp_path):
    with Database(tmp_path / "db") as db:
        coll = db.create_collection("c", DIM, index="flat", metric="l2")
        coll.upsert("a", vec(1))
        txn = coll.transaction()  # never committed, rolled back or used in a with block
        txn.upsert("b", vec(2))
        del txn
        gc.collect()
        coll.upsert("a", vec(3))  # the first version of "a" is now dead
        assert len(coll._snapshots) == 0  # noqa: SLF001 - was 1, for good
        assert coll.vacuum() == 1  # was 0: the horizon stayed at the abandoned transaction


def test_an_abandoned_snapshot_does_not_pin_vacuum_forever(tmp_path):
    with Database(tmp_path / "db") as db:
        coll = db.create_collection("c", DIM, index="flat", metric="l2")
        coll.upsert("a", vec(1))
        snap = coll.snapshot()
        assert len(coll._snapshots) == 1  # noqa: SLF001
        del snap
        gc.collect()
        coll.upsert("a", vec(3))
        assert len(coll._snapshots) == 0  # noqa: SLF001
        assert coll.vacuum() == 1


def test_a_closed_snapshot_stays_closed_and_a_live_one_stays_pinned(tmp_path):
    with Database(tmp_path / "db") as db:
        coll = db.create_collection("c", DIM, index="flat", metric="l2")
        coll.upsert("a", vec(1))
        with coll.snapshot() as snap:
            coll.upsert("a", vec(2))
            gc.collect()
            assert coll.vacuum() == 0  # still referenced: still pinned
            assert coll.search(vec(1), k=1, snapshot=snap).hits[0].id == "a"
        assert coll.vacuum() == 1


def test_a_signing_key_set_while_a_collection_opens_reaches_it(tmp_path, monkeypatch):
    """The setter walked the open collections without the registry lock: a collection being built at that moment
    was registered after the walk and kept no key, so its certificates went out unsigned."""
    import annex.db as db_module

    db = Database(tmp_path / "db")
    key = SigningKey.generate()
    real = db_module.Collection._write_config
    setter: list[threading.Thread] = []

    def build(self):
        real(self)  # the collection holds the old key (none) and is not registered yet
        if not setter:  # another thread sets the key while this collection is half registered
            t = threading.Thread(target=setattr, args=(db, "signing_key", key))
            setter.append(t)
            t.start()
            t.join(0.5)  # with the fix it waits for the registry lock: let this open finish first

    monkeypatch.setattr(db_module.Collection, "_write_config", build)
    coll = db.create_collection("c", DIM, index="flat", metric="l2")
    setter[0].join(5)
    assert not setter[0].is_alive()
    assert db.signing_key is key
    assert coll.signing_key is key  # was None
    db.close()


# ---------------------------------------------------------------- one directory, one Collection object
def test_a_name_that_differs_only_in_case_is_refused(tmp_path):
    """On a case-insensitive filesystem "M" and "m" are one directory: a second Collection object on it kept its own
    log and memory, and an acknowledged write was lost on reopen. Refused everywhere, so a database also moves."""
    from annex.errors import ConfigError, NotFoundError

    with Database(tmp_path / "db") as db:
        db.create_collection("m", DIM, index="flat", metric="l2")
        with pytest.raises(ConfigError, match="only in case"):
            db.create_collection("M", DIM, index="flat", metric="l2")
        with pytest.raises(NotFoundError):
            db.open_collection("M")
        with pytest.raises(NotFoundError):
            db.drop_collection("M")
        nfd = "caf" + "e\u0301"  # "café" decomposed: one directory with the composed name on APFS
        db.create_collection("caf\u00e9", DIM, index="flat", metric="l2")
        with pytest.raises(ConfigError):
            db.create_collection(nfd, DIM, index="flat", metric="l2")
        assert db.list_collections() == ["caf\u00e9", "m"]


def _case_insensitive(directory) -> bool:
    probe = directory / "CaseProbe"
    probe.mkdir()
    try:
        return (directory / "caseprobe").exists()
    finally:
        probe.rmdir()


def test_a_case_variant_never_opens_a_second_collection_on_one_store(tmp_path):
    if not _case_insensitive(tmp_path):
        pytest.skip("needs a case-insensitive directory (NTFS, default APFS)")
    from annex.errors import NotFoundError

    with Database(tmp_path / "db") as db:
        low = db.create_collection("m", DIM, index="flat", metric="l2")
        low.upsert("a", vec(1))
        with pytest.raises(NotFoundError):
            db.open_collection("M")  # used to open the same files a second time
        with pytest.raises(NotFoundError):
            db.drop_collection("M")  # used to delete the live collection's directory
    with Database(tmp_path / "db") as db:
        assert sorted(db["m"]._current) == ["a"]  # noqa: SLF001
