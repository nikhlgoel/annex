"""T041 (issue #34): a scope sees only its own writes in the versions it reads back.

Record versions used to be the collection-wide commit sequence, so a tenant that wrote a record and read the version back saw
gaps equal to the other tenants' writes. A scoped write now carries its scope's own serial (`_sv`)."""

import json

import numpy as np
import pytest

from annex import Database
from annex.authority import Principal, ScopedCollection
from annex.db import Collection
from annex.errors import ConflictError

DIM = 4
ALICE = Principal("alice", write=("user:alice",), read=("user:alice",))
BOB = Principal("bob", write=("user:bob",), read=("user:bob",))


def vec(x):
    return np.array([x, 0, 0, 0], dtype=np.float32)


def doc(i, **kw):
    return {"id": f"r{i}", "vector": vec(i + 1), "metadata": {"n": i}, **kw}


def versions_alice_sees(coll):
    view = ScopedCollection(coll, ALICE)
    return {h.id: h.version for h in view.search(vec(1), k=50, filter=None).hits}


def new_collection(path):
    db = Database(path)
    return db, db.create_collection("m", dim=DIM, index="flat", metric="l2", scoped=True)


def alice_writes(coll, others_write_between: bool):
    a = ScopedCollection(coll, ALICE)
    b = ScopedCollection(coll, BOB)
    seen = []
    for i in range(6):
        a.upsert_many([doc(i)])
        if others_write_between:
            for j in range(
                i % 3 + 1
            ):  # a different amount of other-tenant traffic before each of alice's writes
                b.upsert_many([{"id": f"b{i}-{j}", "vector": vec(9), "metadata": {}}])
            b.delete(f"b{i}-0")
        seen.append(a.collection.get(f"user:alice{chr(0x1F)}r{i}").version)
    return seen


def test_a_tenants_versions_do_not_depend_on_what_other_tenants_write(tmp_path):
    db1, quiet = new_collection(tmp_path / "quiet")
    db2, busy = new_collection(tmp_path / "busy")
    try:
        alone = alice_writes(quiet, others_write_between=False)
        with_traffic = alice_writes(busy, others_write_between=True)
        assert alone == [1, 2, 3, 4, 5, 6]
        assert with_traffic == alone, "alice's versions show how much bob wrote"
    finally:
        db1.close()
        db2.close()


def test_the_versions_a_scoped_caller_reads_back_are_its_own_serials(tmp_path):
    db, coll = new_collection(tmp_path / "db")
    try:
        a, b = ScopedCollection(coll, ALICE), ScopedCollection(coll, BOB)
        a.upsert_many([doc(0), doc(1)])
        b.upsert_many([doc(0), doc(1), doc(2)])
        a.upsert_many([doc(2)])
        assert sorted(versions_alice_sees(coll).values()) == [1, 2, 3]
        assert (
            coll.get("user:bob\x1fr2").version == 3
        )  # bob's own count, not the commit sequence (which is 5 or 6)
    finally:
        db.close()


def test_if_version_works_with_the_scope_serial(tmp_path):
    db, coll = new_collection(tmp_path / "db")
    try:
        a = ScopedCollection(coll, ALICE)
        a.upsert_many([doc(0, if_version=0)])  # only if new
        v = coll.get("user:alice\x1fr0").version
        a.upsert_many([doc(0, if_version=v)])  # the current version: accepted
        with pytest.raises(ConflictError):
            a.upsert_many([doc(0, if_version=v)])  # stale now
        with pytest.raises(ConflictError):
            a.upsert_many([doc(0, if_version=0)])  # it exists
        assert a.delete("r0", if_version=coll.get("user:alice\x1fr0").version)
    finally:
        db.close()


def test_a_serial_is_never_reused_after_a_delete_and_a_recreate(tmp_path):
    db, coll = new_collection(tmp_path / "db")
    try:
        a = ScopedCollection(coll, ALICE)
        a.upsert_many([doc(0)])
        old = coll.get("user:alice\x1fr0").version
        a.delete("r0")
        a.upsert_many([doc(0)])
        assert coll.get("user:alice\x1fr0").version > old, (
            "a stale version could be accepted for the new record"
        )
        with pytest.raises(ConflictError):
            a.upsert_many([doc(0, if_version=old)])
    finally:
        db.close()


def test_a_serial_is_never_the_number_a_record_older_than_the_serials_shows(tmp_path, monkeypatch):
    """Such a record shows its commit sequence. A serial that reached the same number would make a version someone read
    before stand for other data, in ``if_version`` and in ``derived_from``."""
    db, coll = new_collection(tmp_path / "db")
    with monkeypatch.context() as old:
        old.setattr(Collection, "_next_scope_version", lambda self, scope: None)
        ScopedCollection(coll, BOB).upsert_many([doc(i) for i in range(20)])
        ScopedCollection(coll, ALICE).upsert_many([doc(0)])
    db.close()
    db = Database(tmp_path / "db")
    try:
        alice = ScopedCollection(db.open_collection("m"), ALICE)
        shown = alice.get("r0").version
        assert shown == 21
        for _ in range(30):
            alice.upsert_many([doc(0)])
            assert alice.get("r0").version > shown
    finally:
        db.close()


def test_serials_continue_across_a_clean_restart(tmp_path):
    db, coll = new_collection(tmp_path / "db")
    ScopedCollection(coll, ALICE).upsert_many([doc(0), doc(1), doc(2)])
    db.close()
    db = Database(tmp_path / "db")
    coll = db["m"] if hasattr(db, "__getitem__") else db.get_collection("m")
    ScopedCollection(coll, ALICE).upsert_many([doc(3)])
    assert coll.get("user:alice\x1fr3").version == 4, (
        "a clean restart should continue without a gap"
    )
    db.close()


def test_a_crash_skips_serials_but_never_repeats_one(tmp_path):
    db, coll = new_collection(tmp_path / "db")
    a = ScopedCollection(coll, ALICE)
    a.upsert_many([doc(i) for i in range(5)])
    last = coll.get("user:alice\x1fr4").version
    # a crash: the process dies without close(), so the file holds the reserved ceiling, not the exact next number
    on_disk = json.loads(
        (tmp_path / "db" / "m" / "scope_versions.json").read_text().split("\n", 1)[1]
    )
    assert on_disk["scopes"][coll._scope_label("user:alice")] >= last  # noqa: SLF001
    coll._store.close()  # noqa: SLF001 - release the files without the clean-close bookkeeping
    db._release_lock()  # noqa: SLF001
    db2 = Database(tmp_path / "db")
    coll2 = db2.get_collection("m") if hasattr(db2, "get_collection") else db2["m"]
    ScopedCollection(coll2, ALICE).upsert_many([doc(9)])
    assert coll2.get("user:alice\x1fr9").version > last
    db2.close()


def test_promotion_and_correction_get_serials_in_the_scope_they_write_to(tmp_path):
    db, coll = new_collection(tmp_path / "db")
    try:
        curator = Principal("c", write=("shared",), read=("user:*", "shared"), promote=("shared",))
        a = ScopedCollection(coll, ALICE)
        a.upsert_many([doc(0)])
        ScopedCollection(coll, curator).promote("r0", from_scope="user:alice", to_scope="shared")
        shared = [v for v in coll._versions.values() if v.metadata.get("_scope") == "shared"]  # noqa: SLF001
        assert [v.metadata["_sv"] for v in shared] == [1], (
            "the promoted record counts in the shared scope"
        )
        # a correction writes a new record and rewrites the old one: both are alice's writes, in her serial order
        before = coll.get("user:alicer0").version
        a.supersede("r0", {"id": "r0b", "vector": vec(3), "metadata": {"n": 7}})
        assert coll.get("user:alicer0b").version > before
        assert coll.get("user:alicer0").version > before
        # and a third tenant's first write is its own number 1, whatever the others have written
        carol = Principal("carol", write=("user:carol",), read=("user:carol",))
        ScopedCollection(coll, carol).upsert_many([doc(5)])
        assert coll.get("user:carolr5").version == 1
    finally:
        db.close()


def test_records_without_a_scope_keep_the_commit_sequence_as_their_version(tmp_path):
    db = Database(tmp_path / "plain")
    coll = db.create_collection("p", dim=DIM, index="flat", metric="l2")
    seq = coll.upsert("a", vec(1), {"k": 1})
    assert coll.get("a").version == seq
    db.close()


def test_the_serial_file_never_holds_a_scope_name(tmp_path):
    # an erasure is meant to leave no trace of an identifier; a tenant's name in a sidecar would be one
    db, coll = new_collection(tmp_path / "db")
    ScopedCollection(
        coll, Principal("p", write=("patient:30789",), read=("patient:30789",))
    ).upsert_many([doc(0)])
    db.close()
    raw = (tmp_path / "db" / "m" / "scope_versions.json").read_bytes()
    assert b"patient" not in raw and b"30789" not in raw


def test_the_floor_an_old_record_raised_outlives_the_record(tmp_path, monkeypatch):
    """A session that only deletes writes no serial of its own, so the floor has to be saved when it is raised."""
    db, coll = new_collection(tmp_path / "db")
    with monkeypatch.context() as old:
        old.setattr(Collection, "_next_scope_version", lambda self, scope: None)
        ScopedCollection(coll, BOB).upsert_many([doc(i) for i in range(20)])
        ScopedCollection(coll, ALICE).upsert_many([doc(0)])
    db.close()
    db = Database(tmp_path / "db")
    alice = ScopedCollection(db.open_collection("m"), ALICE)
    shown = alice.get("r0").version
    alice.delete("r0")
    db.close()
    db = Database(tmp_path / "db")
    try:
        alice = ScopedCollection(db.open_collection("m"), ALICE)
        for _ in range(30):
            alice.upsert_many([doc(0)])
            assert alice.get("r0").version > shown
    finally:
        db.close()
