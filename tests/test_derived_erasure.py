"""R27: erasing a source erases everything recorded as derived from it (R19, R22).

A summary restates a fact in other words, so the byte scan that verifies an erasure cannot find it: only the recorded
link can. The link is followed through every stored version, in any scope, and through promoted copies.
"""

from __future__ import annotations

import shutil

import pytest

from annex import Database
from annex.authority import NEW, Principal, ScopedCollection, compose_id
from annex.errors import AuthorizationError, ConflictError, NotFoundError, SchemaError
from annex.mcp import McpServer
from annex.storage.lsm import LSMStore

DIM = 4
ANA, TEAM = "user:ana", "team:t"
ALL = ("observed", "told", "inferred", "summarised")
SECRET = "the door code is 74200"
FACT = "ana's door code: seven four two hundred"  # the same fact, not the same bytes

WRITER = Principal("writer", write=(ANA,), read=(ANA,), sources=ALL)
TEAMER = Principal("teamer", write=(TEAM,), read=(TEAM, ANA), sources=ALL)
OUTSIDER = Principal("outsider", write=(TEAM,), read=(TEAM,), sources=ALL)
ROOT = Principal("root", admin=True, read=("*",), write=("*",), promote=("*",), sources=ALL)


@pytest.fixture
def db(tmp_path):
    d = Database(tmp_path / "db")
    d.create_collection("m", dim=DIM, index="flat", metric="l2", scoped=True)
    return d


def raw(db):
    return db.open_collection("m")


class Reader(ScopedCollection):
    """A client that has just read what it derives from: it gives each source the version it finds, or says that its
    own batch writes it. A source that names a version is left as it is."""

    def upsert_many(self, docs):
        written = {compose_id(d["scope"], d["id"]) for d in docs}
        return super().upsert_many([self.told(d, written) for d in docs])

    def supersede(self, old_id, doc, **options):
        return super().supersede(old_id, self.told(doc, set()), **options)

    def told(self, doc, written):
        named = doc.get("derived_from")
        if not isinstance(named, list):
            return doc
        return {**doc, "derived_from": [self.version_of(s, doc, written) for s in named]}

    def version_of(self, source, doc, written):
        source = {"id": source} if isinstance(source, str) else source
        if "id" not in source or "version" in source:
            return source
        parent = compose_id(source.get("scope", doc["scope"]), source["id"])
        if parent in written and parent != compose_id(doc["scope"], doc["id"]):
            return {**source, "version": NEW}
        found = self.collection.get(parent)
        return {**source, "version": 0 if found is None else found.version}


def view(db, principal=WRITER):
    return Reader(raw(db), principal)


def doc(i, text, source="observed", *, scope=ANA, v=0, **extra):
    vector = [0.0] * DIM
    vector[v] = 1.0
    return {"id": i, "vector": vector, "text": text, "source": source, "scope": scope, **extra}


def summary(i, text, parents, **kw):
    return doc(i, text, "summarised", v=1, derived_from=parents, **kw)


def files_holding(db, text):
    needle = text.encode()
    return sorted(
        p.name
        for p in db.path.rglob("*")
        # the lock holds no record data, and Windows refuses to read it while it is held
        if p.is_file() and p.name != "annex.lock" and needle in p.read_bytes()
    )


def texts_at(db, snapshot):
    return [h.text for h in raw(db).search([1.0] * DIM, k=10, snapshot=snapshot).hits]


def exists(db, scope, i):
    return raw(db).get(compose_id(scope, i)) is not None


def test_erasing_a_source_erases_the_summary_made_from_it(db):
    view(db).upsert_many([doc("x", SECRET)])
    view(db).upsert_many([summary("s", FACT, ["x"])])
    assert files_holding(db, FACT)

    receipt = view(db).erase(["x"], scope=ANA)

    assert not exists(db, ANA, "s")
    assert files_holding(db, FACT) == []
    assert files_holding(db, SECRET) == []
    assert receipt["documents"] == 1
    assert receipt["derived_records_erased"] == 1
    assert receipt["verified"]


def test_a_summary_of_a_summary_goes_too(db):
    view(db).upsert_many([doc("x", SECRET), doc("y", "unrelated", v=2)])
    view(db).upsert_many([summary("s", FACT, ["x", "y"])])
    view(db).upsert_many([summary("ss", "digest of the summary", ["s"])])

    receipt = view(db).erase(["x"], scope=ANA)

    assert not exists(db, ANA, "s") and not exists(db, ANA, "ss")
    assert exists(db, ANA, "y"), "a sibling source is not derived from the erased one"
    assert receipt["derived_records_erased"] == 2


def test_a_summary_in_a_scope_the_eraser_cannot_remove_from_goes_too(db):
    view(db).upsert_many([doc("x", SECRET)])
    view(db, TEAMER).upsert_many([summary("s", FACT, [{"id": "x", "scope": ANA}], scope=TEAM)])

    view(db).erase(["x"], scope=ANA)

    assert not exists(db, TEAM, "s")


def test_a_promoted_copy_of_a_summary_goes_too(db):
    view(db).upsert_many([doc("x", SECRET)])
    view(db).upsert_many([summary("s", FACT, ["x"])])
    view(db, ROOT).promote("s", from_scope=ANA, to_scope=TEAM)

    receipt = view(db).erase(["x"], scope=ANA)

    assert not exists(db, TEAM, "s")
    assert receipt["derived_records_erased"] == 1
    assert receipt["promoted_copies_erased"] == 1
    assert files_holding(db, FACT) == []


@pytest.mark.parametrize("flush", [False, True])
def test_a_deleted_summary_leaves_no_bytes_behind(db, flush):
    view(db).upsert_many([doc("x", SECRET)])
    if flush:
        raw(db).flush()  # the summary lands in a segment that holds none of the erased ids
    view(db).upsert_many([summary("s", FACT, ["x"])])
    if flush:
        raw(db).flush()
    view(db).delete("s", scope=ANA)

    view(db).erase(["x"], scope=ANA)

    assert files_holding(db, FACT) == []


@pytest.mark.parametrize("flush", [False, True])
def test_an_overwritten_summary_keeps_its_new_content_and_loses_the_old(db, flush):
    view(db).upsert_many([doc("x", SECRET)])
    if flush:
        raw(db).flush()
    view(db).upsert_many([summary("s", FACT, ["x"])])
    if flush:
        raw(db).flush()
    old = raw(db).snapshot()  # sees the summary
    view(db).upsert_many([doc("s", "shopping list", v=3)])
    assert FACT in texts_at(db, old)

    view(db).erase(["x"], scope=ANA)

    assert raw(db).get(compose_id(ANA, "s")).text == "shopping list"
    assert files_holding(db, FACT) == []
    assert FACT not in texts_at(db, old)


def test_an_open_snapshot_stops_seeing_a_deleted_copy(db):
    view(db).upsert_many([doc("x", SECRET)])
    view(db, ROOT).promote("x", from_scope=ANA, to_scope=TEAM)
    snap = raw(db).snapshot()
    view(db, ROOT).delete("x", scope=TEAM)
    assert SECRET in texts_at(db, snap)

    view(db).erase(["x"], scope=ANA)

    assert SECRET not in texts_at(db, snap)


def test_the_link_survives_a_reopen_and_binds_every_eraser(db):
    view(db).upsert_many([doc("x", SECRET)])
    view(db).upsert_many([summary("s", FACT, ["x"])])
    path = db.path
    db.close()
    db = Database(path)

    raw(db).erase(compose_id(ANA, "x"))  # not through the authority layer: the engine cascades

    assert not exists(db, ANA, "s")
    assert files_holding(db, FACT) == []


def test_listeners_hear_of_every_record_that_went(db):
    heard: list[str] = []
    raw(db).add_erase_listener(heard.extend)
    view(db).upsert_many([doc("x", SECRET)])
    view(db).upsert_many([summary("s", FACT, ["x"])])

    view(db).erase(["x"], scope=ANA)

    assert sorted(heard) == sorted([compose_id(ANA, "x"), compose_id(ANA, "s")])


def test_provenance_names_the_sources_the_caller_may_read(db):
    view(db).upsert_many([doc("x", SECRET)])
    view(db, TEAMER).upsert_many([summary("s", FACT, [{"id": "x", "scope": ANA}], scope=TEAM)])

    assert view(db, TEAMER).get("s", scope=TEAM).provenance["derived_from"] == [
        {"id": "x", "scope": ANA}
    ]
    assert view(db, OUTSIDER).get("s", scope=TEAM).provenance["derived_from"] == []


def test_a_correction_keeps_the_link_and_both_versions_go(db):
    view(db).upsert_many([doc("x", SECRET)])
    view(db).upsert_many([summary("s", FACT, ["x"])])
    view(db).supersede("s", summary("s2", "corrected: " + FACT, ["x"]))

    view(db).erase(["x"], scope=ANA)

    assert not exists(db, ANA, "s") and not exists(db, ANA, "s2")
    assert files_holding(db, FACT) == []


@pytest.mark.parametrize(
    ("record", "error"),
    [
        (
            doc("s", "t", "observed", derived_from=["x"]),
            SchemaError,
        ),  # only derived classes have sources
        (doc("s", "t", "told", derived_from=["x"]), SchemaError),
        (summary("s", "t", ["gone"]), NotFoundError),
        (summary("s", "t", ["s"]), NotFoundError),  # no earlier version of itself to be made from
        (summary("s", "t", [{"id": "x", "version": "1"}]), SchemaError),
        (summary("s", "t", "x"), SchemaError),
        (summary("s", "t", [{"scope": ANA}]), SchemaError),
        (summary("s", "t", [f"p{i}" for i in range(101)]), SchemaError),
    ],
)
def test_a_link_that_cannot_be_honoured_is_refused(db, record, error):
    view(db).upsert_many([doc("x", SECRET)])
    with pytest.raises(error):
        view(db).upsert_many([record])
    assert not exists(db, ANA, "s")


def test_a_source_the_writer_may_not_read_is_refused_without_saying_whether_it_exists(db):
    view(db).upsert_many([doc("x", SECRET)])
    for name in ("x", "nothing-here"):
        with pytest.raises(AuthorizationError):
            view(db, OUTSIDER).upsert_many(
                [summary("s", "t", [{"id": name, "scope": ANA}], scope=TEAM)]
            )


def test_a_summary_of_erased_data_cannot_be_stored_afterwards(db):
    view(db).upsert_many([doc("x", SECRET)])
    view(db).erase(["x"], scope=ANA)
    with pytest.raises(NotFoundError):
        view(db).upsert_many([summary("s", FACT, ["x"])])
    assert files_holding(db, FACT) == []


def test_sources_written_in_the_same_batch_count(db):
    view(db).upsert_many([doc("x", SECRET), summary("s", FACT, ["x"])])

    view(db).erase(["x"], scope=ANA)

    assert not exists(db, ANA, "s")


def mcp_call(server, name, args):
    request = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": name, "arguments": args},
    }
    return server.handle(request)["result"]


def test_an_agent_can_declare_the_sources_over_mcp(db):
    view(db).upsert_many([doc("x", SECRET)])
    server = McpServer(db, WRITER)
    server.handle(
        {
            "jsonrpc": "2.0",
            "id": 0,
            "method": "initialize",
            "params": {"protocolVersion": "2025-06-18"},
        }
    )
    written = mcp_call(
        server,
        "memory_write",
        {
            "collection": "m",
            "id": "s",
            "scope": ANA,
            "text": FACT,
            "vector": [0.0, 1.0, 0.0, 0.0],
            "source": "summarised",
            "derived_from": [{"id": "x", "version": view(db).get("x", scope=ANA).version}],
        },
    )
    assert written["isError"] is False, written

    view(db).erase(["x"], scope=ANA)

    assert not exists(db, ANA, "s")


def test_a_source_brings_only_the_ancestry_of_the_version_that_was_read(db):
    view(db).upsert_many([doc("x", SECRET)])
    view(db).upsert_many([summary("s", FACT, ["x"])])
    view(db).upsert_many([summary("before", "digest of the old summary", ["s"])])
    view(db).delete("s", scope=ANA)
    view(db).upsert_many([doc("s", "shopping list", v=3)])
    read = view(db).get("s", scope=ANA).version
    view(db).upsert_many(
        [summary("after", "digest of the shopping list", [{"id": "s", "version": read}])]
    )
    with pytest.raises(
        SchemaError, match="which version of 's'"
    ):  # it may have been the old summary
        ScopedCollection(raw(db), WRITER).upsert_many([summary("unsaid", "a digest of it", ["s"])])

    receipt = view(db).erase(["x"], scope=ANA)

    assert exists(db, ANA, "s") and exists(db, ANA, "after")
    assert not exists(db, ANA, "before") and not exists(db, ANA, "unsaid")
    assert receipt["derived_records_erased"] == 1
    assert files_holding(db, FACT) == []


def test_what_was_made_before_an_id_held_a_copy_stays(db):
    """One id, three lives: its own record, then a copy of the erased one, then its own again."""
    view(db).upsert_many([doc("x", SECRET), doc("s", "first life", v=2)])
    view(db).upsert_many([summary("early", "digest of the first life", ["s"])])
    view(db).delete("s", scope=ANA)
    view(db).upsert_many([summary("s", FACT, ["x"])])
    view(db).delete("s", scope=ANA)
    view(db).upsert_many([doc("s", "third life", v=3)])

    view(db).erase(["x"], scope=ANA)

    assert exists(db, ANA, "early") and exists(db, ANA, "s")
    assert files_holding(db, FACT) == []


# -- found by review: what has to hold when a record in between is gone --------------------------


def chain(db):
    """x -> s (a summary of x) -> t (a summary of s)."""
    view(db).upsert_many([doc("x", SECRET)])
    view(db).upsert_many([summary("s", FACT, ["x"])])
    view(db).upsert_many([summary("t", "a digest of the summary: 7-4-2-0-0", ["s"])])


def reopen(db):
    db.close()
    return Database(db.path)


@pytest.mark.parametrize("change", ["delete", "rewrite"])
@pytest.mark.parametrize("after", ["nothing", "vacuum", "reopen", "compact"])
def test_the_record_in_between_need_not_survive(db, change, after):
    chain(db)
    if change == "delete":
        view(db).delete("s", scope=ANA)
    else:
        view(db).upsert_many([doc("s", "unrelated", v=2)])
    if after == "vacuum":
        raw(db).vacuum()
    elif after == "compact":
        raw(db)._store.drop_shadowed()  # noqa: SLF001
    if after in ("reopen", "compact"):
        db = reopen(db)

    receipt = view(db).erase(["x"], scope=ANA)

    assert receipt["verified"]
    assert not exists(db, ANA, "t")
    assert files_holding(db, "7-4-2-0-0") == []
    assert files_holding(db, FACT) == []


@pytest.mark.parametrize("change", ["delete", "rewrite"])
@pytest.mark.parametrize("compacted", [False, True])
def test_a_vacuumed_summary_leaves_no_row_behind(db, change, compacted):
    """Once compacted too, only what the collection has seen since the open still says what the row was made from."""
    view(db).upsert_many([doc("x", SECRET)])
    view(db).upsert_many([summary("s", FACT, ["x"])])
    if change == "delete":
        view(db).delete("s", scope=ANA)
    else:
        view(db).upsert_many([doc("s", "shopping list", v=2)])
    raw(db).vacuum()
    if compacted:
        raw(db)._store.drop_shadowed()  # noqa: SLF001
    rows = raw(db)._retired[compose_id(ANA, "s")]  # noqa: SLF001
    data = raw(db)._index.space.data  # noqa: SLF001
    assert data[rows].any()

    view(db).erase(["x"], scope=ANA)

    assert not data[rows].any()
    assert exists(db, ANA, "s") == (change == "rewrite")
    left = raw(db)._seen_ancestors.values()  # noqa: SLF001
    assert not any(compose_id(ANA, "x") in found for found in left)


@pytest.mark.parametrize("change", ["delete", "rewrite"])
def test_a_restored_backup_loses_what_was_derived_since(tmp_path, db, change):
    chain(db)
    db = reopen(db)
    db.close()
    shutil.copytree(db.path, tmp_path / "backup")
    live = Database(db.path)
    if change == "delete":
        view(live).delete("s", scope=ANA)
    else:
        view(live).upsert_many([doc("s", "unrelated", v=2)])
    view(live).erase(["x"], scope=ANA)

    restored = Database(tmp_path / "backup")
    restored.open_collection("m", erasures=raw(live).erasure_journal())

    for gone in ("x", "s", "t"):
        assert not exists(restored, ANA, gone)
    assert files_holding(restored, FACT) == []
    view(restored).upsert_many([doc("x", "a new x")])
    view(restored).upsert_many([summary("new", "made from the new x", ["x"])])
    again = reopen(restored)
    assert exists(again, ANA, "new")  # written after the erasure: not caught by it


def test_a_restore_keeps_an_earlier_record_that_shared_a_derived_id(tmp_path, db):
    view(db).upsert_many([doc("x", SECRET), doc("s", "innocent first life", v=2)])
    db.close()
    shutil.copytree(db.path, tmp_path / "backup")
    live = Database(db.path)
    view(live).upsert_many([summary("s", FACT, ["x"])])
    view(live).erase(["x"], scope=ANA)

    restored = Database(tmp_path / "backup")
    restored.open_collection("m", erasures=raw(live).erasure_journal())

    assert not exists(restored, ANA, "x")
    assert raw(restored).get(compose_id(ANA, "s")).text == "innocent first life"


@pytest.mark.parametrize(
    "where",
    [
        {"_derived_from": {"$contains": "x"}},
        {"_lineage": {"$gte": "a"}},
        {"_origin": "x"},
        {"$or": [{"tag": 1}, {"$not": {"_lineage.0": {"$exists": True}}}]},
    ],
)
def test_no_filter_can_test_what_a_record_was_made_from(db, where):
    view(db).upsert_many([doc("x", SECRET)])
    view(db).upsert_many([summary("s", FACT, ["x"])])
    with pytest.raises(SchemaError, match="cannot be filtered on"):
        view(db).search([1.0] * DIM, k=5, filter=where)
    with pytest.raises(SchemaError, match="cannot be filtered on"):
        view(db).search_many([[1.0] * DIM], k=5, filter=where)
    with pytest.raises(SchemaError, match="cannot be filtered on"):
        view(db).verify({"filter": where}, [1.0] * DIM)


def test_filter_diagnostics_do_not_name_the_ancestry_fields(db):
    view(db).upsert_many([doc("x", SECRET)])
    view(db).upsert_many([summary("s", FACT, ["x"])])
    result = view(db).search([1.0] * DIM, k=5, filter={"derived_from": "x"})
    assert "_derived_from" not in str(result.plan) and "_lineage" not in str(result.plan)
    assert "_derived_from" not in str(raw(db).search([1.0] * DIM, k=5, filter={"derived_from": 1}))


def test_a_source_that_changed_since_it_was_read_is_refused(db):
    view(db).upsert_many([doc("x", SECRET)])
    view(db).upsert_many([summary("s", FACT, ["x"])])
    read = view(db).get("s", scope=ANA).version
    view(db).upsert_many([doc("s", "rewritten by another writer", v=2)])

    with pytest.raises(ConflictError, match="read it again"):
        view(db).upsert_many([summary("t", "digest", [{"id": "s", "version": read}])])
    assert not exists(db, ANA, "t")


@pytest.mark.parametrize("late_first", [False, True])
def test_a_source_rewritten_by_the_batch_that_summarises_it_still_counts(db, late_first):
    view(db).upsert_many([doc("x", SECRET)])
    view(db).upsert_many([summary("s", FACT, ["x"])])
    read = view(db).get("s", scope=ANA).version
    late = summary("t", "a digest of the summary: 7-4-2-0-0", [{"id": "s", "version": read}])
    batch = [late, doc("s", "rewritten", v=2)]
    view(db).upsert_many(batch if late_first else batch[::-1])

    view(db).erase(["x"], scope=ANA)

    assert not exists(db, ANA, "t") and exists(db, ANA, "s")


def test_a_batch_passes_ancestry_on_in_any_order(db):
    view(db).upsert_many([doc("x", SECRET)])
    view(db).upsert_many(
        [
            summary("c", "third", ["b"]),
            summary("b", "second", ["a"]),
            summary("a", "first", ["x"]),
        ]
    )

    assert view(db).erase(["x"], scope=ANA)["derived_records_erased"] == 3


def test_a_rolling_summary_keeps_its_ancestry(db):
    view(db).upsert_many([doc("x", SECRET), doc("y", "another", v=2)])
    view(db).upsert_many([summary("roll", FACT, ["x"])])
    view(db).upsert_many([summary("roll", "the roll, extended with another", ["roll", "y"])])
    assert [d["id"] for d in view(db).get("roll", scope=ANA).provenance["derived_from"]] == ["y"]

    view(db).erase(["x"], scope=ANA)

    assert not exists(db, ANA, "roll") and exists(db, ANA, "y")


def test_erasing_a_copy_erases_the_copies_made_from_it(db):
    view(db).upsert_many([doc("x", SECRET)])
    view(db, ROOT).promote("x", from_scope=ANA, to_scope=TEAM)
    view(db, ROOT).promote("x", from_scope=TEAM, to_scope="org:o")

    view(db, ROOT).erase(["x"], scope=TEAM)

    assert exists(db, ANA, "x") and not exists(db, "org:o", "x")


def test_the_use_log_forgets_erased_records_after_a_restart(db):
    view(db).upsert_many([doc("x", SECRET)])
    view(db).upsert_many([summary("s", FACT, ["x"])])
    view(db).mark_used(["x", "s"], scope=ANA, session="one")
    db = reopen(db)

    view(db).erase(["x"], scope=ANA)

    for i in ("x", "s"):
        assert files_holding(db, compose_id(ANA, i).replace("\x1f", "\\u001f")) == []


def test_a_deleted_record_that_names_an_erased_id_does_not_block_verification(db):
    view(db).upsert_many([doc("x", SECRET), doc("summary-of-the-week", "first life", v=2)])
    view(db).upsert_many([summary("early", "digest", ["summary-of-the-week"])])
    view(db).delete("early", scope=ANA)
    raw(db)._store.flush()  # noqa: SLF001
    view(db).upsert_many([summary("summary-of-the-week", FACT, ["x"])])

    assert view(db).erase(["x"], scope=ANA)["verified"]


def test_a_snapshot_keeps_the_versions_that_used_nothing_erased(db):
    view(db).upsert_many([doc("x", SECRET), doc("s", "innocent first life", v=2)])
    with raw(db).snapshot() as before:
        view(db).upsert_many([summary("s", FACT, ["x"])])
        view(db).upsert_many([doc("s", "innocent now", v=3)])

        view(db).erase(["x"], scope=ANA)

        seen = texts_at(db, before)
        assert "innocent first life" in seen and FACT not in seen


# -- found by a second review: crashes, batches, and what a caller can make the engine hold ------


class Crash(OSError):
    pass


def crash_once(monkeypatch, name, *, armed=None):
    """Make ``LSMStore.<name>`` fail the first time it is called (once ``armed`` is non-empty, if given), as a
    crash there would."""
    real, hit = getattr(LSMStore, name), []

    def failing(self, *args, **kwargs):
        if not hit and (armed is None or armed):
            hit.append(True)
            raise Crash(name)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(LSMStore, name, failing)


def three_lives(db):
    """``early`` is made from the first life of ``s``; the second life of ``s`` is made from x."""
    view(db).upsert_many([doc("x", SECRET), doc("s", "first life", v=2)])
    view(db).upsert_many([summary("early", "digest of the first life", ["s"])])
    view(db).delete("s", scope=ANA)
    view(db).upsert_many([summary("s", FACT, ["x"])])


@pytest.mark.parametrize("at", ["finish_erase", "_write_manifest", "_purge"])
def test_a_crash_during_an_erasure_erases_no_more_than_the_erasure(db, monkeypatch, at):
    three_lives(db)
    committed, log_erase = [], LSMStore.log_erase  # crash only once the erasure is committed

    def logged(self, ids, seq):
        log_erase(self, ids, seq)
        committed.append(True)

    monkeypatch.setattr(LSMStore, "log_erase", logged)
    crash_once(monkeypatch, at, armed=committed)
    with pytest.raises(Crash):
        view(db).erase(["x"], scope=ANA)

    db = reopen(db)

    assert exists(db, ANA, "early")
    assert not exists(db, ANA, "x") and not exists(db, ANA, "s")
    assert files_holding(db, FACT) == [] and files_holding(db, SECRET) == []
    assert len(raw(db).erasure_journal()) == 1  # what was asked for, not what it reached


@pytest.mark.parametrize("at", ["_write_manifest", "_journal_append", "_purge"])
def test_a_crash_during_a_restore_still_erases_on_the_next_try(tmp_path, db, monkeypatch, at):
    chain(db)
    db.close()
    shutil.copytree(db.path, tmp_path / "backup")
    live = Database(db.path)
    view(live).erase(["x"], scope=ANA)
    journal = raw(live).erasure_journal()
    crash_once(monkeypatch, at)
    with pytest.raises(Crash):
        Database(tmp_path / "backup").open_collection("m", erasures=journal)

    restored = Database(tmp_path / "backup")
    restored.open_collection("m", erasures=journal)

    for gone in ("x", "s", "t"):
        assert not exists(restored, ANA, gone)
    assert files_holding(restored, SECRET) == []
    view(restored).upsert_many([doc("x", "a new x")])
    view(restored).upsert_many([summary("new", "made from the new x", ["x"])])
    assert exists(reopen(restored), ANA, "new")


def test_a_batch_that_writes_a_source_twice_is_refused(db):
    view(db).upsert_many([doc("x", SECRET), doc("t", "stored", v=2)])
    with pytest.raises(SchemaError, match="twice"):
        view(db).upsert_many(
            [summary("t", FACT, ["x"]), summary("t", FACT + " more", [{"id": "t", "version": NEW}])]
        )
    assert raw(db).get(compose_id(ANA, "t")).text == "stored"


def test_records_of_a_batch_cannot_be_made_from_each_other_in_a_circle(db):
    with pytest.raises(SchemaError, match="circle"):
        view(db).upsert_many([summary("a", "one", ["b"]), summary("b", "two", ["a"])])
    assert not exists(db, ANA, "a")


def test_a_batch_cannot_build_unbounded_ancestry(db, monkeypatch):
    monkeypatch.setattr("annex.authority.MAX_LINEAGE", 5)
    view(db).upsert_many([doc("x", SECRET)])
    chain_of = [summary(f"c{i}", "step", [f"c{i - 1}" if i else "x"]) for i in range(8)]
    with pytest.raises(SchemaError, match="too many records") as refused:
        view(db).upsert_many(chain_of[::-1])
    assert not any(
        n in str(refused.value) for n in ("6 records", "of 6")
    )  # no count of unreadable ids
    monkeypatch.setattr("annex.authority.MAX_BATCH_LINEAGE", 12)
    with pytest.raises(SchemaError, match="too much ancestry"):
        view(db).upsert_many(chain_of[:5])
    view(db).upsert_many(chain_of[:4])


def test_a_damaged_use_log_does_not_stop_the_collection_opening(db):
    view(db).upsert_many([doc("x", SECRET), doc("y", "other", v=2)])
    view(db).mark_used(["y"], scope=ANA, session="one")
    view(db).erase(["x"], scope=ANA)
    db.close()
    log = db.path / "m" / "activation.log"
    log.write_bytes(b"not a line of the log\n")

    assert exists(Database(db.path), ANA, "y")


def test_a_restore_follows_ancestry_in_an_unscoped_collection_too(tmp_path):
    db = Database(tmp_path / "db")
    db.create_collection("m", dim=DIM, index="flat", metric="l2")
    view(db, ROOT).upsert_many([doc("x", SECRET)])
    view(db, ROOT).upsert_many([summary("s", FACT, ["x"])])
    db.close()
    shutil.copytree(db.path, tmp_path / "backup")
    live = Database(db.path)
    view(live, ROOT).erase(["x"], scope=ANA)

    restored = Database(tmp_path / "backup")
    restored.open_collection("m", erasures=raw(live).erasure_journal())

    assert not exists(restored, ANA, "s")


def test_a_snapshot_keeps_the_history_of_a_derived_record_that_used_nothing_erased(db):
    view(db).upsert_many([doc("x", SECRET), doc("s", "innocent first life", v=2)])
    with raw(db).snapshot() as before:
        view(db).upsert_many([summary("s", FACT, ["x"])])

        view(db).erase(["x"], scope=ANA)

        seen = texts_at(db, before)
        assert "innocent first life" in seen and FACT not in seen
