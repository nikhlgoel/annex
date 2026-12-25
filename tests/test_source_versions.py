"""A record is tied to exactly the versions its writer names.

``derived_from`` makes erasing a source erase what was made from it, so whoever decides what a record was made from decides
who can destroy it, and whether it goes with its real source. That is its writer alone. Each source is one exact version:
the number that was read, or ``new`` for a record that the same request writes. The engine never works out which version
was meant: whatever it could go by (who wrote last, what was stored before) is something another principal can change.

``test_ancestry_model.py`` checks the rule over every short history of a shared note and over random ones.
"""

from __future__ import annotations

import pytest

from annex import Database
from annex.authority import NEW, Authority, Principal, compose_id, hash_key, open_scoped
from annex.errors import AuthorizationError, ConflictError, NotFoundError, SchemaError
from annex.mcp import McpServer

DIM = 4
TEAM, ALICES, BOBS, MALLORYS = "team:t", "user:alice", "user:bob", "user:mallory"
ALL = ("observed", "told", "inferred", "summarised")
ALICE = Principal("alice", write=(ALICES, TEAM), read=(ALICES, TEAM), promote=(TEAM,), sources=ALL)
BOB = Principal("bob", write=(BOBS, TEAM), read=(BOBS, TEAM), sources=ALL)
MALLORY = Principal("mallory", write=(MALLORYS, TEAM), read=(MALLORYS, TEAM), sources=ALL)
EXPELLED = Principal("mallory", write=(MALLORYS,), read=(MALLORYS,), sources=ALL)
CURATOR = Principal("curator", read=("*",), promote=("*",), sources=ALL)
ROOT = Principal("root", admin=True, write=("*",), sources=ALL)


@pytest.fixture
def db(tmp_path):
    d = Database(tmp_path / "db")
    d.create_collection("m", dim=DIM, index="flat", metric="l2", scoped=True)
    yield d
    d.close()


def view(db, principal):
    return open_scoped(db, "m", principal)


def record(i, scope, source="observed", **extra):
    if extra.get("derived_from"):
        source = "summarised"
    return {"id": i, "scope": scope, "text": i, "source": source, "vector": [1.0, 0, 0, 0], **extra}


def put(db, principal, i, scope, source="observed", **extra):
    view(db, principal).upsert_many([record(i, scope, source, **extra)])


def exists(db, scope, i):
    return db.open_collection("m").get(compose_id(scope, i)) is not None


def read(db, principal, i, scope=TEAM):
    """What a client that has just read a record says it derives from."""
    return {"id": i, "scope": scope, "version": view(db, principal).get(i, scope=scope).version}


def new(i, scope=TEAM):
    return {"id": i, "scope": scope, "version": NEW}


def steer(db):
    """Mallory rewrites the shared note as made from a record of her own."""
    put(db, MALLORY, "bait", MALLORYS)
    put(db, MALLORY, "note", TEAM, derived_from=[read(db, MALLORY, "bait", MALLORYS)])


@pytest.fixture
def steered(db):
    """... and puts the note back as it was: only its history now names her record."""
    put(db, ALICE, "note", TEAM)
    steer(db)
    put(db, MALLORY, "note", TEAM)
    return db


# -- one exact version -----------------------------------------------------------------------------


def test_a_rewritten_note_cannot_tie_a_later_summary_to_the_rewriter(steered):
    put(steered, ALICE, "s", ALICES, derived_from=[read(steered, ALICE, "note")])

    receipt = view(steered, EXPELLED).erase(["bait"], scope=MALLORYS)

    assert exists(steered, ALICES, "s") and exists(steered, TEAM, "note")
    assert receipt["derived_records_erased"] == 0


def test_a_note_rewritten_after_it_was_read_is_a_conflict(db):
    put(db, ALICE, "note", TEAM)
    seen = read(db, ALICE, "note")
    steer(db)  # her version is the current one when alice writes
    with pytest.raises(ConflictError, match="read it again"):
        put(db, ALICE, "s", ALICES, derived_from=[seen])
    view(db, MALLORY).delete("note", scope=TEAM)
    with pytest.raises(NotFoundError):
        put(db, ALICE, "s", ALICES, derived_from=[seen])
    assert not exists(db, ALICES, "s")


@pytest.mark.parametrize("source", ["note", {"id": "note"}, {"id": "note", "scope": TEAM}])
@pytest.mark.parametrize("who", [ALICE, ROOT])
def test_a_source_without_a_version_is_refused_whoever_wrote_it(db, who, source):
    """Also for one's own record and in the batch that writes it: the refusal names both ways to say which is meant."""
    put(db, who, "note", TEAM)
    for batch in (
        [record("s", TEAM, derived_from=[source])],
        [record("s", TEAM, derived_from=[source]), record("note", TEAM)],
    ):
        with pytest.raises(SchemaError, match="the 'version' that was read .* or 'new'"):
            view(db, who).upsert_many(batch)
    assert not exists(db, TEAM, "s")


def test_the_refusal_says_nothing_about_what_is_stored(db):
    put(db, MALLORY, "bait", MALLORYS)
    put(db, MALLORY, "a", TEAM, derived_from=[read(db, MALLORY, "bait", MALLORYS)])
    put(db, MALLORY, "b", TEAM)
    said = set()
    for i in ("a", "b", "c"):  # c does not exist
        with pytest.raises(SchemaError) as refused:
            put(db, ALICE, "s", ALICES, derived_from=[{"id": i, "scope": TEAM}])
        said.add(str(refused.value).replace(repr(i), "ID"))
        with pytest.raises(AuthorizationError):
            put(db, ALICE, "s", ALICES, derived_from=[{"id": i, "scope": MALLORYS}])
    assert len(said) == 1


@pytest.mark.parametrize("version", [None, "1", "newest", True, 1.0, [1]])
def test_a_version_is_an_integer_or_new(db, version):
    put(db, ALICE, "note", TEAM)
    with pytest.raises(SchemaError):
        put(
            db, ALICE, "s", ALICES, derived_from=[{"id": "note", "scope": TEAM, "version": version}]
        )


@pytest.mark.parametrize("rewritten_by_mallory", [False, True])
def test_a_restart_makes_no_difference(db, rewritten_by_mallory):
    """What an id held before the restart is not remembered, so nothing may depend on it: alice read bob's summary of
    x, and a rewrite plus a restart used to leave her record without its real source."""
    put(db, BOB, "x", BOBS)
    put(db, BOB, "note", TEAM, derived_from=[read(db, BOB, "x", BOBS)])
    seen = read(db, ALICE, "note")
    if rewritten_by_mallory:
        put(db, MALLORY, "note", TEAM)
    db.close()
    again = Database(db.path)
    try:
        if rewritten_by_mallory:
            with pytest.raises(ConflictError):
                put(again, ALICE, "s", ALICES, derived_from=[seen])
        else:
            put(again, ALICE, "s", ALICES, derived_from=[seen])
        view(again, BOB).erase(["x"], scope=BOBS)
        assert not exists(again, ALICES, "s")
    finally:
        again.close()


def test_a_correction_names_versions_too(steered):
    put(steered, ALICE, "old", TEAM, "summarised")
    fix = {"id": "new", "vector": [0, 1.0, 0, 0], "text": "again", "source": "summarised"}
    alice = view(steered, ALICE)
    with pytest.raises(SchemaError, match="which version of 'note'"):
        alice.supersede("old", {**fix, "derived_from": ["note"]}, old_scope=TEAM)
    with pytest.raises(SchemaError, match="does not write 'note'"):
        alice.supersede("old", {**fix, "derived_from": [new("note")]}, old_scope=TEAM)
    alice.supersede("old", {**fix, "derived_from": [read(steered, ALICE, "note")]}, old_scope=TEAM)
    view(steered, EXPELLED).erase(["bait"], scope=MALLORYS)
    assert exists(steered, TEAM, "new")


def test_a_promoted_copy_is_a_record_like_any_other(db):
    """Alice's own copy of her own summary, and a curator's copy of mallory's: each has exactly the ancestry it was
    copied with, and is named by its version."""
    put(db, ALICE, "x", ALICES)
    put(db, ALICE, "n", ALICES, derived_from=[read(db, ALICE, "x", ALICES)])
    view(db, ALICE).promote("n", from_scope=ALICES, to_scope=TEAM)
    put(db, ALICE, "s", ALICES, derived_from=[read(db, ALICE, "n")])
    steer(db)
    put(db, MALLORY, "m", MALLORYS, derived_from=[read(db, MALLORY, "bait", MALLORYS)])
    view(db, CURATOR).promote("m", from_scope=MALLORYS, to_scope=TEAM)
    put(db, ALICE, "t", ALICES, derived_from=[read(db, ALICE, "m")])

    view(db, ALICE).erase(["x"], scope=ALICES)
    assert not exists(db, ALICES, "s") and exists(db, ALICES, "t")
    view(db, MALLORY).erase(["bait"], scope=MALLORYS)
    assert not exists(db, ALICES, "t")


def test_what_was_really_made_from_a_record_still_goes_with_it(db):
    """The other side: a summary of the version that was made from the record is made from the record."""
    steer(db)
    put(db, ALICE, "s", ALICES, derived_from=[read(db, ALICE, "note")])
    put(db, ALICE, "ss", ALICES, derived_from=[read(db, ALICE, "s", ALICES)])

    receipt = view(db, MALLORY).erase(["bait"], scope=MALLORYS)

    assert not any((exists(db, TEAM, "note"), exists(db, ALICES, "s"), exists(db, ALICES, "ss")))
    assert receipt["derived_records_erased"] == 3


# -- a source that the same request writes ---------------------------------------------------------


@pytest.mark.parametrize("before", ["steered", "deleted", "erased", "hers", "her copy"])
@pytest.mark.parametrize("source_first", [False, True])
def test_new_is_the_record_the_request_writes_whatever_the_id_held(db, before, source_first):
    put(db, ALICE, "x", ALICES)
    put(db, ALICE, "y", ALICES)
    if before == "her copy":
        put(db, ALICE, "note", ALICES, derived_from=[read(db, ALICE, "y", ALICES)])
        view(db, ALICE).promote("note", from_scope=ALICES, to_scope=TEAM)
    elif before == "hers":
        put(db, ALICE, "note", TEAM, derived_from=[read(db, ALICE, "y", ALICES)])
    else:
        steer(db)
        if before == "deleted":
            view(db, MALLORY).delete("note", scope=TEAM)
        elif before == "erased":
            view(db, MALLORY).erase(["note"], scope=TEAM)
    batch = [
        record("note", TEAM, derived_from=[read(db, ALICE, "x", ALICES)]),
        record("s", ALICES, derived_from=[new("note")]),
    ]
    view(db, ALICE).upsert_many(batch if source_first else batch[::-1])

    if before in ("steered", "deleted", "erased"):
        view(db, EXPELLED).erase(["bait"], scope=MALLORYS)
    view(db, ALICE).erase(["y"], scope=ALICES)
    assert exists(db, TEAM, "note") and exists(db, ALICES, "s")
    assert view(db, ALICE).erase(["x"], scope=ALICES)["derived_records_erased"] == 2
    assert not exists(db, TEAM, "note") and not exists(db, ALICES, "s")


@pytest.mark.parametrize("copied", ["x", "her summary of x"])
@pytest.mark.parametrize("named", ["as read", "as new"])
def test_a_request_that_replaces_ones_own_copy_says_which_it_summarises(db, copied, named):
    """Alice copied her record to the team. One request rewrites the copy and stores a summary: of the copy she read,
    which goes with x, or of the rewrite, which was made from nothing."""
    put(db, ALICE, "x", ALICES)
    put(db, ALICE, "n", ALICES, derived_from=[read(db, ALICE, "x", ALICES)])
    i = "x" if copied == "x" else "n"
    view(db, ALICE).promote(i, from_scope=ALICES, to_scope=TEAM)
    source = read(db, ALICE, i) if named == "as read" else new(i)
    view(db, ALICE).upsert_many([record(i, TEAM), record("s", ALICES, derived_from=[source])])

    view(db, ALICE).erase(["x"], scope=ALICES)

    assert exists(db, TEAM, i) and exists(db, ALICES, "s") == (named == "as new")


def test_a_number_is_the_stored_record_even_if_the_request_replaces_it(db):
    """So a note can be rewritten from a summary of its old version in one step."""
    steer(db)
    put(db, ALICE, "x", ALICES)
    view(db, ALICE).upsert_many(
        [
            record("s", ALICES, derived_from=[read(db, ALICE, "note")]),
            record("note", TEAM, derived_from=[new("s", ALICES), read(db, ALICE, "x", ALICES)]),
        ]
    )
    view(db, ALICE).erase(["x"], scope=ALICES)
    assert exists(db, ALICES, "s") and not exists(db, TEAM, "note")
    view(db, MALLORY).erase(["bait"], scope=MALLORYS)
    assert not exists(db, ALICES, "s"), "the version read was made from the bait"


def test_new_must_be_written_exactly_once_and_not_be_the_record_itself(db):
    put(db, ALICE, "note", TEAM)
    for batch, why in (
        ([record("s", TEAM, derived_from=[new("note")])], "does not write 'note'"),
        ([record("s", TEAM, derived_from=[new("s")])], "circle"),
        (
            [record("a", TEAM), record("a", TEAM), record("s", TEAM, derived_from=[new("a")])],
            "twice",
        ),
        (
            [record("s", TEAM, derived_from=[new("note"), read(db, ALICE, "note")])],
            "at two versions",
        ),
    ):
        with pytest.raises(SchemaError, match=why):
            view(db, ALICE).upsert_many(batch)
    assert not exists(db, TEAM, "s") and not exists(db, TEAM, "a")


def test_a_long_chain_in_one_batch_needs_no_deep_recursion(db):
    chain = [record("c0", ALICES)]
    chain += [
        record(f"c{i}", ALICES, derived_from=[new(f"c{i - 1}", ALICES)]) for i in range(1, 400)
    ]
    view(db, ALICE).upsert_many(chain[::-1])
    assert view(db, ALICE).erase(["c0"], scope=ALICES)["derived_records_erased"] == 399


# -- what a reader is told about a record's sources ------------------------------------------------


def hidden(db, principal, i="note", scope=TEAM):
    return view(db, principal).get(i, scope=scope).provenance["hidden_sources"]


def test_a_hit_says_that_it_was_made_from_something_in_a_scope_it_does_not_name(db):
    """If the rewritten note is left in place, a summary of it is made from it and goes with the rewriter's record."""
    put(db, ALICE, "note", TEAM)
    assert hidden(db, ALICE) is False
    steer(db)
    hit = view(db, ALICE).get("note", scope=TEAM)
    assert hit.provenance["hidden_sources"] is True and hit.provenance["derived_from"] == []
    assert "bait" not in str(hit.provenance) and MALLORYS not in str(hit.provenance)
    assert hidden(db, BOB) is True
    # whoever may read the scope is given the name instead
    for reader in (MALLORY, ROOT):
        assert view(db, reader).get("note", scope=TEAM).provenance["derived_from"]
        assert hidden(db, reader) is False

    # however far back, also for a reader of every scope
    put(db, MALLORY, "far", TEAM, derived_from=[read(db, MALLORY, "note")])
    assert view(db, ROOT).get("far", scope=TEAM).provenance["derived_from"] == [
        {"id": "note", "scope": TEAM}
    ]
    assert hidden(db, ROOT, "far") is hidden(db, ALICE, "far") is True

    # and it is gone with what it speaks of
    put(db, MALLORY, "note", TEAM)
    assert hidden(db, ALICE) is False


def test_a_copy_names_the_scope_it_was_copied_from(db):
    put(db, MALLORY, "own", MALLORYS)
    view(db, CURATOR).promote("own", from_scope=MALLORYS, to_scope=TEAM)
    seen = view(db, ALICE).get("own", scope=TEAM).provenance
    assert seen["promoted_from"] == MALLORYS and seen["hidden_sources"] is False
    view(db, CURATOR).promote("own", from_scope=TEAM, to_scope="org")
    seen = view(db, CURATOR).get("own", scope="org").provenance
    assert seen["promoted_from"] == TEAM and seen["hidden_sources"] is True


@pytest.mark.parametrize("change", ["nothing", "delete", "rewrite"])
def test_the_flag_says_the_same_whatever_becomes_of_the_records_in_between(db, change):
    """It is about the version that was read. While it is false, the scopes in the provenance are all there are: here
    b, mid and low are all in the team's, so whoever may erase there can take the note away, and the hit says so."""
    put(db, MALLORY, "b", TEAM)
    put(db, MALLORY, "mid", TEAM, derived_from=[read(db, MALLORY, "b")])
    put(db, MALLORY, "low", TEAM, derived_from=[read(db, MALLORY, "mid")])
    put(db, MALLORY, "note", TEAM, derived_from=[read(db, MALLORY, "low")])
    before = view(db, ALICE).get("note", scope=TEAM).provenance
    assert before["derived_from"] == [{"id": "low", "scope": TEAM}]
    assert before["hidden_sources"] is False
    for i in ("mid", "low"):
        if change == "delete":
            view(db, MALLORY).delete(i, scope=TEAM)
        elif change == "rewrite":
            put(db, MALLORY, i, TEAM)
    assert view(db, ALICE).get("note", scope=TEAM).provenance == before


def test_a_summary_extended_in_place_counts_its_earlier_sources(db):
    put(db, ALICE, "a", ALICES)
    put(db, ALICE, "b", TEAM)
    put(db, ALICE, "roll", TEAM, derived_from=[read(db, ALICE, "a", ALICES)])
    assert hidden(db, ALICE, "roll") is False
    put(db, ALICE, "roll", TEAM, derived_from=[read(db, ALICE, "roll"), read(db, ALICE, "b")])
    seen = view(db, ALICE).get("roll", scope=TEAM).provenance
    assert seen["derived_from"] == [{"id": "b", "scope": TEAM}], "a is not named any more"
    assert seen["hidden_sources"] is True


def test_a_hit_is_described_from_the_record_alone(db, monkeypatch):
    """A tenant may give every record of a shared scope a thousand ancestors. Looking each of them up made a search of
    200 such records several times slower for every reader."""
    put(db, MALLORY, "r0", TEAM)
    for i in range(1, 30):
        above = [read(db, MALLORY, f"r{j}") for j in range(max(0, i - 10), i)]
        put(db, MALLORY, f"r{i}", TEAM, derived_from=above)
    alice = view(db, ALICE)
    raw = alice.collection.search([1.0, 0, 0, 0], k=30).hits
    monkeypatch.setattr(alice, "collection", None)
    hits = [alice._hit(h) for h in raw]  # noqa: SLF001
    assert len(hits) == 30 and not any(h.provenance["hidden_sources"] for h in hits)


# -- the same attack through the two servers -------------------------------------------------------


def mcp(db, principal):
    server = McpServer(db, principal)
    hello = {"protocolVersion": "2025-06-18"}
    server.handle({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": hello})

    def call(name, **args):
        params = {"name": name, "arguments": {"collection": "m", **args}}
        request = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": params}
        return server.handle(request)["result"]

    return call


def test_the_attack_fails_over_mcp(steered):
    alice = mcp(steered, ALICE)
    write = {
        "id": "s",
        "scope": ALICES,
        "text": "summary",
        "vector": [0, 1.0, 0, 0],
        "source": "summarised",
    }
    for source in ({"id": "note", "scope": TEAM}, new("note")):
        refused = alice("memory_write", **write, derived_from=[source])
        assert refused["isError"] and "version" in refused["structuredContent"]["message"]

    seen = alice("memory_get", id="note", scope=TEAM)["structuredContent"]["record"]
    assert seen["provenance"]["hidden_sources"] is False
    source = {"id": "note", "scope": TEAM, "version": seen["version"]}
    done = alice("memory_write", **write, derived_from=[source])
    assert not done["isError"], done
    view(steered, EXPELLED).erase(["bait"], scope=MALLORYS)
    assert alice("memory_get", id="s", scope=ALICES)["structuredContent"]["found"]


def test_the_attack_fails_over_http(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from annex.server.app import create_app

    monkeypatch.delenv("ANNEX_API_KEY", raising=False)
    monkeypatch.delenv("ANNEX_PRINCIPALS", raising=False)
    db = Database(tmp_path / "srv")
    db.create_collection("m", dim=DIM, index="flat", metric="l2", scoped=True)
    who = Authority([(p, hash_key(f"key-{p.id}")) for p in (ALICE, MALLORY)])
    with TestClient(
        create_app(db, authority=who), base_url="http://localhost", client=("127.0.0.1", 50000)
    ) as c:

        def post(principal, path, body):
            key = {"Authorization": f"Bearer key-{principal.id}"}
            return c.post(f"/v1/collections/m/{path}", json=body, headers=key)

        def write(principal, *records):
            return post(principal, "documents", {"documents": list(records)}).status_code

        def note(principal):
            body = {"vector": [1.0, 0, 0, 0], "scopes": [TEAM]}
            (hit,) = post(principal, "search", body).json()["hits"]
            return hit["provenance"]["hidden_sources"], hit["version"]

        assert write(ALICE, record("note", TEAM)) == 200
        bait = [
            record("bait", MALLORYS),
            record("note", TEAM, derived_from=[new("bait", MALLORYS)]),
        ]
        assert write(MALLORY, *bait) == 200
        flag, stale = note(ALICE)
        assert flag is True
        assert write(MALLORY, record("note", TEAM)) == 200

        source = {"id": "note", "scope": TEAM}
        for version, status in (({}, 400), ({"version": "1"}, 400), ({"version": stale}, 409)):
            tied = record("s", ALICES, derived_from=[{**source, **version}])
            assert write(ALICE, tied) == status
        flag, seen = note(ALICE)
        assert flag is False
        assert write(ALICE, record("s", ALICES, derived_from=[{**source, "version": seen}])) == 200

        gone = post(MALLORY, "erase", {"ids": ["bait"], "scope": MALLORYS})
        assert gone.status_code == 200 and gone.json()["derived_records_erased"] == 0
        assert exists(db, ALICES, "s")
    db.close()


def test_a_promotion_by_version_copies_only_what_was_read(db):
    put(db, ALICE, "note", TEAM)
    seen = view(db, CURATOR).get("note", scope=TEAM).version
    view(db, MALLORY).upsert_many([record("note", TEAM, text="swapped")])
    with pytest.raises(ConflictError, match="version"):
        view(db, CURATOR).promote("note", from_scope=TEAM, to_scope="org", version=seen)
    assert view(db, CURATOR).get("note", scope="org") is None
    now = view(db, CURATOR).get("note", scope=TEAM).version
    assert (
        view(db, CURATOR).promote("note", from_scope=TEAM, to_scope="org", version=now).id == "note"
    )


@pytest.mark.parametrize("bad", [0, -1, True, "1", 1.0])
def test_a_promotion_version_must_be_a_positive_integer(db, bad):
    put(db, ALICE, "note", TEAM)
    with pytest.raises(SchemaError, match="version"):
        view(db, CURATOR).promote("note", from_scope=TEAM, to_scope="org", version=bad)


def test_the_mcp_promotion_takes_the_version(db):
    put(db, ALICE, "note", TEAM)
    call = mcp(db, CURATOR)
    reply = call("memory_promote", id="note", from_scope=TEAM, to_scope="org", version=9)
    assert "version" in str(reply) and view(db, CURATOR).get("note", scope="org") is None
    seen = view(db, CURATOR).get("note", scope=TEAM).version
    call("memory_promote", id="note", from_scope=TEAM, to_scope="org", version=seen)
    assert view(db, CURATOR).get("note", scope="org") is not None


def test_hidden_sources_is_the_same_as_testing_every_ancestor():
    import random

    from annex.authority import _beyond

    rng = random.Random(0)
    scopes = ["a", "a0", "b", "user:x", "user:x2", "team:t"]
    for _ in range(3000):
        lineage = sorted(
            {
                compose_id(rng.choice(scopes), str(rng.randrange(30)))
                for _ in range(rng.randrange(9))
            }
        )
        meta = {"_lineage": lineage}
        if rng.random() < 0.3:
            meta["_origin"] = compose_id(rng.choice(scopes), "o")
        shown = set(rng.sample(scopes, rng.randrange(len(scopes) + 1)))
        every = lineage + ([meta["_origin"]] if "_origin" in meta else [])
        assert _beyond(shown, meta) == any(i.split("\x1f")[0] not in shown for i in every), (
            shown,
            meta,
        )
