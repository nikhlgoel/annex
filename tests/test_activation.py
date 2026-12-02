"""R25: activation is a prior, never a deletion.

The formula is checked against hand-computed values, weight 0 against the plain search bit for bit,
and the scope rule against a second tenant that marks hundreds of uses and must not move the first
tenant's ranking by a single bit. Persistence and erasure are checked on the log file itself.
"""

from __future__ import annotations

import json
import math
import struct

import numpy as np
import pytest

from annex import Database
from annex import activation as act
from annex.authority import Authority, Principal, ScopedCollection, hash_key
from annex.errors import AuthorizationError, CorruptionError, NotFoundError, SchemaError

DIM = 8
T0 = 1_800_000_000_000_000  # microseconds
SEC = 1_000_000

ALICE = Principal("alice", write=("user:alice",), read=("user:alice", "shared"))
BOB = Principal("bob", write=("user:bob",), read=("user:bob", "shared"))
CURATOR = Principal("curator", write=("shared",), read=("shared",), promote=("shared",))
ADMIN = Principal("root", admin=True)


class Clock:
    def __init__(self, monkeypatch):
        self.now = T0
        monkeypatch.setattr(act, "_now_us", lambda: self.now)


@pytest.fixture
def clock(monkeypatch):
    return Clock(monkeypatch)


@pytest.fixture
def db(tmp_path):
    d = Database(tmp_path / "db")
    d.create_collection("m", dim=DIM, index="flat", metric="cosine", scoped=True)
    return d


def vec(seed, jitter=0.0):
    v = np.random.default_rng(seed).normal(size=DIM)
    if jitter:
        v = v + np.random.default_rng(seed + 10_000).normal(size=DIM) * jitter
    return v.astype(np.float32)


def view(db, principal=ALICE):
    return ScopedCollection(db.open_collection("m"), principal)


def fill(v, n=30, scope="shared"):
    """n records around one direction, so they all compete for the same queries."""
    ScopedCollection(v.collection, CURATOR).upsert_many(
        {"id": f"r{i}", "vector": vec(0, 0.05 * (i + 1)), "scope": scope, "text": f"record {i}"}
        for i in range(n)
    )


def log_path(db):
    return db.open_collection("m").dir / act.LOG_FILE


def bits(hits):
    return [(h.id, struct.pack("<d", float(h.score))) for h in hits]


# ------------------------------------------------------------------ 1. formula
def test_base_level_matches_hand_computed_values():
    now = T0
    one = [now - 100 * SEC]
    assert act.base_level(one, now) == pytest.approx(math.log(100**-0.5))  # ln 0.1
    two = [now - 100 * SEC, now - 400 * SEC]
    assert act.base_level(two, now) == pytest.approx(math.log(0.1 + 0.05))
    three = [now - 100 * SEC, now - 400 * SEC, now - 10_000 * SEC]
    assert act.base_level(three, now) == pytest.approx(math.log(0.1 + 0.05 + 0.01))
    assert act.base_level([], now) is None
    # shares of need over a pool: exp(B) normalised over the records that have uses
    shares = act.pool_shares(
        {"a": math.log(0.1), "b": math.log(0.06), "c": None, "d": math.log(0.02)}
    )
    assert shares["c"] is None
    assert shares["a"] == pytest.approx(0.1 / 0.18) and shares["b"] == pytest.approx(0.06 / 0.18)
    assert shares["d"] == pytest.approx(0.02 / 0.18)
    assert act.pool_shares({"a": -900.0, "b": -901.0})["a"] == pytest.approx(1 / (1 + math.exp(-1)))
    assert act.pool_shares({"a": 5.0}) == {"a": 1.0}
    assert act.pool_shares({"a": None, "b": None}) == {"a": None, "b": None}
    assert act.pool_shares({}) == {}


def test_ages_under_a_second_are_floored_to_one_second():
    now = T0
    assert act.base_level([now], now) == 0.0  # age 0 -> 1 s -> ln 1
    assert act.base_level([now - SEC // 2], now) == 0.0
    assert act.base_level([now + 5 * SEC], now) == 0.0  # a use "in the future": same floor
    assert act.base_level([now - 4 * SEC], now) == pytest.approx(math.log(0.5))


def mark_at(clock, v, rid, age_s, session):
    clock.now = T0 - int(age_s * SEC)
    assert v.mark_used([rid], session=session, scope="shared") == 1


def test_the_library_applies_the_formula_to_recorded_uses(db, clock):
    """Three pool records with uses of known ages: the priors are the hand-computed shares."""
    v = view(db)
    fill(v, 4)  # r3 is never used
    mark_at(clock, v, "r0", 100, "s1")  # sum 100**-0.5 = 0.1
    mark_at(clock, v, "r1", 400, "s2")
    mark_at(clock, v, "r1", 10_000, "s3")  # 0.05 + 0.01
    mark_at(clock, v, "r2", 2500, "s4")  # 0.02
    clock.now = T0
    res = v.search(vec(0), k=4, scopes=["shared"], prior_weight=0.5)
    by_id = {h.id: h for h in res.hits}
    assert by_id["r0"].prior == pytest.approx(0.1 / 0.18, abs=1e-12)
    assert by_id["r1"].prior == pytest.approx(0.06 / 0.18, abs=1e-12)
    assert by_id["r2"].prior == pytest.approx(0.02 / 0.18, abs=1e-12)
    assert by_id["r3"].prior is None
    assert sum(h.prior for h in res.hits if h.prior is not None) == pytest.approx(1.0, abs=1e-12)
    for h in res.hits:
        assert h.score == pytest.approx(h.similarity + 0.5 * (h.prior or 0.0))


def test_a_lone_used_record_has_prior_one_and_none_used_ranks_as_plain_search(db, clock):
    v = view(db)
    fill(v, 20)
    plain = v.search(vec(0), k=5, scopes=["shared"])
    none_used = v.search(vec(0), k=5, scopes=["shared"], prior_weight=1.0)
    assert [h.id for h in none_used.hits] == [h.id for h in plain.hits]
    assert all(h.prior is None for h in none_used.hits)
    mark_at(clock, v, "r7", 3600, "s1")
    clock.now = T0
    res = v.search(vec(0), k=5, scopes=["shared"], prior_weight=1.0)
    assert [h.prior for h in res.hits if h.id == "r7"] == [1.0]


def test_the_prior_is_scale_free_in_time(tmp_path, clock):
    """Multiplying every use age by c changes no prior and no ranking."""
    ages = {"r0": [90, 400], "r1": [200], "r2": [1500, 9000, 30_000], "r5": [60], "r8": [7200]}

    def run(c):
        d = Database(tmp_path / f"db{c}")
        d.create_collection("m", dim=DIM, index="flat", metric="cosine", scoped=True)
        v = view(d)
        fill(v, 12)
        n = 0
        for rid, rid_ages in ages.items():
            for a in rid_ages:
                n += 1
                mark_at(clock, v, rid, a * c, f"s{n}")
        clock.now = T0
        out = []
        for q in range(5):
            res = v.search(vec(0, 0.2 + 0.1 * q), k=8, scopes=["shared"], prior_weight=1.0)
            out.append([(h.id, h.prior, h.score) for h in res.hits])
        d.close()
        return out

    base = run(1)
    assert any(p is not None for hits in base for _, p, _ in hits)
    for c in (60, 3600, 86400):
        other = run(c)
        for hits_a, hits_b in zip(base, other, strict=True):
            assert [i for i, _, _ in hits_a] == [i for i, _, _ in hits_b]  # same ranking
            for (_, pa, sa), (_, pb, sb) in zip(hits_a, hits_b, strict=True):
                assert (pa is None) == (pb is None)
                if pa is not None:
                    assert pb == pytest.approx(pa, abs=1e-12)
                    assert sb == pytest.approx(sa, abs=1e-12)


def test_only_the_64_most_recent_uses_are_kept(db, clock):
    v = view(db)
    fill(v, 2)
    for n in range(80):
        clock.now = T0 + n * 10 * SEC
        v.mark_used(["r0"], session=f"s{n}", scope="shared")
    eid = "shared\x1fr0"
    kept = act.log_for(v.collection).uses_of("alice", eid)
    assert len(kept) == act.MAX_USES == 64
    assert [s for _, s in kept] == [f"s{n}" for n in range(16, 80)]


def test_a_record_counts_once_per_session(db, clock):
    v = view(db)
    fill(v, 3)
    assert (
        v.mark_used(["r0", "r1", "r0"], session="s1", scope="shared") == 2
    )  # duplicates inside a call
    clock.now += 60 * SEC
    assert v.mark_used(["r0"], session="s1", scope="shared") == 0  # same session again
    assert v.mark_used(["r0", "r2"], session="s2", scope="shared") == 2
    log = act.log_for(v.collection)
    assert len(log.uses_of("alice", "shared\x1fr0")) == 2
    assert len(log.uses_of("alice", "shared\x1fr1")) == 1
    # the first use of a session keeps its time
    assert log.uses_of("alice", "shared\x1fr0")[0][0] == T0
    # and a burst never outweighs spacing: 2 sessions beat 1 even if both are old
    b1 = act.base_level([t for t, _ in log.uses_of("alice", "shared\x1fr1")], clock.now)
    b2 = act.base_level([t for t, _ in log.uses_of("alice", "shared\x1fr0")], clock.now)
    assert b2 > b1


# ------------------------------------------------------------------ 2. weight 0 is today's ranking
def test_weight_zero_is_the_plain_search_bit_for_bit(db, clock):
    v = view(db)
    fill(v, 40)
    for n in range(20):
        clock.now = T0 + n * 60 * SEC
        v.mark_used([f"r{n}", f"r{39 - n}"], session=f"s{n}", scope="shared")
    for q in range(50):
        qv = vec(0, 0.3 + 0.01 * q)
        plain = v.search(qv, k=10, scopes=["shared"])
        zero = v.search(qv, k=10, scopes=["shared"], prior_weight=0)
        zero_f = v.search(qv, k=10, scopes=["shared"], prior_weight=0.0)
        assert bits(plain.hits) == bits(zero.hits) == bits(zero_f.hits)
        assert [h.as_dict() for h in plain.hits] == [h.as_dict() for h in zero.hits]
        assert plain.plan == zero.plan
        assert all(h.similarity is None and "prior" not in h.as_dict() for h in zero.hits)


def test_a_positive_weight_reports_both_scores_and_never_hides_a_record(db, clock):
    v = view(db)
    fill(v, 40)
    clock.now = T0
    far = v.search(vec(0), k=40, scopes=["shared"]).hits[10].id  # well outside the top 5
    v.mark_used([far], session="s1", scope="shared")
    clock.now = T0 + SEC  # age 1 s; the only used record in the pool: share 1
    plain = v.search(vec(0), k=5, scopes=["shared"])
    res = v.search(vec(0), k=5, scopes=["shared"], prior_weight=1.0)
    assert res.plan["prior_weight"] == 1.0 and res.plan["pool"] == 50
    assert far in [h.id for h in res.hits] and far not in [h.id for h in plain.hits]
    assert [h.prior for h in res.hits if h.id == far] == [1.0]
    for h in res.hits:
        assert h.score == pytest.approx(h.similarity + (h.prior or 0.0))
    assert res.hits[0].id == far
    # records without a use keep the search's order among themselves
    rest = [h.id for h in res.hits if h.prior is None]
    assert rest == [h.id for h in plain.hits if h.id in rest]
    # the pool is max(4k, 50) capped at 1000
    assert v.search(vec(0), k=20, scopes=["shared"], prior_weight=0.3).plan["pool"] == 80
    assert v.search(vec(0), k=500, scopes=["shared"], prior_weight=0.3).plan["pool"] == 1000


# ------------------------------------------------------------------ 3. isolation between tenants
def test_one_tenants_uses_never_move_anothers_ranking(db, clock):
    alice, bob = view(db, ALICE), view(db, BOB)
    fill(alice, 40)
    queries = [vec(0, 0.2 + 0.01 * q) for q in range(50)]
    # alice has some history of her own
    for n in range(10):
        clock.now = T0 + n * 600 * SEC
        alice.mark_used([f"r{n * 3}"], session=f"a{n}", scope="shared")
    clock.now = T0 + 7200 * SEC

    def run():
        return [
            bits(alice.search(q, k=10, scopes=["shared"], prior_weight=1.0).hits) for q in queries
        ]

    before = run()
    snapshot_plans = [
        alice.search(q, k=10, scopes=["shared"], prior_weight=1.0).plan for q in queries[:3]
    ]
    rng = np.random.default_rng(1)
    for n in range(500):  # 500 uses by bob on the same records, spread over time and sessions
        clock.now = T0 + 7200 * SEC + n * SEC
        bob.mark_used([f"r{int(rng.integers(0, 40))}"], session=f"b{n}", scope="shared")
    assert len(act.log_for(bob.collection).uses_of("bob", "shared\x1fr0")) > 0
    clock.now = T0 + 7200 * SEC  # the same instant as `before`: only the uses differ
    assert run() == before
    assert [
        alice.search(q, k=10, scopes=["shared"], prior_weight=1.0).plan for q in queries[:3]
    ] == snapshot_plans
    # and bob's own ranking does move (the prior is real, only private)
    assert bits(bob.search(queries[0], k=10, scopes=["shared"], prior_weight=1.0).hits) != bits(
        alice.search(queries[0], k=10, scopes=["shared"], prior_weight=1.0).hits
    )


def test_marking_a_record_one_cannot_read_fails_like_a_read(db):
    alice, bob = view(db, ALICE), view(db, BOB)
    bob.upsert_many([{"id": "secret", "vector": vec(1), "scope": "user:bob"}])
    with pytest.raises(AuthorizationError) as read:
        alice.get("secret", scope="user:bob")
    with pytest.raises(AuthorizationError) as mark:
        alice.mark_used(["secret"], session="s", scope="user:bob")
    assert str(read.value) == str(mark.value)
    # in a scope she may read, an id that is absent is a not-found, as the HTTP read gives
    assert alice.get("secret", scope="shared") is None
    with pytest.raises(NotFoundError):
        alice.mark_used(["secret"], session="s", scope="shared")
    assert not log_path(db).exists()
    # one bad id refuses the whole call: nothing is recorded for the good ones
    view(db, CURATOR).upsert_many([{"id": "ok", "vector": vec(2), "scope": "shared"}])
    with pytest.raises(NotFoundError):
        alice.mark_used(["ok", "ghost"], session="s", scope="shared")
    assert alice.mark_used(["ok"], session="s", scope="shared") == 1


def test_an_admin_has_activation_of_its_own(db, clock):
    root = view(db, ADMIN)
    fill(root, 5)
    root.mark_used(["r1"], session="s", scope="shared")
    assert act.log_for(root.collection).uses_of("alice", "shared\x1fr1") == []
    assert len(act.log_for(root.collection).uses_of("root", "shared\x1fr1")) == 1


# ------------------------------------------------------------------ 4. persistence and erasure
def test_uses_survive_a_reopen_and_a_torn_last_line_is_ignored(tmp_path, clock):
    path = tmp_path / "db"
    d = Database(path)
    d.create_collection("m", dim=DIM, index="flat", metric="cosine", scoped=True)
    v = view(d)
    fill(v, 5)
    for n in range(3):
        clock.now = T0 + n * SEC
        v.mark_used(["r1"], session=f"s{n}", scope="shared")
    expected = act.log_for(v.collection).uses_of("alice", "shared\x1fr1")
    assert len(expected) == 3
    d.close()
    raw = (path / "m" / act.LOG_FILE).read_bytes()
    assert raw.count(b"\n") == 3 and raw.isascii()
    # a crash in the middle of an append: bytes of a fourth line without its newline
    (path / "m" / act.LOG_FILE).write_bytes(raw + raw.splitlines()[0][:-9])
    d2 = Database(path)
    v2 = view(d2)
    assert act.log_for(v2.collection).uses_of("alice", "shared\x1fr1") == expected
    clock.now = T0 + 10 * SEC
    assert (
        v2.mark_used(["r2"], session="s9", scope="shared") == 1
    )  # the next append cuts the torn tail first
    assert (path / "m" / act.LOG_FILE).read_bytes().count(b"\n") == 4
    d2.close()
    d3 = Database(path)
    assert len(act.log_for(view(d3).collection).uses_of("alice", "shared\x1fr2")) == 1
    d3.close()


def test_a_damaged_line_that_is_not_the_last_is_an_error(tmp_path, clock):
    path = tmp_path / "db"
    d = Database(path)
    d.create_collection("m", dim=DIM, index="flat", metric="cosine", scoped=True)
    v = view(d)
    fill(v, 5)
    v.mark_used(["r0", "r1", "r2"], session="s", scope="shared")
    d.close()
    f = path / "m" / act.LOG_FILE
    lines = f.read_bytes().split(b"\n")
    lines[1] = lines[1].replace(b'"s"', b'"t"')  # the checksum no longer matches
    f.write_bytes(b"\n".join(lines))
    d2 = Database(path)
    with pytest.raises(CorruptionError):
        view(d2).mark_used(["r3"], session="s", scope="shared")
    with pytest.raises(CorruptionError):
        view(d2).search(vec(0), k=3, scopes=["shared"], prior_weight=0.5)
    # weight 0 does not need the log, so search still works
    assert view(d2).search(vec(0), k=3, scopes=["shared"]).hits
    d2.close()


def raw_has(path, *needles):
    data = path.read_bytes()
    return [n for n in needles if n in data]


def test_erasure_removes_a_records_entries_from_memory_and_disk(db, clock):
    alice, curator = view(db, ALICE), view(db, CURATOR)
    curator.upsert_many(
        [
            {"id": "keep-this-one", "vector": vec(1), "scope": "shared"},
            {"id": "forget-me-7731", "vector": vec(2), "scope": "shared"},
        ]
    )
    for n in range(5):
        clock.now = T0 + n * SEC
        alice.mark_used(["forget-me-7731", "keep-this-one"], session=f"s{n}", scope="shared")
        view(db, BOB).mark_used(["forget-me-7731"], session=f"s{n}", scope="shared")
    path = log_path(db)
    needles = (b"forget-me-7731", b"shared\\u001fforget-me-7731")
    assert raw_has(path, *needles) == list(needles)
    log = act.log_for(alice.collection)
    receipt = curator.erase(["forget-me-7731"], scope="shared")
    assert receipt["documents"] == 1
    assert log.uses_of("alice", "shared\x1fforget-me-7731") == []
    assert log.uses_of("bob", "shared\x1fforget-me-7731") == []
    assert raw_has(path, *needles) == []
    assert len(log.uses_of("alice", "shared\x1fkeep-this-one")) == 5  # others untouched
    assert path.read_bytes().count(b"keep-this-one") == 5
    # the engine's own verification scan covers its `data` directory only, so it never looks here
    assert all(not f.endswith(act.LOG_FILE) for f in receipt["residual_files"])
    # the id can be written again and starts without history
    curator.upsert_many([{"id": "forget-me-7731", "vector": vec(2), "scope": "shared"}])
    again = alice.search(vec(2), k=3, scopes=["shared"], prior_weight=1.0).hits
    assert {h.id: h.prior is None for h in again} == {
        "forget-me-7731": True,
        "keep-this-one": False,
    }
    # no listener fires twice for a collection that is opened again
    assert len(db.open_collection("m")._erase_listeners) == 1  # noqa: SLF001


def test_an_erasure_by_the_collection_itself_reaches_the_log_too(db):
    alice = view(db)
    fill(alice, 3)
    alice.mark_used(["r0", "r1"], session="s", scope="shared")
    db.open_collection("m").erase_many(["shared\x1fr0"])  # the admin route, no scoped view
    assert act.log_for(alice.collection).uses_of("alice", "shared\x1fr0") == []
    assert raw_has(log_path(db), b"shared\\u001fr0") == []
    assert raw_has(log_path(db), b"shared\\u001fr1") != []


def test_delete_purges_the_uses_and_a_promoted_copy_is_a_separate_record(db, clock):
    alice = ScopedCollection(
        db.open_collection("m"),
        Principal(
            "alice", write=("user:alice",), read=("user:alice", "shared"), promote=("shared",)
        ),
    )
    alice.upsert_many([{"id": "note-9917", "vector": vec(3), "scope": "user:alice"}])
    alice.promote("note-9917", from_scope="user:alice", to_scope="shared")
    alice.mark_used(["note-9917"], session="s1", scope="user:alice")
    log = act.log_for(alice.collection)
    assert log.uses_of("alice", "shared\x1fnote-9917") == []  # the copy has no activation
    res = alice.search(vec(3), k=5, scopes=["user:alice", "shared"], prior_weight=0.5)
    by_scope = {h.provenance["scope"]: h.prior for h in res.hits}
    assert by_scope["user:alice"] is not None and by_scope["shared"] is None
    alice.mark_used(["note-9917"], session="s1", scope="shared")  # its own use, same session id
    assert len(log.uses_of("alice", "shared\x1fnote-9917")) == 1
    assert alice.delete("note-9917", scope="user:alice") is True
    assert log.uses_of("alice", "user:alice\x1fnote-9917") == []
    assert len(log.uses_of("alice", "shared\x1fnote-9917")) == 1
    assert raw_has(log_path(db), b"user:alice\\u001fnote-9917") == []
    assert raw_has(log_path(db), b"shared\\u001fnote-9917") != []
    # erasing the original reaches the promoted copy, and its uses
    alice.upsert_many([{"id": "again", "vector": vec(4), "scope": "user:alice"}])
    alice.promote("again", from_scope="user:alice", to_scope="shared")
    alice.mark_used(["again"], session="s", scope="shared")
    alice.erase(["again"], scope="user:alice")
    assert log.uses_of("alice", "shared\x1fagain") == []
    assert raw_has(log_path(db), b"again") == []


def test_the_file_is_compacted_when_most_of_it_is_dead(db, clock):
    v = view(db)
    fill(v, 2)
    for n in range(act.MAX_USES + 3 * 1024):
        clock.now = T0 + n * SEC
        v.mark_used(["r0"], session=f"s{n}", scope="shared")
    lines = log_path(db).read_bytes().count(b"\n")
    assert lines <= 2 * act.MAX_USES + 1024 + 1


# ------------------------------------------------------------------ 5. bounds
def test_bounds_refuse_and_record_nothing(db):
    v = view(db)
    fill(v, 5)
    for w in (-0.01, 1.01, float("nan"), float("inf"), "0.5", None, True):
        with pytest.raises(SchemaError):
            v.search(vec(0), k=3, scopes=["shared"], prior_weight=w)
    assert [h.id for h in v.search(vec(0), k=3, scopes=["shared"], prior_weight=1).hits]
    many = [f"r{i % 5}x{i}" for i in range(101)]
    with pytest.raises(SchemaError):
        v.mark_used(many, session="s", scope="shared")
    for bad in ("", "x" * 129, "line\nbreak", "tab\t", "nul\x00", "bell\x07", 7, None, "\ud800"):
        with pytest.raises(SchemaError):
            v.mark_used(["r0"], session=bad, scope="shared")
    for ids in ([], "r0", None, [1], [""], ["a\x1fb"], ["a/../b"]):
        with pytest.raises(SchemaError):
            v.mark_used(ids, session="s", scope="shared")
    assert not log_path(db).exists()
    assert act.log_for(v.collection).uses_of("alice", "shared\x1fr0") == []
    assert v.mark_used([f"r{i}" for i in range(5)] * 20, session="s" * 128, scope="shared") == 5


# ------------------------------------------------------------------ 6. HTTP and MCP
fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from annex.mcp import McpServer  # noqa: E402
from annex.server.app import create_app  # noqa: E402

LOOPBACK = ("127.0.0.1", 50000)
HTTP_PRINCIPALS = [ALICE, BOB, CURATOR, ADMIN]


def h(who):
    return {"Authorization": f"Bearer key-{who}"}


@pytest.fixture
def http(tmp_path):
    d = Database(tmp_path / "srv")
    authority = Authority([(p, hash_key(f"key-{p.id}")) for p in HTTP_PRINCIPALS])
    with TestClient(
        create_app(d, authority=authority), base_url="http://localhost", client=LOOPBACK
    ) as c:
        r = c.post(
            "/v1/collections",
            json={"name": "m", "dim": 4, "index": "flat", "metric": "cosine"},
            headers=h("root"),
        )
        assert r.status_code == 201, r.text
        docs = [
            {"id": f"r{i}", "vector": [1, 0.01 * i, 0, 0], "scope": "shared"} for i in range(30)
        ]
        assert (
            c.post(
                "/v1/collections/m/documents", json={"documents": docs}, headers=h("curator")
            ).status_code
            == 200
        )
        yield c


def hsearch(c, who, **body):
    return c.post(
        "/v1/collections/m/search", json={"vector": [1, 0, 0, 0], "k": 5, **body}, headers=h(who)
    )


def test_http_weight_zero_identity_and_prior_fields(http):
    plain = hsearch(http, "alice", scopes=["shared"]).json()
    zero = hsearch(http, "alice", scopes=["shared"], prior_weight=0).json()
    assert [(x["id"], x["score"]) for x in plain["hits"]] == [
        (x["id"], x["score"]) for x in zero["hits"]
    ]
    assert all(x["similarity"] is None and x["prior"] is None for x in zero["hits"])
    r = http.post(
        "/v1/collections/m/used",
        json={"ids": ["r25", "r25"], "session": "s1", "scope": "shared"},
        headers=h("alice"),
    )
    assert r.status_code == 200 and r.json() == {"counted": 1}
    again = http.post(
        "/v1/collections/m/used",
        json={"ids": ["r25"], "session": "s1", "scope": "shared"},
        headers=h("alice"),
    )
    assert again.json() == {"counted": 0}
    ranked = hsearch(http, "alice", scopes=["shared"], prior_weight=1).json()
    assert ranked["hits"][0]["id"] == "r25"
    top = ranked["hits"][0]
    assert top["prior"] is not None and top["score"] == pytest.approx(
        top["similarity"] + top["prior"]
    )
    assert ranked["plan"]["prior_weight"] == 1.0 and ranked["plan"]["pool"] == 50
    # bob's ranking is untouched by alice's use
    bob = hsearch(http, "bob", scopes=["shared"], prior_weight=1).json()["hits"]
    assert [x["id"] for x in bob] == [x["id"] for x in plain["hits"]]
    assert all(x["prior"] is None for x in bob)


def test_http_bounds_and_errors(http):
    for body in (
        {"ids": ["r1"], "session": ""},
        {"ids": ["r1"], "session": "x" * 129},
        {"ids": [f"r{i}" for i in range(101)], "session": "s", "scope": "shared"},
        {"ids": [], "session": "s"},
    ):
        assert http.post("/v1/collections/m/used", json=body, headers=h("alice")).status_code == 422
    r = http.post(
        "/v1/collections/m/used",
        json={"ids": ["r1"], "session": "bad\nsession", "scope": "shared"},
        headers=h("alice"),
    )
    assert r.status_code == 400
    for bad in (-0.1, 1.5):
        assert hsearch(http, "alice", scopes=["shared"], prior_weight=bad).status_code == 422
    # not readable: the same status and detail as a read of the document
    read = http.get("/v1/collections/m/documents/x?scope=user:bob", headers=h("alice"))
    mark = http.post(
        "/v1/collections/m/used",
        json={"ids": ["x"], "session": "s", "scope": "user:bob"},
        headers=h("alice"),
    )
    assert (read.status_code, read.json()) == (mark.status_code, mark.json())
    assert (
        http.post(
            "/v1/collections/m/used",
            json={"ids": ["ghost"], "session": "s", "scope": "shared"},
            headers=h("alice"),
        ).status_code
        == 404
    )
    assert http.post(
        "/v1/collections/m/used", json={"ids": ["r1"], "session": "s"}, headers={}
    ).status_code in (401, 403)


def test_http_erase_removes_the_uses(http):
    http.post(
        "/v1/collections/m/used",
        json={"ids": ["r3", "r4"], "session": "s", "scope": "shared"},
        headers=h("alice"),
    )
    r = http.post(
        "/v1/collections/m/erase", json={"ids": ["r3"], "scope": "shared"}, headers=h("curator")
    )
    assert r.status_code == 200
    ranked = hsearch(http, "alice", scopes=["shared"], prior_weight=1).json()["hits"]
    assert ranked[0]["id"] == "r4" and "r3" not in [x["id"] for x in ranked]


def mcall(s, name, **args):
    r = s.handle(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": args},
        }
    )
    return r["result"]


@pytest.fixture
def mcp(db):
    def make(principal=ALICE, **kw):
        s = McpServer(db, principal, **kw)
        s.handle(
            {
                "jsonrpc": "2.0",
                "id": 0,
                "method": "initialize",
                "params": {"protocolVersion": "2025-06-18"},
            }
        )
        return s

    fill(view(db), 30)
    return make


def test_mcp_mark_used_and_prior_weight(mcp, db):
    s = mcp()
    plain = mcall(
        s, "memory_search", collection="m", vector=list(map(float, vec(0))), k=5, scopes=["shared"]
    )
    zero = mcall(
        s,
        "memory_search",
        collection="m",
        vector=list(map(float, vec(0))),
        k=5,
        scopes=["shared"],
        prior_weight=0,
    )
    assert plain["structuredContent"] == zero["structuredContent"]
    far = mcall(
        s, "memory_search", collection="m", vector=list(map(float, vec(0))), k=30, scopes=["shared"]
    )["structuredContent"]["hits"][10]["id"]
    r = mcall(s, "memory_mark_used", collection="m", ids=[far], session="s1", scope="shared")
    assert r["structuredContent"] == {"counted": 1}
    assert mcall(s, "memory_mark_used", collection="m", ids=[far], session="s1", scope="shared")[
        "structuredContent"
    ] == {"counted": 0}
    ranked = mcall(
        s,
        "memory_search",
        collection="m",
        vector=list(map(float, vec(0))),
        k=5,
        scopes=["shared"],
        prior_weight=1,
    )
    top = ranked["structuredContent"]["hits"][0]
    assert top["id"] == far and top["prior"] > 0 and top["similarity"] < top["score"]
    # another principal is not affected
    bob = mcp(BOB)
    other = mcall(
        bob,
        "memory_search",
        collection="m",
        vector=list(map(float, vec(0))),
        k=5,
        scopes=["shared"],
        prior_weight=1,
    )
    assert [x["id"] for x in other["structuredContent"]["hits"]] == [
        x["id"] for x in plain["structuredContent"]["hits"]
    ]


def test_mcp_bounds_errors_and_read_only(mcp):
    s = mcp()
    for args in (
        {"ids": ["r1"], "session": ""},
        {"ids": ["r1"], "session": "x" * 129},
        {"ids": [f"r{i}" for i in range(101)], "session": "s"},
        {"ids": ["r1"]},
        {"session": "s"},
        {"ids": ["r1"], "session": "s", "extra": 1},
    ):
        res = mcall(s, "memory_mark_used", collection="m", **args)
        assert res["isError"] and res["structuredContent"]["error"] == "InvalidArguments"
    bad = mcall(s, "memory_mark_used", collection="m", ids=["r1"], session="a\nb", scope="shared")
    assert bad["isError"] and bad["structuredContent"]["error"] == "SchemaError"
    for w in (-1, 2):
        res = mcall(s, "memory_search", collection="m", vector=[1.0] * DIM, prior_weight=w)
        assert res["isError"] and res["structuredContent"]["error"] == "InvalidArguments"
    denied = mcall(s, "memory_mark_used", collection="m", ids=["x"], session="s", scope="user:bob")
    read = mcall(s, "memory_get", collection="m", id="x", scope="user:bob")
    assert denied["structuredContent"] == read["structuredContent"]
    ro = mcp(read_only=True)
    res = mcall(ro, "memory_mark_used", collection="m", ids=["r1"], session="s", scope="shared")
    assert res["isError"] and res["structuredContent"]["error"] == "ReadOnly"
    assert json.dumps(
        mcall(s, "memory_mark_used", collection="m", ids=["ghost"], session="s", scope="shared")[
            "structuredContent"
        ]
    )


# ------------------------------------------------------------------ 7. evaluation
def test_activation_improves_held_out_ranking_on_the_synthetic_workload():
    import importlib.util
    from pathlib import Path

    path = (
        Path(__file__).parent.parent
        / "benchmarks"
        / "experiments"
        / "memory"
        / "activation_eval.py"
    )
    spec = importlib.util.spec_from_file_location("activation_eval", path)
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    original = act._now_us
    try:  # a reduced run of the published experiment (300 sessions, 2,000 records)
        single = ev.single(sessions=50, n_topics=50)
    finally:
        act._now_us = original
    assert single["_w0_equals_plain_search"] is True
    base = single["w=0.0"]["mrr@10"]
    for w in ("w=0.25", "w=0.5", "w=1.0"):
        assert single[w]["mrr@10"] > base, (w, single)
    # the baselines are reported for the same weights, and w = 0 is the search for every kind
    for name in ("popularity-normalised", "popularity-unnormalised", "activation-logistic (old)"):
        assert single[f"{name} w=0.0"]["mrr@10"] == base
