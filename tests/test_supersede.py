"""R23: supersede, never overwrite.

A correction is a new record that points at the old one; the old one keeps its content and is only
marked. "What did the memory hold at T" is an exact query, checked against a brute-force replay of
the write log.
"""

from __future__ import annotations

import random
import threading

import numpy as np
import pytest

from annex import Database
from annex import authority as A
from annex.authority import Limits, Principal, ScopedCollection, format_time
from annex.errors import (
    AuthorizationError,
    ConflictError,
    NotFoundError,
    QuotaExceeded,
    SchemaError,
)

DIM = 16
T0 = 1_767_225_600_000_000  # 2026-01-01T00:00:00Z in microseconds

ALICE = Principal("alice", write=("user:alice",), read=("user:alice", "shared"))
BOB = Principal("bob", write=("user:bob",), read=("user:bob",))
CURATOR = Principal("curator", write=("shared",), read=("user:*", "shared"), promote=("shared",))
WRITE_ONLY = Principal("wo", write=("user:alice",), read=())
ADMIN = Principal("root", admin=True)


class Clock:
    """The clock the engine stamps ``_recorded`` with; tests set ``now`` before each write."""

    def __init__(self, monkeypatch):
        self.now = T0
        monkeypatch.setattr(A, "_now_us", lambda: self.now)


@pytest.fixture
def clock(monkeypatch):
    return Clock(monkeypatch)


def make(tmp_path, **kw):
    db = Database(tmp_path / "db")
    return db.create_collection("m", dim=DIM, index="flat", metric="l2", scoped=True, **kw)


@pytest.fixture
def coll(tmp_path):
    return make(tmp_path)


def view(coll, principal=ALICE):
    return ScopedCollection(coll, principal)


def vec(seed: int, jitter: float = 0.0):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=DIM)
    if jitter:
        v = v + np.random.default_rng(seed + 10_000).normal(size=DIM) * jitter
    return v.astype(np.float32)


def snap(v: ScopedCollection, doc_id: str, scope="user:alice"):
    """Everything a read shows about a record, vector included."""
    h = v.get(doc_id, scope=scope, include_vector=True)
    return None if h is None else (h.as_dict(), None if h.vector is None else h.vector.tolist())


def ids_of(res):
    return [h.id for h in res.hits]


# ------------------------------------------------------------------------------ 1. knowledge update
def test_knowledge_update_current_answer_top1_and_as_of_is_exact(coll, clock):
    rng = random.Random(23)
    v = view(coll)
    log: list[tuple[int, str, str, int]] = []  # (recorded, fact, version id, version index)
    chain: dict[str, list[str]] = {}
    vectors: dict[str, np.ndarray] = {}

    def tick():
        clock.now += rng.randint(1, 5_000_000)
        return clock.now

    facts = [f"f{i:02d}" for i in range(30)]
    for f in facts:
        i = int(f[1:])
        tick()
        vectors[f"{f}.0"] = vec(i)
        v.upsert_many([{"id": f"{f}.0", "vector": vectors[f"{f}.0"], "text": f"fact {f} v0"}])
        chain[f] = [f"{f}.0"]
        log.append((clock.now, f, f"{f}.0", 0))
    # 10 facts corrected once, 3 of those twice, interleaved in time
    corrections = [(f, 1) for f in facts[:10]] + [(f, 2) for f in facts[:3]]
    rng.shuffle(corrections)
    corrections.sort(key=lambda c: c[1])  # version 1 before version 2 of the same fact
    for f, n in corrections:
        tick()
        new = f"{f}.{n}"
        vectors[new] = vec(int(f[1:]), jitter=0.02 * n)
        v.supersede(chain[f][-1], {"id": new, "vector": vectors[new], "text": f"fact {f} v{n}"})
        chain[f].append(new)
        log.append((clock.now, f, new, n))
    end = clock.now

    # recorded times of every version, and when each was superseded (replayed from the log)
    rec = {vid: t for t, _f, vid, _n in log}
    sup_at = {}
    for ids in chain.values():
        for old, new in zip(ids, ids[1:], strict=False):
            sup_at[old] = rec[new]
    assert len(rec) == 43 and len(sup_at) == 13

    # current view: the newest version at top 1, never a superseded one
    for f in facts:
        res = v.search(vec(int(f[1:])), k=5)
        assert ids_of(res)[0] == chain[f][-1], f
        assert not any(i in sup_at for i in ids_of(res))
        assert all(h.provenance["superseded_by"] is None for h in res.hits)

    # as_of: exactly the versions current at T, in the order the engine ranks them
    def model(t, q):
        live = [vid for vid, r in rec.items() if r <= t and sup_at.get(vid, t + 1) > t]
        live.sort(key=lambda vid: float(np.sum((vectors[vid] - q) ** 2)))
        return live

    instants = [rng.randint(T0 - 1_000_000, end + 1_000_000) for _ in range(30)]
    instants += [rec[x] for x in rng.sample(sorted(rec), 5)]  # exactly at a write
    instants += [sup_at[x] for x in rng.sample(sorted(sup_at), 5)]  # exactly at a supersession
    for t in instants:
        q = vec(rng.randint(0, 10**6))
        res = v.search(q, k=100, as_of=format_time(t))
        assert ids_of(res) == model(t, q), t
    # before anything was written the view is empty; after everything it is the current view
    assert v.search(vec(1), k=100, as_of=format_time(T0 - 1)).hits == []
    now_view = v.search(vec(1), k=100, as_of=format_time(end))
    assert sorted(ids_of(now_view)) == sorted(ids_of(v.search(vec(1), k=100)))

    # include_superseded shows every stored version
    assert len(v.search(vec(1), k=100, include_superseded=True).hits) == 43
    # the same instant written with another offset is the same query
    t = instants[0]
    s = format_time(t)
    other = s.replace("T", "T").replace("Z", "Z")
    assert ids_of(v.search(vec(5), k=100, as_of=other)) == ids_of(v.search(vec(5), k=100, as_of=s))


def test_as_of_validation_and_view_exclusions(coll, clock):
    v = view(coll)
    v.upsert_many([{"id": "a", "vector": vec(1)}])
    for bad in ("2026-01-01T00:00:00", "yesterday", 5, "2026-02-30T00:00:00Z"):
        with pytest.raises(SchemaError):
            v.search(vec(1), as_of=bad)
    with pytest.raises(SchemaError):
        v.search(vec(1), as_of=format_time(T0), include_superseded=True)


def test_legacy_records_are_current_but_not_in_as_of(coll, clock):
    # a record written by an earlier version has neither _recorded nor _superseded
    coll.upsert(
        A.compose_id("user:alice", "legacy"),
        vec(1),
        {"_scope": "user:alice", "_by": "alice"},
        None,
    )
    v = view(coll)
    assert ids_of(v.search(vec(1))) == ["legacy"]
    assert v.search(vec(1), as_of=format_time(T0 + 10**12)).hits == []
    assert v.get("legacy").provenance["recorded"] is None


def test_recorded_is_monotonic_even_if_the_clock_stalls_or_steps_back(coll, clock):
    v = view(coll)
    stamps = []
    for i, now in enumerate([T0, T0, T0 - 5_000_000, T0 + 1]):
        clock.now = now
        v.upsert_many([{"id": f"r{i}", "vector": vec(i)}])
        stamps.append(v.get(f"r{i}").provenance["recorded"])
    assert stamps == sorted(set(stamps)) and len(set(stamps)) == 4
    # a second view of the same collection shares the stamp state
    clock.now = T0 - 10
    view(coll, ADMIN)  # no write: just to build another view
    view(coll, ALICE).upsert_many([{"id": "later", "vector": vec(9)}])
    assert view(coll).get("later").provenance["recorded"] > stamps[-1]


def test_recorder_starts_above_records_stamped_in_the_future(tmp_path, clock):
    c = make(tmp_path)
    clock.now = T0 + 10_000_000
    view(c).upsert_many([{"id": "x", "vector": vec(1)}])
    first = view(c).get("x").provenance["recorded"]
    # a fresh process: the shared state is gone, the clock is behind what is stored
    A._RECORDERS.pop(c, None)
    clock.now = T0
    view(c).upsert_many([{"id": "y", "vector": vec(2)}])
    assert view(c).get("y").provenance["recorded"] > first


# --------------------------------------------------------------------- 2. atomicity and races
def test_supersede_basic_links_and_current_view(coll, clock):
    v = view(coll)
    v.upsert_many([{"id": "old", "vector": vec(1), "text": "the sky is green"}])
    clock.now += 1000
    new = v.supersede("old", {"id": "new", "vector": vec(1), "text": "the sky is blue"})
    assert new.provenance["supersedes"] == "old" and new.provenance["superseded_by"] is None
    old = v.get("old")  # get by id still finds a superseded record
    assert old.provenance["superseded_by"] == "new"
    assert old.provenance["superseded_at"] == new.provenance["recorded"]
    assert old.text == "the sky is green"
    assert ids_of(v.search(vec(1), k=10)) == ["new"]
    assert sorted(ids_of(v.search(vec(1), k=10, include_superseded=True))) == ["new", "old"]
    assert [h.id for h in v.history("old")] == ["old", "new"]
    assert [h.id for h in v.history("new")] == ["old", "new"]
    with pytest.raises(ConflictError, match="already superseded by 'new'"):
        v.supersede("old", {"id": "again", "vector": vec(1)})
    with pytest.raises(NotFoundError):
        v.supersede("missing", {"id": "z", "vector": vec(1)})
    with pytest.raises(ConflictError):  # the new id must be new
        v.supersede("new", {"id": "old", "vector": vec(1)})
    assert v.get("again") is None


def test_eight_threads_superseding_one_record_exactly_one_wins(coll):
    v = view(coll)
    v.upsert_many([{"id": "old", "vector": vec(1), "text": "t"}])
    barrier = threading.Barrier(8)
    outcomes: list[object] = [None] * 8

    def worker(i):
        barrier.wait()
        try:
            outcomes[i] = v.supersede("old", {"id": f"new{i}", "vector": vec(i), "text": f"n{i}"})
        except ConflictError as exc:
            outcomes[i] = exc

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    won = [i for i, o in enumerate(outcomes) if not isinstance(o, ConflictError)]
    assert len(won) == 1, outcomes
    stored = [i for i in range(8) if v.get(f"new{i}") is not None]
    assert stored == won
    old = v.get("old")
    assert old.provenance["superseded_by"] == f"new{won[0]}"
    assert sorted(ids_of(v.search(vec(1), k=20, include_superseded=True))) == sorted(
        ["old", f"new{won[0]}"]
    )


def test_refused_supersedes_write_nothing(tmp_path, clock):
    c = make(tmp_path)
    v = view(c)
    v.upsert_many([{"id": "old", "vector": vec(1), "text": "t", "metadata": {"k": 1}}])
    before = snap(v, "old")
    everything = lambda: sorted(  # noqa: E731
        (h.id, h.version) for h in v.search(vec(1), k=50, include_superseded=True).hits
    )
    state = everything()

    def refused(principal, doc, exc, **kw):
        with pytest.raises(exc):
            view(c, principal).supersede("old", doc, **kw)
        assert snap(v, "old") == before and everything() == state and v.get("nu") is None

    good = {"id": "nu", "vector": vec(2)}
    refused(BOB, good, AuthorizationError, old_scope="user:alice")  # may not read or write it
    refused(WRITE_ONLY, good, AuthorizationError, old_scope="user:alice")  # writes, cannot read
    refused(ALICE, {**good, "source": "told"}, AuthorizationError)  # grant missing
    refused(ALICE, {**good, "metadata": {"_by": "x"}}, SchemaError)  # reserved key
    refused(ALICE, {**good, "vector": [1.0, 2.0]}, Exception)  # wrong dimension
    refused(ALICE, {**good, "scope": "user:bob"}, SchemaError, old_scope="user:alice")
    refused(ALICE, {**good, "if_version": 3}, SchemaError)
    refused(ALICE, {**good, "bogus": 1}, SchemaError)
    refused(ALICE, {**good, "time": "noon"}, SchemaError)
    # quota: alice holds 1, limit 1
    tight = Principal(
        "alice", write=("user:alice",), read=("user:alice",), limits=Limits(max_records=1)
    )
    refused(tight, good, QuotaExceeded)
    # a principal granted "told" may supersede with it
    told = Principal("alice", write=("user:alice",), read=("user:alice",), sources=("told",))
    n = view(c, told).supersede("old", {**good, "source": "told"})
    assert n.provenance["source"] == "told"


def test_quota_counts_the_new_record(tmp_path, clock):
    c = make(tmp_path)
    p = Principal(
        "alice", write=("user:alice",), read=("user:alice",), limits=Limits(max_records=3)
    )
    v = view(c, p)
    v.upsert_many([{"id": "a", "vector": vec(1)}, {"id": "b", "vector": vec(2)}])
    v.supersede("a", {"id": "a2", "vector": vec(1)})  # 3 of 3
    with pytest.raises(QuotaExceeded):
        v.supersede("b", {"id": "b2", "vector": vec(2)})
    assert c.owned_by("alice") == 3


# ----------------------------------------------------------------------------- 3. immutable
def test_immutable_collection(tmp_path, clock):
    c = make(tmp_path, immutable=True)
    assert c.config.immutable and type(c.config).from_dict(c.config.to_dict()).immutable
    v = view(c)
    v.upsert_many([{"id": "a", "vector": vec(1), "text": "one"}])
    with pytest.raises(ConflictError, match="supersede"):
        v.upsert_many([{"id": "a", "vector": vec(1), "text": "two"}])
    with pytest.raises(ConflictError):  # twice in one batch
        v.upsert_many([{"id": "b", "vector": vec(2)}, {"id": "b", "vector": vec(2)}])
    assert v.get("b") is None and v.get("a").text == "one"
    new = v.supersede("a", {"id": "a2", "vector": vec(1), "text": "two"})
    assert new.text == "two" and ids_of(v.search(vec(1))) == ["a2"]
    assert view(c).delete("a2") is True  # deletion is still allowed
    assert v.get("a2") is None
    assert v.erase(["a"])["documents"] == 1  # and erasure always
    assert v.get("a") is None


def test_non_immutable_collection_still_overwrites_and_stamps(coll, clock):
    v = view(coll)
    v.upsert_many([{"id": "a", "vector": vec(1), "text": "one"}])
    r1 = v.get("a").provenance["recorded"]
    clock.now += 10
    v.upsert_many([{"id": "a", "vector": vec(1), "text": "two"}])
    h = v.get("a")
    assert (
        h.text == "two" and h.provenance["recorded"] > r1 and h.provenance["superseded_by"] is None
    )


# ----------------------------------------------------------------------------- 4. preservation
def test_old_record_is_preserved_exactly(coll, clock):
    v = view(coll)
    v.upsert_many(
        [
            {
                "id": "old",
                "vector": vec(1),
                "text": "original",
                "metadata": {"topic": "x", "n": 3, "nested": {"a": [1, 2]}},
                "source": "inferred",
                "time": "2025-06-01T10:00:00+02:00",
            }
        ]
    )
    before = snap(v, "old")
    clock.now += 12345
    v.supersede("old", {"id": "new", "vector": vec(2), "text": "fixed", "metadata": {"topic": "y"}})
    after = snap(v, "old")
    b, a = dict(before[0]), dict(after[0])
    pb, pa = dict(b.pop("provenance")), dict(a.pop("provenance"))
    b.pop("version"), a.pop("version")  # rewritten, so it has a new engine version
    assert a == b and after[1] == before[1]  # text, client metadata, vector
    changed = {k for k in pb if pb[k] != pa[k]}
    assert changed == {"superseded_by", "superseded_at"}
    for k in ("by", "source", "time", "recorded", "scope"):
        assert pa[k] == pb[k]
    assert pa["superseded_by"] == "new"


def test_superseded_record_cannot_be_promoted_but_its_correction_can(coll, clock):
    v = view(coll)
    v.upsert_many([{"id": "old", "vector": vec(1), "text": "t"}])
    v.supersede("old", {"id": "new", "vector": vec(1), "text": "t2"})
    cur = view(coll, CURATOR)
    with pytest.raises(ConflictError, match="superseded"):
        cur.promote("old", from_scope="user:alice", to_scope="shared")
    assert cur.get("old", scope="shared") is None
    clock.now += 50
    copy_ = cur.promote("new", from_scope="user:alice", to_scope="shared")
    p = copy_.provenance
    assert p["supersedes"] is None and p["superseded_by"] is None
    assert p["recorded"] > v.get("new").provenance["recorded"]
    assert ids_of(cur.search(vec(1), scopes=["shared"])) == ["new"]


# ----------------------------------------------------------------------------- 6. isolation
def test_scope_isolation_of_supersede_history_and_as_of(coll, clock):
    a, b = view(coll, ALICE), view(coll, BOB)
    a.upsert_many([{"id": "x", "vector": vec(1), "text": "alice"}])
    b.upsert_many([{"id": "x", "vector": vec(1), "text": "bob"}])
    a.supersede("x", {"id": "x2", "vector": vec(1), "text": "alice 2"})
    with pytest.raises(AuthorizationError):
        b.supersede("x", {"id": "x3", "vector": vec(1)}, old_scope="user:alice")
    with pytest.raises(SchemaError):  # a correction stays in the scope of its original
        a.supersede("x2", {"id": "x4", "vector": vec(1), "scope": "shared"}, old_scope="user:alice")
    with pytest.raises(AuthorizationError):
        b.history("x", scope="user:alice")
    assert [h.id for h in b.history("x")] == ["x"] and b.history("x")[0].text == "bob"
    later = format_time(clock.now + 10**9)
    for who in (a, b):
        got = who.search(vec(1), k=50, as_of=later)
        scopes = {h.provenance["scope"] for h in got.hits}
        assert scopes == {"user:alice"} if who is a else scopes == {"user:bob"}
    # an explicit scope the caller cannot read is refused, never silently empty
    with pytest.raises(AuthorizationError):
        b.search(vec(1), scopes=["user:alice"], as_of=later)
    # the administrator reads every scope
    assert len(view(coll, ADMIN).search(vec(1), k=50, as_of=later).hits) == 2


def test_history_skips_erased_records_and_links_stay(coll, clock):
    v = view(coll)
    v.upsert_many([{"id": "a", "vector": vec(1)}])
    v.supersede("a", {"id": "b", "vector": vec(1)})
    v.supersede("b", {"id": "c", "vector": vec(1)})
    assert [h.id for h in v.history("b")] == ["a", "b", "c"]
    v.erase(["b"])  # does not cascade along supersession
    assert v.get("a") is not None and v.get("c") is not None
    assert [h.id for h in v.history("c")] == ["c"]  # the walk ends at the erased record
    assert v.get("c").provenance["supersedes"] == "b"
    with pytest.raises(NotFoundError):
        v.history("b")


# ------------------------------------------------------------------------- 5. HTTP and MCP
HTTP_ALICE = Principal("alice", write=("user:alice",), read=("user:alice",))
HTTP_BOB = Principal("bob", write=("user:bob",), read=("user:bob",))
HTTP_ROOT = Principal("root", admin=True)


def fl(v):
    return [float(x) for x in v]


class HttpApi:
    def __init__(self, tmp_path, who="alice", immutable=False):
        pytest.importorskip("fastapi")
        from fastapi.testclient import TestClient

        from annex.authority import Authority, hash_key
        from annex.server.app import create_app

        principals = [HTTP_ALICE, HTTP_BOB, HTTP_ROOT]
        auth = Authority([(p, hash_key(f"key-{p.id}")) for p in principals])
        self.app = create_app(Database(tmp_path / "srv"), authority=auth)
        self.c = TestClient(self.app, base_url="http://localhost", client=("127.0.0.1", 50000))
        self.c.__enter__()
        self.who = who
        r = self.c.post(
            "/v1/collections",
            json={"name": "m", "dim": DIM, "index": "flat", "metric": "l2", "immutable": immutable},
            headers=self.h("root"),
        )
        assert r.status_code == 201, r.text

    def h(self, who=None):
        return {"Authorization": f"Bearer key-{who or self.who}"}

    def close(self):
        self.c.__exit__(None, None, None)

    def write(self, id_, v, text):
        r = self.c.post(
            "/v1/collections/m/documents",
            json={"documents": [{"id": id_, "vector": fl(v), "text": text}]},
            headers=self.h(),
        )
        assert r.status_code == 200, r.text

    def supersede(self, old, id_, v, text):
        r = self.c.post(
            "/v1/collections/m/supersede",
            json={
                "old_id": old,
                "document": {"id": id_, "vector": fl(v), "text": text},
            },
            headers=self.h(),
        )
        assert r.status_code == 200, r.text

    def search(self, v, **kw):
        r = self.c.post(
            "/v1/collections/m/search",
            json={"vector": fl(v), "k": 100, **kw},
            headers=self.h(),
        )
        assert r.status_code == 200, r.text
        return [h["id"] for h in r.json()["hits"]]


class McpApi:
    def __init__(self, tmp_path, who="alice"):
        from annex.mcp import McpServer

        db = Database(tmp_path / "db")
        db.create_collection("m", dim=DIM, index="flat", metric="l2", scoped=True)
        self.db = db
        self.s = McpServer(db, HTTP_ALICE if who == "alice" else HTTP_BOB)
        self.s.handle(
            {
                "jsonrpc": "2.0",
                "id": 0,
                "method": "initialize",
                "params": {"protocolVersion": "2025-06-18"},
            }
        )
        self.n = 0

    def close(self):
        pass

    def raw(self, name, **args):
        self.n += 1
        r = self.s.handle(
            {
                "jsonrpc": "2.0",
                "id": self.n,
                "method": "tools/call",
                "params": {"name": name, "arguments": {"collection": "m", **args}},
            }
        )
        return r["result"]

    def ok(self, name, **args):
        r = self.raw(name, **args)
        assert not r["isError"], r
        return r["structuredContent"]

    def write(self, id_, v, text):
        self.ok("memory_write", id=id_, vector=fl(v), text=text)

    def supersede(self, old, id_, v, text):
        self.ok("memory_supersede", old_id=old, id=id_, vector=fl(v), text=text)

    def search(self, v, **kw):
        res = self.ok("memory_search", vector=fl(v), k=100, **kw)
        return [h["id"] for h in res["hits"]]


@pytest.fixture(params=["http", "mcp"])
def api(request, tmp_path, clock):
    a = HttpApi(tmp_path) if request.param == "http" else McpApi(tmp_path)
    yield a
    a.close()


def test_knowledge_update_through_http_and_mcp(api, clock):
    rng = random.Random(7)
    chain: dict[str, list[str]] = {}
    vectors: dict[str, np.ndarray] = {}
    rec: dict[str, int] = {}
    sup_at: dict[str, int] = {}
    for i in range(12):
        clock.now += rng.randint(1, 3_000_000)
        f = f"f{i}"
        vectors[f"{f}.0"] = vec(i)
        api.write(f"{f}.0", vectors[f"{f}.0"], f"fact {f}")
        chain[f] = [f"{f}.0"]
        rec[f"{f}.0"] = clock.now
    for f, n in [(f"f{i}", 1) for i in range(4)] + [("f0", 2)]:
        clock.now += rng.randint(1, 3_000_000)
        new = f"{f}.{n}"
        vectors[new] = vec(int(f[1:]), jitter=0.02 * n)
        api.supersede(chain[f][-1], new, vectors[new], f"fact {f} v{n}")
        sup_at[chain[f][-1]] = clock.now
        chain[f].append(new)
        rec[new] = clock.now
    end = clock.now
    for f, ids in chain.items():
        assert api.search(vec(int(f[1:])))[0] == ids[-1]
        assert not set(api.search(vec(int(f[1:])))) & set(sup_at)
    for _ in range(15):
        t = rng.randint(T0 - 10, end + 10)
        q = vec(rng.randint(0, 10**6))
        want = sorted(
            (v for v, r in rec.items() if r <= t and sup_at.get(v, t + 1) > t),
            key=lambda v: float(np.sum((vectors[v] - q) ** 2)),
        )
        assert api.search(q, as_of=format_time(t)) == want
    assert len(api.search(vec(1), include_superseded=True)) == len(rec)


def test_http_history_validation_and_immutable(tmp_path, clock):
    api = HttpApi(tmp_path, immutable=True)
    try:
        c = api.c
        api.write("a", vec(1), "one")
        clock.now += 1000
        api.supersede("a", "b", vec(1), "two")
        api.supersede("b", "c", vec(1), "three")
        r = c.get("/v1/collections/m/history/b", headers=api.h())
        assert r.status_code == 200
        chain = r.json()["history"]
        assert [x["id"] for x in chain] == ["a", "b", "c"]
        assert chain[0]["provenance"]["superseded_by"] == "b"
        assert chain[2]["provenance"]["supersedes"] == "b"
        # ids with a slash still work; a missing id is 404; another tenant's scope is 403
        assert c.get("/v1/collections/m/history/zz", headers=api.h()).status_code == 404
        r = c.get(
            "/v1/collections/m/history/a",
            params={"scope": "user:alice"},
            headers=api.h("bob"),
        )
        assert r.status_code == 403
        # the document route still serves a superseded record
        assert c.get("/v1/collections/m/documents/a", headers=api.h()).json()["text"] == "one"
        # immutable: overwrite is 409, superseding an already superseded record is 409
        r = c.post(
            "/v1/collections/m/documents",
            json={"documents": [{"id": "a", "vector": fl(vec(1))}]},
            headers=api.h(),
        )
        assert r.status_code == 409
        r = c.post(
            "/v1/collections/m/supersede",
            json={"old_id": "a", "document": {"id": "d", "vector": fl(vec(1))}},
            headers=api.h(),
        )
        assert r.status_code == 409
        # naive time: 400 for search and for supersede, and nothing was written
        before = api.search(vec(1), include_superseded=True)
        r = c.post(
            "/v1/collections/m/search",
            json={"vector": fl(vec(1)), "as_of": "2026-01-01T00:00:00"},
            headers=api.h(),
        )
        assert r.status_code == 400
        r = c.post(
            "/v1/collections/m/supersede",
            json={
                "old_id": "c",
                "document": {"id": "e", "vector": fl(vec(1)), "time": "2026-01-01T00:00:00"},
            },
            headers=api.h(),
        )
        assert r.status_code == 400
        assert api.search(vec(1), include_superseded=True) == before
        assert (
            c.get("/v1/collections/m/documents/c", headers=api.h()).json()["provenance"][
                "superseded_by"
            ]
            is None
        )
        # another tenant cannot supersede into alice's scope
        r = c.post(
            "/v1/collections/m/supersede",
            json={
                "old_id": "c",
                "old_scope": "user:alice",
                "document": {"id": "e", "vector": fl(vec(1))},
            },
            headers=api.h("bob"),
        )
        assert r.status_code == 403
    finally:
        api.close()


def test_http_without_authority_refuses_r23_fields(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from annex.server.app import create_app

    app = create_app(Database(tmp_path / "s"))
    with TestClient(app, base_url="http://localhost", client=("127.0.0.1", 50000)) as c:
        assert c.post("/v1/collections", json={"name": "m", "dim": DIM}).status_code == 201
        for body in ({"as_of": "2026-01-01T00:00:00Z"}, {"include_superseded": True}):
            r = c.post("/v1/collections/m/search", json={"vector": fl(vec(1)), **body})
            assert r.status_code == 400, body
        r = c.post(
            "/v1/collections/m/supersede",
            json={"old_id": "a", "document": {"id": "b", "vector": fl(vec(1))}},
        )
        assert r.status_code == 400
        r = c.post("/v1/collections", json={"name": "i", "dim": DIM, "immutable": True})
        assert r.status_code == 400


def test_mcp_validation_history_and_refusals(tmp_path, clock):
    api = McpApi(tmp_path)
    api.write("a", vec(1), "one")
    clock.now += 100
    api.supersede("a", "b", vec(1), "two")
    hist = api.ok("memory_history", id="b")["history"]
    assert [x["id"] for x in hist] == ["a", "b"]
    assert hist[0]["provenance"]["superseded_by"] == "b"
    bad = api.raw("memory_search", vector=fl(vec(1)), as_of="2026-01-01T00:00:00")
    assert bad["isError"] and bad["structuredContent"]["error"] == "SchemaError"
    bad = api.raw("memory_search", vector=fl(vec(1)), as_of=5)
    assert bad["isError"] and bad["structuredContent"]["error"] == "InvalidArguments"
    again = api.raw("memory_supersede", old_id="a", id="z", vector=fl(vec(1)))
    assert again["isError"] and again["structuredContent"]["error"] == "ConflictError"
    assert api.ok("memory_get", id="z")["found"] is False
    bad = api.raw("memory_supersede", old_id="b", id="y", vector=fl(vec(1)), time="noon")
    assert bad["isError"] and api.ok("memory_get", id="y")["found"] is False
    assert api.ok("memory_get", id="b")["record"]["provenance"]["superseded_by"] is None
    ro = api.s
    ro.read_only = True
    res = api.raw("memory_supersede", old_id="b", id="y", vector=fl(vec(1)))
    assert res["isError"] and res["structuredContent"]["error"] == "ReadOnly"


def test_an_id_ending_in_history_is_still_a_document(tmp_path, clock):
    """Ids may contain '/': the history route must not shadow an id such as 'notes/history'."""
    api = HttpApi(tmp_path)
    try:
        api.write("notes/history", vec(1), "kept")
        r = api.c.get("/v1/collections/m/documents/notes/history", headers=api.h())
        assert r.status_code == 200 and r.json()["id"] == "notes/history", r.text
        r = api.c.get("/v1/collections/m/history/notes/history", headers=api.h())
        assert r.status_code == 200 and [h["id"] for h in r.json()["history"]] == ["notes/history"]
    finally:
        api.close()
