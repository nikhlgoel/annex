"""Per-principal budgets: limits parsing, the rate limiter, HTTP and MCP enforcement, record quota."""

from __future__ import annotations

import contextlib
import json
import math
import random
import threading

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

import annex  # noqa: E402
from annex import Database  # noqa: E402
from annex.authority import (  # noqa: E402
    Authority,
    Limits,
    Principal,
    RateLimiter,
    ScopedCollection,
    hash_key,
)
from annex.errors import ConfigError, QuotaExceeded  # noqa: E402
from annex.mcp import DESCRIPTOR_DIGEST, McpServer  # noqa: E402
from annex.server.app import create_app  # noqa: E402

LOOPBACK = ("127.0.0.1", 50000)
COLL = "/v1/collections/m"
DIM = 4


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def vec(i: int = 0) -> list[float]:
    return [1.0, 0.0, 0.0, 0.0] if i == 0 else [1.0, i * 0.001, 0.0, 0.0]


def doc(i, scope=None, v=None):
    d = {"id": str(i), "vector": v or vec(), "text": f"t{i}"}
    if scope:
        d["scope"] = scope
    return d


# -- a. parsing --------------------------------------------------------------------------------
def write_file(tmp_path, limits):
    entry = {"id": "a", "key_sha256": hash_key("k"), "write": ["s"]}
    if limits is not ...:
        entry["limits"] = limits
    path = tmp_path / "p.json"
    path.write_text(json.dumps({"principals": [entry]}))
    return path


def test_valid_limits_load(tmp_path):
    full = {
        "requests_per_minute": 60,
        "write_records_per_minute": 1000,
        "max_records": 5000,
        "max_k": 20,
    }
    assert Authority.load(write_file(tmp_path, full)).principals()[0].limits == Limits(**full)
    assert Authority.load(write_file(tmp_path, {"max_k": 3})).principals()[0].limits == Limits(
        max_k=3
    )
    assert Authority.load(write_file(tmp_path, ...)).principals()[0].limits == Limits()
    assert Authority.load(write_file(tmp_path, {})).principals()[0].limits == Limits()


@pytest.mark.parametrize(
    "bad",
    [
        {"max_recordz": 5},
        {"max_k": 0},
        {"max_k": -1},
        {"max_k": True},
        {"max_k": 2.0},
        {"max_k": "5"},
        {"max_k": None},
        [1, 2],
        "lots",
        None,
    ],
)
def test_invalid_limits_are_config_errors_naming_the_principal(tmp_path, bad):
    with pytest.raises(ConfigError, match="'a'"):
        Authority.load(write_file(tmp_path, bad))


def test_bad_limit_message_names_the_key(tmp_path):
    with pytest.raises(ConfigError, match="max_records"):
        Authority.load(write_file(tmp_path, {"max_records": 0}))


# -- b. limiter --------------------------------------------------------------------------------
def test_limiter_starts_full_and_refills_exactly():
    clock = Clock()
    lim = RateLimiter(clock)
    assert [lim.take("a", "requests", 60) for _ in range(60)] == [0.0] * 60
    wait = lim.take("a", "requests", 60)
    assert wait == pytest.approx(1.0, abs=1e-9)
    clock.t += 1.0
    assert lim.take("a", "requests", 60) == 0.0
    assert lim.take("a", "requests", 60) == pytest.approx(1.0, abs=1e-9)


def test_wait_is_exact_and_sufficient():
    clock = Clock()
    lim = RateLimiter(clock)
    assert lim.take("a", "writes", 7, n=7) == 0.0
    clock.t += 0.3
    wait = lim.take("a", "writes", 7, n=3)
    expected = (3 - 0.3 * 7 / 60) * 60 / 7
    assert abs(wait - expected) < 1e-9
    clock.t += wait
    assert lim.take("a", "writes", 7, n=3) == 0.0


def test_oversize_take_is_inf_and_refusal_consumes_nothing():
    clock = Clock()
    lim = RateLimiter(clock)
    assert lim.take("a", "writes", 10, n=11) == math.inf
    assert lim.take("a", "writes", 10, n=10) == 0.0  # still full
    assert lim.take("a", "writes", 10, n=1) > 0.0
    before = lim.take("a", "writes", 10, n=5)
    clock.t += 3.0  # 0.5 token
    assert lim.take("a", "writes", 10, n=5) < before  # the refused takes took nothing
    clock.t += 30.0
    assert lim.take("a", "writes", 10, n=5) == 0.0


def test_principals_and_kinds_are_independent_and_keys_bounded():
    lim = RateLimiter(Clock())
    assert lim.take("a", "requests", 1) == 0.0
    assert lim.take("a", "requests", 1) > 0.0
    assert lim.take("b", "requests", 1) == 0.0
    assert lim.take("a", "writes", 1) == 0.0
    assert set(lim._buckets) == {("a", "requests"), ("b", "requests"), ("a", "writes")}


def test_threads_with_a_frozen_clock_get_exactly_the_capacity():
    lim = RateLimiter(Clock())
    granted = []

    def work():
        granted.append(sum(1 for _ in range(1000) if lim.take("a", "requests", 500) == 0.0))

    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sum(granted) == 500


# -- c. HTTP -----------------------------------------------------------------------------------
PRINCIPALS = [
    Principal(
        "alice",
        write=("user:alice",),
        read=("user:alice",),
        limits=Limits(requests_per_minute=5, write_records_per_minute=10, max_k=3),
    ),
    Principal("bob", write=("user:bob",), read=("user:bob",), limits=Limits(requests_per_minute=5)),
    Principal("free", write=("user:free",), read=("user:free",)),
    Principal("root", admin=True),
]


def h(who):
    return {"Authorization": f"Bearer key-{who}"}


@pytest.fixture
def env(tmp_path):
    clock = Clock()
    db = Database(tmp_path / "srv")
    authority = Authority([(p, hash_key(f"key-{p.id}")) for p in PRINCIPALS])
    app = create_app(db, authority=authority, limiter=RateLimiter(clock))
    with TestClient(app, base_url="http://localhost", client=LOOPBACK) as c:
        r = c.post(
            "/v1/collections",
            json={"name": "m", "dim": DIM, "index": "flat", "metric": "l2"},
            headers=h("root"),
        )
        assert r.status_code == 201, r.text
        c.clock = clock
        yield c


def put(c, who, *docs):
    return c.post(f"{COLL}/documents", json={"documents": list(docs)}, headers=h(who))


def ping(c, who):
    return c.get("/v1/collections", headers=h(who))


def test_request_budget_429_with_retry_after_and_recovery(env):
    assert [ping(env, "alice").status_code for _ in range(5)] == [200] * 5
    r = ping(env, "alice")
    assert r.status_code == 429
    retry = r.headers["retry-after"]
    assert retry.isdigit() and int(retry) >= 1
    assert "detail" in r.json()
    env.clock.t += 12.0  # 5/min: one token per 12 s
    assert ping(env, "alice").status_code == 200
    assert ping(env, "alice").status_code == 429


def test_budgets_are_per_principal(env):
    for _ in range(5):
        ping(env, "alice")
    assert ping(env, "alice").status_code == 429
    assert ping(env, "bob").status_code == 200
    assert ping(env, "free").status_code == 200


def test_bad_credentials_are_401_not_429_and_take_nothing(env):
    for _ in range(20):
        assert (
            env.get("/v1/collections", headers={"Authorization": "Bearer nope"}).status_code == 401
        )
    assert ping(env, "alice").status_code == 200


def test_write_allowance_counts_records_not_requests(env):
    # alice: 5 requests, 10 records per minute
    assert put(env, "alice", *[doc(i, "user:alice") for i in range(8)]).status_code == 200
    r = put(env, "alice", *[doc(100 + i, "user:alice") for i in range(3)])  # 8 + 3 > 10
    assert r.status_code == 429 and int(r.headers["retry-after"]) >= 1
    assert put(env, "alice", doc(200, "user:alice"), doc(201, "user:alice")).status_code == 200
    assert put(env, "alice", doc(300, "user:alice")).status_code == 429
    env.clock.t += 60.0
    assert put(env, "alice", doc(300, "user:alice")).status_code == 200


def test_a_429_write_wrote_nothing_and_oversize_batch_is_413(env):
    big = [doc(i, "user:alice") for i in range(11)]
    r = put(env, "alice", *big)
    assert r.status_code == 413 and "write allowance" in r.json()["detail"]
    assert put(env, "alice", *[doc(i, "user:alice") for i in range(10)]).status_code == 200
    r = put(env, "alice", doc("late", "user:alice"))
    assert r.status_code == 429
    env.clock.t += 60.0
    ids = {
        x["id"]
        for x in env.post(
            f"{COLL}/search",
            json={"vector": vec(), "k": 3, "scopes": ["user:alice"]},
            headers=h("alice"),
        ).json()["hits"]
    }
    assert "late" not in ids and not any(i in ids for i in ("10",))
    got = env.get(f"{COLL}/documents/late?scope=user:alice", headers=h("alice"))
    assert got.status_code == 404
    # the oversize batch wrote none of its records either
    assert env.get(f"{COLL}/documents/10?scope=user:alice", headers=h("alice")).status_code == 404


def test_k_over_max_k_is_400(env):
    put(env, "alice", doc(1, "user:alice"))
    r = env.post(f"{COLL}/search", json={"vector": vec(), "k": 4}, headers=h("alice"))
    assert r.status_code == 400 and "max_k" in r.json()["detail"]
    r = env.post(f"{COLL}/search", json={"vector": vec(), "k": 3}, headers=h("alice"))
    assert r.status_code == 200


def test_the_prior_ranks_no_more_records_than_max_k(env):
    """``max_k`` was the largest answer, not the largest search: with ``prior_weight`` 50 records were fetched and
    ranked whatever it said, and one far beyond the caller's reach could come back."""
    for start in (0, 10):
        docs = [doc(i, "user:alice", vec(i)) for i in range(start, start + 10)]
        assert put(env, "alice", *docs).status_code == 200
        env.clock.t += 60.0
    used = {"ids": ["9"], "session": "s", "scope": "user:alice"}
    assert env.post(f"{COLL}/used", json=used, headers=h("alice")).status_code == 200
    body = {"vector": vec(), "k": 2, "prior_weight": 1.0}
    r = env.post(f"{COLL}/search", json=body, headers=h("alice")).json()
    assert r["plan"]["pool"] == 3
    assert [x["id"] for x in r["hits"]] == ["0", "1"], "record 9 is not among alice's nearest 3"

    db = env.app.state.db
    served = ScopedCollection(db.open_collection("m"), PRINCIPALS[0])
    server = mcp(db, PRINCIPALS[0])
    found = call(server, "memory_search", collection="m", **body)["structuredContent"]["hits"]
    assert [x["id"] for x in found] == ["0", "1"]
    for k in (1, 3):
        res = served.search(vec(), k=k, prior_weight=1.0)
        assert res.plan["pool"] == 3 and [x.id for x in res.hits] == ["0", "1", "2"][:k]
    # a use inside the reach still counts, and without the limit the pool is what it was
    assert served.mark_used(["2"], session="t", scope="user:alice") == 1
    assert served.search(vec(), k=1, prior_weight=1.0).hits[0].id == "2"
    free = Principal("alice", write=("user:alice",), read=("user:alice",))
    wide = ScopedCollection(db.open_collection("m"), free).search(vec(), k=2, prior_weight=1.0)
    assert wide.plan["pool"] == 50 and "9" in [x.id for x in wide.hits]


# -- g. unlimited ------------------------------------------------------------------------------
def test_principals_without_limits_are_never_throttled(env):
    assert all(ping(env, "free").status_code == 200 for _ in range(500))


def test_legacy_single_key_mode_is_unchanged(tmp_path):
    db = Database(tmp_path / "legacy")
    app = create_app(db, api_key="secret")
    with TestClient(app, base_url="http://localhost", client=LOOPBACK) as c:
        hdr = {"Authorization": "Bearer secret"}
        assert all(c.get("/v1/collections", headers=hdr).status_code == 200 for _ in range(500))


# -- d. quota ----------------------------------------------------------------------------------
@pytest.fixture
def db(tmp_path):
    d = Database(tmp_path / "db")
    d.create_collection("m", dim=DIM, index="flat", metric="l2", scoped=True)
    yield d
    d.close()


def view(db, p):
    return ScopedCollection(db.open_collection("m"), p)


A = Principal("a", write=("user:a", "shared"), read=("*",), limits=Limits(max_records=5))
ADMIN = Principal("root", admin=True)


def test_quota_is_enforced_and_atomic(db):
    v = view(db, A)
    assert v.upsert_many([doc(i, "user:a") for i in range(5)]) == 5
    with pytest.raises(QuotaExceeded, match="quota of 5.*holds 5"):
        v.upsert_many([doc("x", "user:a")])
    assert view(db, ADMIN).get("x", scope="user:a") is None
    v.delete("0", scope="user:a")
    # 3 docs, 2 new, one overwrite: 4 held + 2 new > 5, none written
    with pytest.raises(QuotaExceeded):
        v.upsert_many([doc("1", "user:a"), doc("n1", "user:a"), doc("n2", "user:a")])
    assert v.get("n1", scope="user:a") is None and v.get("n2", scope="user:a") is None
    assert db.open_collection("m").owned_by("a") == 4


def test_overwrite_delete_and_erase_free_or_keep_quota(db):
    v = view(db, A)
    v.upsert_many([doc(i, "user:a") for i in range(5)])
    assert v.upsert_many([doc(0, "user:a", vec(7))]) == 1  # overwriting one's own: free
    assert v.upsert_many([doc(1, "user:a"), doc(1, "user:a")]) == 2  # duplicate ids in a batch
    with pytest.raises(QuotaExceeded):
        v.upsert_many([doc("new", "user:a")])
    assert v.delete("0", scope="user:a")
    v.upsert_many([doc("new", "user:a")])
    with pytest.raises(QuotaExceeded):
        v.upsert_many([doc("new2", "user:a")])
    v.erase(["1", "2"], scope="user:a")
    v.upsert_many([doc("n3", "user:a"), doc("n4", "user:a")])
    assert db.open_collection("m").owned_by("a") == 5


def test_overwriting_a_record_another_principal_owns_counts_as_new(db):
    other = Principal("o", write=("shared",), read=("*",))
    view(db, other).upsert_many([doc("s", "shared")])
    tight = Principal("t", write=("shared",), read=("*",), limits=Limits(max_records=1))
    t = view(db, tight)
    t.upsert_many([doc("mine", "shared")])
    with pytest.raises(QuotaExceeded):
        t.upsert_many([doc("s", "shared")])  # would hand the record (and its cost) to t
    coll = db.open_collection("m")
    assert coll.owned_by("o") == 1 and coll.owned_by("t") == 1


def test_promotion_counts_against_the_promoter(db):
    author = Principal("auth", write=("user:x",), read=("user:x",), limits=Limits(max_records=2))
    promoter = Principal(
        "prom",
        write=("user:p",),
        read=("user:x", "user:p"),
        promote=("shared",),
        limits=Limits(max_records=1),
    )
    view(db, author).upsert_many([doc("r1", "user:x"), doc("r2", "user:x")])  # at its limit
    p = view(db, promoter)
    hit = p.promote("r1", from_scope="user:x", to_scope="shared")
    assert hit.provenance["by"] == "auth" and hit.provenance["promoted_by"] == "prom"
    coll = db.open_collection("m")
    assert coll.owned_by("auth") == 2 and coll.owned_by("prom") == 1  # the copy is the promoter's
    with pytest.raises(QuotaExceeded):
        p.promote("r2", from_scope="user:x", to_scope="shared")
    with pytest.raises(QuotaExceeded):  # the author, unlike the promoter, still holds its own
        view(db, author).upsert_many([doc("r3", "user:x")])


def test_quota_check_is_atomic_across_threads(db):
    p = Principal("t", write=("s",), read=("s",), limits=Limits(max_records=50))
    results = []

    def work(n):
        v = view(db, p)
        for i in range(30):
            try:
                v.upsert_many([doc(f"{n}-{i}", "s")])
                results.append(1)
            except QuotaExceeded:
                results.append(0)

    threads = [threading.Thread(target=work, args=(n,)) for n in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sum(results) == 50 and db.open_collection("m").owned_by("t") == 50


def recount(db):
    coll = db.open_collection("m")
    res = ScopedCollection(coll, ADMIN).search(vec(), k=100_000)
    counts: dict[str, int] = {}
    for h_ in res.hits:
        who = h_.provenance["promoted_by"] or h_.provenance["by"]
        counts[who] = counts.get(who, 0) + 1
    return counts, coll


def test_owned_by_matches_a_brute_force_recount_through_churn_and_reopen(tmp_path):
    path = tmp_path / "churn"
    db = Database(path)
    db.create_collection("m", dim=DIM, index="flat", metric="l2", scoped=True)
    ps = [
        Principal(
            f"p{n}",
            write=(f"u:{n}",),
            read=("*",),
            promote=("u:*",),
            limits=Limits(max_records=60),
        )
        for n in range(3)
    ]
    rng = random.Random(1234)
    for _ in range(400):
        p = rng.choice(ps)
        v = view(db, p)
        scope = p.write[0]
        i = str(rng.randrange(25))
        op = rng.choice(["upsert", "upsert", "overwrite", "delete", "erase", "promote"])
        try:
            if op == "delete":
                v.delete(i, scope=scope)
            elif op == "erase":
                v.erase([i], scope=scope)
            elif op == "promote":
                src = rng.choice(ps).write[0]
                v.promote(i, from_scope=src, to_scope=rng.choice(ps).write[0])
            else:
                v.upsert_many([doc(i, scope, vec(rng.randrange(5)))])
        except (QuotaExceeded, annex.NotFoundError, annex.ConflictError):
            pass
    counts, coll = recount(db)
    assert sum(counts.values()) > 0
    for p in ps:
        assert coll.owned_by(p.id) == counts.get(p.id, 0)
    assert dict(coll._owner_counts) == counts  # no zero entries either
    coll.rebuild_index()
    assert dict(coll._owner_counts) == counts
    db.close()
    db = Database(path)
    counts2, coll = recount(db)
    assert counts2 == counts
    assert dict(coll._owner_counts) == counts
    db.close()


# -- e. crowding regression --------------------------------------------------------------------
def test_an_attacker_with_a_quota_cannot_crowd_a_victims_query(db):
    victim = Principal("victim", write=("patient:1",), read=("patient:1",))
    attacker = Principal(
        "mallory", write=("user:m",), read=("user:m",), limits=Limits(max_records=200)
    )
    vv = view(db, victim)
    vv.upsert_many([doc(f"v{i}", "patient:1", vec(i)) for i in range(20)])
    before = [h_.id for h_ in vv.search(vec(), k=10).hits]
    av = view(db, attacker)
    landed = 0
    for b in range(10):
        with contextlib.suppress(QuotaExceeded):
            landed += av.upsert_many([doc(f"a{b}-{i}", "user:m", vec(i % 3)) for i in range(100)])
    assert landed == 200 and db.open_collection("m").owned_by("mallory") == 200
    assert [h_.id for h_ in vv.search(vec(), k=10).hits] == before


# -- f. MCP ------------------------------------------------------------------------------------
def mcp(db, p, clock=None):
    s = McpServer(db, p, limiter=RateLimiter(clock or Clock()))
    s.handle(
        {
            "jsonrpc": "2.0",
            "id": 0,
            "method": "initialize",
            "params": {"protocolVersion": "2025-06-18"},
        }
    )
    return s


def call(s, name, **args):
    r = s.handle(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": args},
        }
    )
    return r["result"]


def test_mcp_rate_limit_is_an_error_result_with_retry_after(db):
    clock = Clock()
    p = Principal("m", write=("s",), read=("s",), limits=Limits(requests_per_minute=2))
    s = mcp(db, p, clock)
    assert not call(s, "memory_get", collection="m", id="x")["isError"]
    assert not call(s, "memory_get", collection="m", id="x")["isError"]
    res = call(s, "memory_get", collection="m", id="x")
    assert res["isError"] and res["structuredContent"]["error"] == "RateLimited"
    assert res["structuredContent"]["retry_after_s"] == 30
    assert json.loads(res["content"][0]["text"]) == res["structuredContent"]
    clock.t += 30
    assert not call(s, "memory_get", collection="m", id="x")["isError"]


def test_mcp_write_allowance_max_k_and_quota(db):
    p = Principal(
        "m",
        write=("s",),
        read=("s",),
        limits=Limits(write_records_per_minute=2, max_k=5, max_records=3),
    )
    s = mcp(db, p)
    w = lambda i: call(s, "memory_write", collection="m", id=i, vector=vec())  # noqa: E731
    assert not w("a")["isError"] and not w("b")["isError"]
    res = w("c")
    assert res["structuredContent"]["error"] == "RateLimited"
    assert not call(s, "memory_search", collection="m", vector=vec(), k=5)["isError"]
    res = call(s, "memory_search", collection="m", vector=vec(), k=6)
    assert res["isError"] and "max_k" in res["structuredContent"]["message"]

    q = Principal("q", write=("s",), read=("s",), limits=Limits(max_records=1))
    s2 = mcp(db, q)
    assert not call(s2, "memory_write", collection="m", id="q1", vector=vec())["isError"]
    res = call(s2, "memory_write", collection="m", id="q2", vector=vec())
    assert res["isError"] and res["structuredContent"]["error"] == "QuotaExceeded"
    assert "retry_after_s" not in res["structuredContent"]


def test_descriptor_digest_unchanged():
    golden = "8268c85d6b265523de29bc5a90f8dea092239bdf3d99c5ec8296a7adba21d0fc"
    assert golden == DESCRIPTOR_DIGEST


def test_cli_new_with_limits_and_list(tmp_path):
    from typer.testing import CliRunner

    from annex.cli import app

    f = tmp_path / "p.json"
    runner = CliRunner()
    r = runner.invoke(
        app,
        ["principal", "new", "a", "--write", "s", "--max-records", "7", "--max-k", "3",
         "--requests-per-minute", "60", "--write-records-per-minute", "100", "--file", str(f)],
    )  # fmt: skip
    assert r.exit_code == 0, r.output
    assert Authority.load(f).principals()[0].limits == Limits(60, 100, 7, 3)
    r = runner.invoke(app, ["principal", "new", "b", "--max-k", "0", "--file", str(f)])
    assert r.exit_code == 1 and "max_k" in r.output
    r = runner.invoke(app, ["principal", "list", "--file", str(f)])
    assert "max_records=7" in r.output.replace("\n", "")


def test_cluster_principal_cannot_be_request_limited(tmp_path):
    import json

    from annex.authority import Authority, hash_key
    from annex.errors import ConfigError

    entry = {"id": "node", "key_sha256": hash_key("k" * 40), "cluster": True}
    path = tmp_path / "p.json"
    path.write_text(json.dumps({"principals": [{**entry, "limits": {"max_k": 5}}]}))
    Authority.load(path)
    path.write_text(json.dumps({"principals": [{**entry, "limits": {"requests_per_minute": 5}}]}))
    with pytest.raises(ConfigError, match="cluster"):
        Authority.load(path)
