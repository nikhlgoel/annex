"""``memory_search_many``: row ``i`` is what ``memory_search`` returns for query ``i``, scoped the same way, charged one
request per query and held to the same ``max_k`` and allowance as HTTP's ``search_many``, on one snapshot (issue 50)."""

from __future__ import annotations

import io
import json

import numpy as np
import pytest

from annex import Database, mcp
from annex.authority import Limits, Principal, RateLimiter, ScopedCollection
from annex.index.hnsw import HNSWIndex
from annex.index.hnsw_native import NativeHNSWIndex
from annex.mcp import MAX_BATCH_QUERIES, TOOLS, McpServer, hash_embedder

DIM = 8
ALICE = Principal("alice", write=("user:alice",), read=("user:alice", "shared"))
MALLORY = Principal("mallory", write=("user:mallory",), read=("user:mallory",))
CURATOR = Principal("curator", write=("shared",), read=("shared",), promote=("shared",))
ADMIN = Principal("root", admin=True)
LIMITED = Principal("limited", read=("user:alice",), collections=("other",))
WORDS = ("blood", "pressure", "sleep", "diet", "exercise", "dosage", "allergy", "visit", "scan")


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def server(db, principal=ALICE, **kw) -> McpServer:
    s = McpServer(db, principal, **kw)
    r = s.handle(
        {"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"protocolVersion": "x"}}
    )
    assert "result" in r
    return s


def call(s, name, args):
    r = s.handle(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": args},
        }
    )
    assert "error" not in r, r
    return r["result"]


def many(s, queries, **kw):
    return call(s, "memory_search_many", {"collection": "m", "queries": queries, **kw})


def one(s, query, **kw):
    return call(s, "memory_search", {"collection": "m", **query, **kw})


def rows(result):
    assert not result["isError"], result["structuredContent"]
    return result["structuredContent"]["results"]


def refusal(result) -> dict:
    assert result["isError"], result
    return result["structuredContent"]


@pytest.fixture(params=["flat", "hnsw"])
def db(tmp_path, request):
    """Alice, mallory and a shared scope hold records near the same points, some with a source and a time."""
    d = Database(tmp_path / "db")
    coll = d.create_collection("m", dim=DIM, index=request.param, metric="cosine", scoped=True)
    # this few records would be scanned whatever the index: price the graph walk at nothing, so that it is taken
    coll.planner.small_collection_threshold = 0
    coll.planner.graph_factor = 0.0
    rng = np.random.default_rng(5)
    embed = hash_embedder(DIM)
    for principal, scope in ((ALICE, "user:alice"), (MALLORY, "user:mallory"), (CURATOR, "shared")):
        docs = []
        for i in range(40):
            text = " ".join(rng.choice(WORDS, size=3))
            docs.append(
                {
                    "id": f"{principal.id}-{i}",
                    "scope": scope,
                    "vector": (np.array(embed(text)) + rng.normal(size=DIM) * 0.1).tolist(),
                    "text": text,
                    "metadata": {"g": i % 3},
                    "source": "observed" if i % 2 else "inferred",
                    "time": f"2026-01-{i % 27 + 1:02d}T00:00:00Z",
                }
            )
        ScopedCollection(coll, principal).upsert_many(docs)
    ScopedCollection(coll, ALICE).supersede(
        "alice-0", {"id": "alice-new", "vector": [1.0] * DIM, "text": "blood pressure scan"}
    )
    yield d
    d.close()


QUERIES = [
    {"vector": [1.0, 0, 0, 0, 0, 0, 0, 0]},
    {"text": "blood pressure"},
    {"text": "sleep diet", "vector": [0, 1.0, 0, 0, 0.5, 0, 0, 0]},
    {"vector": [1.0] * DIM},
]

SHARED = [
    {},
    {"k": 25},
    {"filter": {"g": 1}},
    {"scopes": ["shared"]},
    {"sources": ["observed"], "k": 7},
    {"time_from": "2026-01-05T00:00:00Z", "time_to": "2026-01-12T00:00:00Z"},
    {"include_superseded": True, "k": 30},
    {"as_of": "2030-01-01T00:00:00Z"},
    {"prior_weight": 0.5},
]


@pytest.mark.parametrize("shared", SHARED, ids=lambda s: "-".join(s) or "plain")
def test_row_i_is_the_single_search_of_query_i(db, shared):
    s = server(db, embedder=hash_embedder(DIM))
    used = ScopedCollection(db["m"], ALICE)
    used.mark_used(["alice-3"], session="s1")
    used.mark_used(["curator-4"], session="s1", scope="shared")
    got = rows(many(s, QUERIES, **shared))
    assert len(got) == len(QUERIES)
    for query, row in zip(QUERIES, got, strict=True):
        assert row == one(s, query, **shared)["structuredContent"]
    assert any(row["hits"] for row in got)


def test_the_hnsw_rows_come_from_the_graph(db, monkeypatch):
    walks = []
    for cls in (HNSWIndex, NativeHNSWIndex):

        def walk(self, *args, _real=cls.search, **kw):
            walks.append(self)
            return _real(self, *args, **kw)

        monkeypatch.setattr(cls, "search", walk)
    rows(many(server(db, embedder=hash_embedder(DIM)), QUERIES))
    expected = len(QUERIES) if db["m"].config.index == "hnsw" else 0
    assert len(walks) == expected


def test_a_batch_never_holds_another_tenants_records(db):
    s = server(db, embedder=hash_embedder(DIM))
    found = {h["id"] for row in rows(many(s, QUERIES, k=100)) for h in row["hits"]}
    assert found and all(i.startswith(("alice-", "curator-")) for i in found), found
    widen = {"$or": [{"_scope": "user:mallory"}, {"g": {"$exists": True}}]}
    result = many(s, QUERIES, k=100, filter=widen)
    if not result["isError"]:
        found = {h["id"] for row in rows(result) for h in row["hits"]}
        assert not any(i.startswith("mallory-") for i in found)


@pytest.mark.parametrize(
    "principal,extra",
    [
        (ALICE, {"scopes": ["user:mallory"]}),  # a scope she may not read
        (ALICE, {"collection": "nope"}),
        (LIMITED, {}),  # a collection outside this principal's
    ],
)
def test_it_refuses_what_a_single_search_refuses_in_the_same_words(db, principal, extra):
    s = server(db, principal)
    query = {"vector": [1.0] * DIM}
    batch = call(s, "memory_search_many", {"collection": "m", "queries": [query], **extra})
    single = call(s, "memory_search", {"collection": "m", **query, **extra})
    assert refusal(batch) == refusal(single)


@pytest.mark.parametrize("principal,collection", [(ALICE, "nope"), (LIMITED, "m")])
def test_a_forbidden_collection_fails_before_the_batch_is_charged(db, principal, collection):
    metered = Principal(
        principal.id,
        read=principal.read,
        collections=principal.collections,
        limits=Limits(requests_per_minute=50),
    )
    limiter = RateLimiter(Clock())
    s = server(db, metered, limiter=limiter)
    queries = [{"vector": [1.0] * DIM}] * 20
    got = refusal(call(s, "memory_search_many", {"collection": collection, "queries": queries}))
    assert got["error"] == "AuthorizationError"
    assert limiter.take(principal.id, "requests", 50, 49) == 0.0  # only the call itself was charged


@pytest.mark.parametrize(
    "args,named",
    [
        ({"queries": []}, "queries"),
        ({"queries": [{"vector": [1.0] * DIM}] * (MAX_BATCH_QUERIES + 1)}, "queries"),
        ({"queries": [{"vector": [1.0] * DIM}, {}]}, "queries[1]"),
        ({"queries": [{"text": ""}]}, "queries[0]"),
        ({"queries": [{"vector": [1.0] * DIM, "k": 3}]}, "queries[0]"),
        ({"queries": [{"vector": "abc"}]}, "queries[0].vector"),
        ({"queries": {"vector": [1.0] * DIM}}, "queries"),
        ({"queries": [{"vector": [1.0] * DIM}], "k": 101}, "k"),
        ({"queries": [{"vector": [1.0] * DIM}], "text": "x"}, "text"),
        ({}, "queries"),
    ],
)
def test_bad_arguments_are_named_and_cost_one_request(db, args, named):
    clock = Clock()
    metered = Principal("alice", read=("shared",), limits=Limits(requests_per_minute=500))
    limiter = RateLimiter(clock)
    s = server(db, metered, limiter=limiter)
    got = refusal(call(s, "memory_search_many", {"collection": "m", **args}))
    assert got["error"] == "InvalidArguments" and named in got["message"], got
    assert limiter.take("alice", "requests", 500, 499) == 0.0  # only the call itself was charged


def test_one_bad_vector_refuses_the_whole_batch(db):
    s = server(db)
    result = many(s, [{"vector": [1.0] * DIM}, {"vector": [1.0, 2.0]}])
    assert refusal(result) == one(s, {"vector": [1.0, 2.0]})["structuredContent"]


def test_every_query_costs_one_request(db):
    clock = Clock()
    metered = Principal("alice", read=("shared",), limits=Limits(requests_per_minute=10))
    s = server(db, metered, limiter=RateLimiter(clock))
    query = {"vector": [1.0] * DIM}
    assert len(rows(many(s, [query] * 4))) == 4  # 6 of 10 left
    assert len(rows(many(s, [query] * 6))) == 6  # none left
    got = refusal(one(s, query))
    assert got["error"] == "RateLimited" and got["retry_after_s"] == 6
    clock.t += 30  # five requests are back
    got = refusal(many(s, [query] * 6))  # the arrival takes one, the other five are not there
    assert got["error"] == "RateLimited" and got["retry_after_s"] == 6
    assert len(rows(many(s, [query] * 4))) == 4  # the refused batch took only its arrival


def test_a_batch_larger_than_the_allowance_can_never_fit(db):
    metered = Principal("alice", read=("shared",), limits=Limits(requests_per_minute=3))
    s = server(db, metered, limiter=RateLimiter(Clock()))
    got = refusal(many(s, [{"vector": [1.0] * DIM}] * 4))
    assert got["error"] == "QuotaExceeded" and "retry_after_s" not in got
    assert got["message"] == "4 exceeds the allowance of 3 per minute (requests)"


def test_max_k_applies_to_a_batch_and_the_default_k_too(db):
    small = Principal("alice", read=("shared",), limits=Limits(max_k=5, requests_per_minute=50))
    limiter = RateLimiter(Clock())
    s = server(db, small, limiter=limiter)
    query = {"vector": [1.0] * DIM}
    for extra in ({"k": 6}, {}):  # the default k is 10
        assert refusal(many(s, [query], **extra)) == one(s, query, **extra)["structuredContent"]
    assert len(rows(many(s, [query], k=5))[0]["hits"]) == 5
    refusal(many(s, [query] * 20, k=6))  # refused before the batch is charged, as over HTTP
    # five single and batch calls above, one request each
    assert limiter.take("alice", "requests", 50, 44) == 0.0


def test_every_query_is_answered_from_the_snapshot_the_call_started_on(db):
    """A record written while the batch runs (here by the embedder of the second query) is in no row of it."""
    embed = hash_embedder(DIM)
    target = embed("blood pressure")

    def writing(text: str):
        if text == "second":
            ScopedCollection(db["m"], ALICE).upsert_many([{"id": "late", "vector": target}])
        return target

    s = server(db, embedder=writing)
    got = rows(many(s, [{"text": "first"}, {"text": "second"}, {"vector": target}], k=100))
    assert not any(h["id"] == "late" for row in got for h in row["hits"])
    assert any(
        h["id"] == "late" for h in one(s, {"vector": target}, k=100)["structuredContent"]["hits"]
    )


def test_a_read_only_server_answers_batches(db):
    s = server(db, read_only=True)
    assert rows(many(s, [{"vector": [1.0] * DIM}]))[0]["hits"]


def test_the_batch_tool_takes_every_argument_of_the_single_search():
    tools = {t["name"]: t["inputSchema"]["properties"] for t in TOOLS}
    single, batch = tools["memory_search"], tools["memory_search_many"]
    assert set(batch) == (set(single) - {"text", "vector"}) | {"queries"}
    assert all(batch[name] == single[name] for name in set(single) - {"text", "vector"})
    assert batch["queries"]["items"]["properties"] == {n: single[n] for n in ("text", "vector")}


def holding(tmp_path, texts) -> Database:
    """A collection of Alice's with one record per text, all at one point."""
    d = Database(tmp_path / "large")
    coll = d.create_collection("m", dim=DIM, metric="cosine", scoped=True)
    ScopedCollection(coll, ALICE).upsert_many(
        [{"id": f"r{i}", "vector": [1.0] * DIM, "text": text} for i, text in enumerate(texts)]
    )
    return d


def test_a_reply_too_large_to_send_is_refused_and_the_server_goes_on(tmp_path):
    """Twenty answers of a hundred 20 KB records each would be 80 MB from a request of 2 KB."""
    d = holding(tmp_path, ["x" * 20_000] * 100)
    query = {"vector": [1.0] * DIM}
    args = {"collection": "m", "queries": [query] * 20, "k": 100}
    ask = {"name": "memory_search_many", "arguments": args}
    lines = [
        {"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"protocolVersion": "x"}},
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": ask},
        {"jsonrpc": "2.0", "id": 2, "method": "ping"},
    ]
    out = io.BytesIO()
    McpServer(d, ALICE).serve(
        io.BytesIO(b"".join(json.dumps(m).encode() + b"\n" for m in lines)), out
    )
    sent = out.getvalue().splitlines()
    assert len(sent) == 3 and len(sent[1]) < 1000, [len(line) for line in sent]
    got = refusal(json.loads(sent[1])["result"])
    assert got["error"] == "ReplyTooLarge" and str(mcp.MAX_BATCH_REPLY_BYTES) in got["message"]
    # what fits is still answered, whole
    assert len(rows(many(server(d), [query] * 2, k=100))) == 2
    d.close()


def test_the_reply_limit_counts_the_bytes_that_are_sent(tmp_path, monkeypatch):
    """Quotes, backslashes and characters outside ASCII take more room on the wire than in the record."""
    d = holding(tmp_path, ['"\\ \u00e9 \U0001f600 \n' * 200] * 10)
    s = server(d)
    request = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "memory_search_many",
            "arguments": {"collection": "m", "queries": [{"vector": [1.0] * DIM}] * 3},
        },
    }
    sent = len(McpServer._encode(s.handle(request)))  # noqa: SLF001

    def answered(limit: int) -> bool:
        monkeypatch.setattr(mcp, "MAX_BATCH_REPLY_BYTES", limit)
        return not s.handle(request)["result"]["isError"]

    low, high = 0, 2 * sent
    while low < high:  # the smallest limit that lets the batch through
        mid = (low + high) // 2
        low, high = (low, mid) if answered(mid) else (mid + 1, high)
    assert abs(sent - low) < 300, (sent, low)
    d.close()
