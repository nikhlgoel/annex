"""Client input at the edges: a filter, a collection configuration, a command-line argument and a
peer's Raft message are all untrusted, and each must be refused with a client error, never a 5xx or a
Python traceback.  Each test here failed on the code before the fix."""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from annex import Database
from annex.errors import ClusterError, QueryError
from annex.query.filter import MAX_DEPTH, compile_filter

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from annex.server.app import create_app  # noqa: E402

LOCAL = {
    "base_url": "http://localhost",
    "client": ("127.0.0.1", 50000),
    "raise_server_exceptions": False,  # a crashing handler must show up as the 500 a client sees
}


# ------------------------------------------------------------------------ filters: operands
MALFORMED = [
    {"$and": 5},
    {"$and": None},
    {"$and": "ab"},
    {"$and": {"a": 1}},
    {"$or": 5},
    {"$or": "ab"},
    {"$or": {"a": 1}},
    {"$not": 5},
    {"$not": [1]},
    {"$nor": [{"a": 1}]},
    {"a": {"$in": 5}},
    {"a": {"$nin": "x"}},
    {"a": {"$between": 5}},
    {"a": {"$between": [1]}},
    {"a": {"$regex": 5}},
    {"a": {"$bogus": 1}},
    {"$and": [{"$or": 5}]},
    {1: 2},
]


@pytest.mark.parametrize("spec", MALFORMED, ids=lambda s: repr(s)[:40])
def test_a_malformed_filter_is_a_query_error(spec):
    with pytest.raises(QueryError):
        compile_filter(spec)


def nested(op: str, depth: int) -> dict:
    spec: dict = {"a": 1}
    for _ in range(depth):
        spec = {op: spec} if op == "$not" else {op: [spec]}
    return spec


def post_deep_filter(client, op: str, depth: int):
    """Send ``nested(op, depth)`` as text: the client's own JSON encoder cannot go this deep before Python 3.12."""
    head, tail = ('{"$not":', "}") if op == "$not" else ('{"' + op + '":[', "]}")
    spec = head * depth + '{"a":1}' + tail * depth
    body = '{"vector":[1,0,0,0],"filter":' + spec + "}"
    return client.post(
        "/v1/collections/c/search", content=body, headers={"content-type": "application/json"}
    )


@pytest.mark.parametrize("op", ["$and", "$or", "$not"])
def test_filter_nesting_is_bounded(op):
    assert compile_filter(nested(op, MAX_DEPTH))({"a": 1}) is not None  # real depth is fine
    for depth in (MAX_DEPTH + 1, 600, 1000, 5000):
        with pytest.raises(QueryError, match="nested"):
            compile_filter(nested(op, depth))


# ------------------------------------------------------------------------ filters over HTTP
@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(Database(tmp_path / "srv")), **LOCAL) as c:
        assert c.post("/v1/collections", json={"name": "c", "dim": 4}).status_code == 201
        yield c


@pytest.mark.parametrize(
    "spec", MALFORMED[:-1], ids=lambda s: repr(s)[:40]
)  # JSON keys are strings
def test_http_search_with_a_malformed_filter_is_a_400(client, spec):
    r = client.post("/v1/collections/c/search", json={"vector": [1, 0, 0, 0], "filter": spec})
    assert r.status_code == 400, r.text
    assert r.json()["error"] == "QueryError"


@pytest.mark.parametrize("op", ["$and", "$or", "$not"])
@pytest.mark.parametrize("depth", [MAX_DEPTH + 1, 600, 1000])
def test_http_search_with_a_deep_filter_is_a_400(client, op, depth):
    r = post_deep_filter(client, op, depth)
    assert r.status_code == 400, r.text[:200]
    # Python 3.10 and 3.11 cannot parse the deepest of these, so the body is refused before the filter is read
    assert r.json()["error"] in ("QueryError", "ValidationError")
    if depth == MAX_DEPTH + 1:
        assert r.json()["error"] == "QueryError"


@pytest.mark.parametrize("op", ["$and", "$not"])
def test_http_body_of_extreme_depth_is_refused(client, op):
    # whether the JSON parser gives up first depends on the interpreter and the size of its stack
    r = post_deep_filter(client, op, 100_000)
    assert r.status_code == 400, r.text[:200]
    assert r.json()["error"] in ("QueryError", "ValidationError")


def test_http_body_too_deep_to_parse_is_refused_like_any_other_bad_request(client, monkeypatch):
    async def gives_up(self):
        raise RecursionError("maximum recursion depth exceeded while decoding a JSON document")

    monkeypatch.setattr("starlette.requests.Request.json", gives_up)
    r = post_deep_filter(client, "$not", 1)
    assert r.status_code == 400, r.text[:200]
    assert r.json() == {"error": "ValidationError", "detail": "request body is nested too deeply"}


# ------------------------------------------------------------------------ create: conflicts
def test_creating_an_existing_collection_with_another_configuration_is_a_409(client):
    same = {"name": "same", "dim": 4, "metric": "l2", "index": "flat"}
    first = client.post("/v1/collections", json=same)
    assert first.status_code == 201
    assert client.post("/v1/collections", json=same).status_code == 201  # idempotent: same request
    for change in ({"dim": 8}, {"metric": "dot"}, {"index": "hnsw"}, {"enable_text_index": False}):
        r = client.post("/v1/collections", json={**same, **change})
        assert r.status_code == 409, (change, r.text)
        assert r.json()["error"] == "ConflictError"
        assert "already exists" in r.json()["detail"]
    held = client.get("/v1/collections/same").json()["config"]
    assert (held["dim"], held["metric"], held["index"]) == (4, "l2", "flat")  # nothing was changed


# ------------------------------------------------------------------------ command line
def run_cli(*args: str, cwd: Path) -> subprocess.CompletedProcess:
    import annex

    env = dict(os.environ, PYTHONPATH=str(Path(annex.__file__).parent.parent), NO_COLOR="1")
    return subprocess.run(
        [sys.executable, "-m", "annex.cli", *args],
        capture_output=True,
        text=True,
        cwd=cwd,
        env=env,
        timeout=120,
    )


CLI_REFUSALS = {
    "query on a missing collection": ["query", "ghost", "--text", "x"],
    "a bad metric": ["create", "m", "--dim", "4", "--metric", "foo"],
    "the metric ip": ["create", "m", "--dim", "4", "--metric", "ip"],
    "a bad index": ["create", "m", "--dim", "4", "--index", "foo"],
    "dim 0": ["create", "m", "--dim", "0"],
    "dim -1": ["create", "m", "--dim", "-1"],
    "a name that escapes the directory": ["create", "../x", "--dim", "4"],
    "a malformed filter": ["query", "m", "--vector", "[1,0,0,0]", "--filter", "{not json"],
    "a filter that is not a filter": [
        "query",
        "m",
        "--vector",
        "[1,0,0,0]",
        "--filter",
        '{"$and": 5}',
    ],
    "a bad import metric": ["import", "m", "nofile.jsonl", "--metric", "ip"],
}


@pytest.mark.parametrize("name", list(CLI_REFUSALS))
def test_a_bad_command_line_prints_an_error_not_a_traceback(tmp_path, name):
    data = ["--data", str(tmp_path / "db")]
    # `m` exists for the commands that need it
    assert run_cli("create", "m", "--dim", "4", *data, cwd=tmp_path).returncode == 0
    r = run_cli(*CLI_REFUSALS[name], *data, cwd=tmp_path)
    assert r.returncode != 0, r.stdout
    assert r.stderr.startswith("error: "), r.stderr
    assert "Traceback" not in r.stderr + r.stdout
    assert not (tmp_path / "x").exists()


# ------------------------------------------------------------------------ cluster endpoint
JSON = {"content-type": "application/json"}


def raft_app(tmp_path):
    from annex.cluster import InProcessTransport, RaftNode, RaftService
    from annex.cluster.state_machine import CollectionStateMachine

    db = Database(tmp_path / "n1")
    machine = CollectionStateMachine(db.create_collection("c", dim=4))
    node = RaftNode(
        "n1",
        ["n1", "n2", "n3"],
        seed=5,
        apply_fn=machine,
        snapshot_fn=machine.snapshot,
        restore_fn=machine.restore,
    )
    service = RaftService(node, InProcessTransport())
    return create_app(db, raft=service, allow_unauthenticated=True), service, machine


def append(*commands, term=1, leader_commit=0):
    entries = [{"term": 1, "index": i + 1, "command": c} for i, c in enumerate(commands)]
    payload = {
        "term": term,
        "leader_id": "n2",
        "prev_log_index": 0,
        "prev_log_term": 0,
        "entries": entries,
        "leader_commit": leader_commit,
    }
    return {"src": "n2", "dst": "n1", "kind": "AppendEntries", "payload": payload}


def snapshot(data, members=("n1", "n2")):
    payload = {
        "term": 2,
        "leader_id": "n2",
        "last_included_index": 5,
        "last_included_term": 1,
        "members": list(members),
        "data": data,
    }
    return {"src": "n2", "dst": "n1", "kind": "InstallSnapshot", "payload": payload}


HOSTILE_ENVELOPES = {
    "membership that is an int": append({"__members__": 5}),
    "membership that is a list of lists": append({"__members__": [["x"]]}),
    "membership with a null": append({"__members__": None}),
    "membership with extra keys": append({"__members__": ["n1"], "op": "upsert"}),
    "a command that is a string": append("x"),
    "a command that is null": append(None),
    "a command with no op": append({"id": "a"}),
    "an unknown op": append({"op": "drop_everything"}),
    "an upsert with no vector": append({"op": "upsert", "id": "a"}),
    "an upsert with a string vector": append({"op": "upsert", "id": "a", "vector": "abc"}),
    "an upsert with a NaN vector": append({"op": "upsert", "id": "a", "vector": [float("nan")]}),
    "an erase of a non-list": append({"op": "erase", "ids": 5}),
    "a delete without an id": append({"op": "delete"}),
    "a snapshot that is an int": snapshot(5),
    "a snapshot whose documents are not a list": snapshot({"documents": 5}),
    "a snapshot document with no vector": snapshot({"documents": [{"id": "a"}]}),
    "a snapshot whose erased is an int": snapshot({"erased": 5}),
    "snapshot members that are lists": snapshot(None, members=[["x"]]),
}


@pytest.mark.parametrize("name", list(HOSTILE_ENVELOPES))
def test_a_hostile_raft_message_is_a_400_and_changes_nothing(tmp_path, name):
    app, service, machine = raft_app(tmp_path)
    with TestClient(app, **LOCAL) as c:
        # NaN is not JSON, but Python's own encoder writes it and many decoders accept it
        r = c.post("/v1/raft/message", content=json.dumps(HOSTILE_ENVELOPES[name]), headers=JSON)
        assert r.status_code == 400, (r.status_code, r.text[:200])
        assert r.json()["error"] == "ClusterError"
        assert service.node.log == [] and service.node.members == ["n1", "n2", "n3"]
        assert machine.applied == 0
        # the replica still answers the next, honest message
        vote = {
            "src": "n2",
            "dst": "n1",
            "kind": "RequestVote",
            "payload": {"term": 2, "candidate_id": "n2", "last_log_index": 0, "last_log_term": 0},
        }
        assert c.post("/v1/raft/message", json=vote).status_code == 200


@pytest.mark.parametrize("body", [None, [["x"]], 5, "x", []])
def test_a_raft_body_that_is_not_an_object_is_a_4xx(tmp_path, body):
    app, _, _ = raft_app(tmp_path)
    with TestClient(app, **LOCAL) as c:
        assert 400 <= c.post("/v1/raft/message", json=body).status_code < 500


def test_honest_replicated_commands_still_decode_and_apply(tmp_path):
    app, service, machine = raft_app(tmp_path)
    good = append(
        {"op": "upsert", "id": "a", "vector": [1, 0, 0, 0], "metadata": {"k": 1}, "text": "t"},
        {"op": "delete", "id": "a"},
        {"op": "erase", "ids": ["a"]},
        {"op": "noop", "i": 3},
        {"__members__": ["n1", "n2", "n3", "n4"]},
        leader_commit=4,
    )
    with TestClient(app, **LOCAL) as c:
        r = c.post("/v1/raft/message", json=good)
        assert r.status_code == 200, r.text
    assert machine.applied == 4 and service.node.members == ["n1", "n2", "n3", "n4"]


def test_the_state_machine_refuses_a_command_it_cannot_apply(tmp_path):
    _, _, machine = raft_app(tmp_path)
    for bad in ("x", None, {"op": "nope"}, {"op": "upsert", "id": "a"}, {"op": "erase", "ids": 5}):
        with pytest.raises(ClusterError):
            machine.apply(bad)
    assert machine.applied == 0


# ------------------------------------------------------------------------ the rest of the contract
def test_the_cli_refuses_to_describe_another_collection_as_the_one_asked_for(tmp_path):
    data = ["--data", str(tmp_path / "db")]
    assert run_cli("create", "m", "--dim", "4", *data, cwd=tmp_path).returncode == 0
    again = run_cli("create", "m", "--dim", "4", *data, cwd=tmp_path)
    assert again.returncode == 0 and "exists" in again.stdout
    r = run_cli("create", "m", "--dim", "8", *data, cwd=tmp_path)
    assert r.returncode != 0 and r.stderr.startswith("error: ")
    assert "already exists" in r.stderr and "created" not in r.stdout


def test_an_unexpected_error_in_a_tool_keeps_the_tools_error_shape(tmp_path, monkeypatch):
    """No MCP tool takes a metric (collections are made by the library, the CLI or HTTP, which refuse
    a bad one), so a stray ``ValueError`` such as "'ip' is not a valid Metric" can only come from
    below.  Whatever it is, the client gets the tool's own error result and none of its text."""
    from annex.authority import Principal
    from annex.mcp import McpServer

    db = Database(tmp_path / "db")
    db.create_collection("m", dim=4, index="flat", metric="l2", scoped=True)

    def broken(name, **_kw):
        raise ValueError("'ip' is not a valid Metric")

    monkeypatch.setattr(db, "open_collection", broken)
    alice = Principal("alice", write=("user:alice",), read=("user:alice",))
    s = McpServer(db, alice)
    s.handle(
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "x"}}
    )
    reply = s.handle(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "memory_get", "arguments": {"collection": "m", "id": "a"}},
        }
    )
    assert "error" not in reply  # not a protocol failure: the tool reports its own
    result = reply["result"]
    assert result["isError"] is True
    assert "Metric" not in json.dumps(result) and "Traceback" not in json.dumps(result)


def test_random_operator_arguments_are_a_query_error_or_a_filter():
    """Whatever JSON sits under an operator, compiling and evaluating it ends in QueryError or an
    answer; anything else would be a 500 over HTTP."""
    import random

    rng = random.Random(7)
    leaves = [None, True, 0, -3, 2.5, "s", "", [], {}, [1, 2], ["a", "b"], {"a": 1}, [[1]], [None]]
    ops = ["$and", "$or", "$not", "$eq", "$ne", "$gt", "$gte", "$lt", "$lte", "$in", "$nin"] + [
        "$contains", "$regex", "$between", "$exists", "$bogus", "a", "b.c",
    ]  # fmt: skip

    def value(depth: int):
        if depth == 0 or rng.random() < 0.4:
            return rng.choice(leaves)
        if rng.random() < 0.5:
            return [value(depth - 1) for _ in range(rng.randint(0, 3))]
        return {rng.choice(ops): value(depth - 1) for _ in range(rng.randint(0, 2))}

    docs = [{}, {"a": 1}, {"a": "s", "b": {"c": [1, 2]}}, {"a": None}, {"a": [1, 2], "b": 2.5}]
    compiled = 0
    for _ in range(3000):
        spec = {rng.choice(ops): value(3) for _ in range(rng.randint(1, 3))}
        try:
            f = compile_filter(spec)
        except QueryError:
            continue
        compiled += 1
        for doc in docs:
            with contextlib.suppress(QueryError):
                f(doc)
    assert compiled > 100  # the generator reaches real filters, not only refusals


# ------------------------------------------------------------------------ library: config names
@pytest.mark.parametrize("kw", [{"metric": "ip"}, {"metric": "COSINE "}, {"index": "bogus"}])
def test_an_unknown_metric_or_index_kind_is_a_config_error(tmp_path, kw):
    # Before the fix this was a bare ValueError from the enum, so every caller that maps the
    # project's errors (HTTP, CLI, MCP) had to know about it separately.
    from annex.errors import ConfigError

    with Database(tmp_path / "db") as db:
        with pytest.raises(ConfigError, match="metrics: .*index kinds: "):
            db.create_collection("c", 4, **kw)
        assert db.list_collections() == []


@pytest.mark.parametrize(
    "args",
    [["list"], ["query", "c", "--text", "x"], ["stats"], ["vacuum", "c"], ["erase", "c", "a"]],
)
def test_a_command_on_a_missing_database_refuses_and_creates_nothing(tmp_path, args):
    # Before the fix `annex query` on a mistyped --data printed "no such collection" and left an empty
    # database directory behind.
    missing = tmp_path / "typo"
    r = run_cli(*args, "--data", str(missing), cwd=tmp_path)
    assert r.returncode == 1, r.stdout
    assert r.stderr.startswith("error: no database at"), r.stderr
    assert not missing.exists()
