"""Exploits found by red-teaming the HTTP server and the write path (round 8).

Each test reproduces an attack that worked against the engine before its fix:
- protected mode (no API key) trusted anything that looked local: a foreign Host header
  (DNS rebinding from any web page), proxy headers such as X-Forwarded-For: testclient,
  requests relayed by a local reverse proxy, and cross-site Origins;
- request bodies had no size limit;
- NaN fusion weights were accepted;
- metadata nested ~100-4,000 deep was stored, after which every read returning it failed
  (persistent denial of service); NaN metadata was stored and emitted as non-standard JSON;
- /health listed collection names without authentication.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from annex import Database  # noqa: E402
from annex.errors import QueryError, SchemaError  # noqa: E402
from annex.server.app import create_app  # noqa: E402

LOOPBACK = ("127.0.0.1", 50000)


@pytest.fixture
def protected(tmp_path, monkeypatch):
    monkeypatch.delenv("ANNEX_API_KEY", raising=False)
    monkeypatch.setenv("ANNEX_MAX_BODY_BYTES", str(1 << 20))
    app = create_app(Database(tmp_path / "srv"))
    with TestClient(app, base_url="http://localhost", client=LOOPBACK) as c:
        assert (
            c.post("/v1/collections", json={"name": "c", "dim": 2, "index": "flat"}).status_code
            == 201
        )
        c.post("/v1/collections/c/documents", json={"documents": [{"id": "a", "vector": [1, 0]}]})
    return app


@pytest.mark.parametrize(
    "host", ["attacker.example", "attacker.example:8080", "192.168.1.5", "0.0.0.0"]
)
def test_dns_rebinding_is_refused(protected, host):
    """A page on attacker.example rebinds its name to 127.0.0.1: the browser sends that Host."""
    with TestClient(protected, base_url=f"http://{host}", client=LOOPBACK) as c:
        assert c.get("/v1/collections").status_code == 403
        assert c.post("/v1/collections/c/erase", json={"ids": ["a"]}).status_code == 403
    with TestClient(protected, base_url="http://localhost", client=LOOPBACK) as c:
        assert c.get("/v1/collections/c/documents/a").status_code == 200  # nothing was erased


@pytest.mark.parametrize(
    "host", ["localhost", "127.0.0.1", "127.0.0.1:8080", "[::1]:8080", "LOCALHOST."]
)
def test_loopback_hosts_are_served(protected, host):
    with TestClient(protected, base_url=f"http://{host}", client=LOOPBACK) as c:
        assert c.get("/v1/collections").status_code == 200


@pytest.mark.parametrize(
    "header",
    [
        {"X-Forwarded-For": "testclient"},
        {"X-Forwarded-For": "127.0.0.1"},
        {"Forwarded": "for=127.0.0.1"},
        {"X-Real-IP": "127.0.0.1"},
        {"Via": "1.1 nginx"},
    ],
)
def test_relayed_requests_are_refused(protected, header):
    """A same-host reverse proxy makes every remote client look local; proxy headers give it away."""
    with TestClient(protected, base_url="http://localhost", client=LOOPBACK) as c:
        assert c.get("/v1/collections", headers=header).status_code == 403


def test_ipv4_mapped_loopback_peers_are_local(protected):
    for peer in ("::ffff:127.0.0.1", "::1", "127.0.0.2"):
        with TestClient(protected, base_url="http://localhost", client=(peer, 1)) as c:
            assert c.get("/v1/collections").status_code == 200
    with TestClient(protected, base_url="http://localhost", client=("::ffff:10.0.0.1", 1)) as c:
        assert c.get("/v1/collections").status_code == 403


def test_the_peer_must_be_a_loopback_address(protected):
    for peer in ("testclient", "localhost.attacker.example", "10.0.0.1"):
        with TestClient(protected, base_url="http://localhost", client=(peer, 1)) as c:
            assert c.get("/v1/collections").status_code == 403


def test_cross_site_origins_are_refused(protected):
    with TestClient(protected, base_url="http://localhost", client=LOOPBACK) as c:
        evil = {"Origin": "https://evil.example"}
        assert (
            c.post("/v1/collections/c/erase", json={"ids": ["a"]}, headers=evil).status_code == 403
        )
        assert (
            c.get("/v1/collections", headers={"Origin": "http://localhost:3000"}).status_code == 200
        )


def test_a_key_still_works_from_anywhere(tmp_path):
    app = create_app(Database(tmp_path / "k"), api_key="s3cret")
    with TestClient(app, base_url="http://annex.internal", client=("10.1.2.3", 1)) as c:
        assert c.get("/v1/collections").status_code == 401
        assert (
            c.get("/v1/collections", headers={"Authorization": "Bearer s3cret"}).status_code == 200
        )


def test_bodies_over_the_limit_are_refused(protected):
    with TestClient(protected, base_url="http://localhost", client=LOOPBACK) as c:
        big = '{"documents":[{"id":"x","vector":[1,0],"text":"' + "y" * (2 << 20) + '"}]}'
        r = c.post(
            "/v1/collections/c/documents", content=big, headers={"Content-Type": "application/json"}
        )
        assert r.status_code == 413

        def chunks():  # no Content-Length: the limit must hold while streaming
            yield b'{"documents":[{"id":"x","vector":[1,0],"text":"'
            for _ in range(40):
                yield b"y" * 65536
            yield b'"}]}'

        r = c.post(
            "/v1/collections/c/documents",
            content=chunks(),
            headers={"Content-Type": "application/json"},
        )
        assert r.status_code == 413
        assert c.get("/v1/collections/c/documents/x").status_code == 404


def test_health_does_not_list_collections(protected):
    with TestClient(protected, base_url="http://attacker.example", client=("203.0.113.9", 1)) as c:
        body = c.get("/health").json()
        assert body["status"] == "ok" and "collections" not in body


def test_nan_fusion_weights_are_refused(protected, tmp_path):
    with TestClient(protected, base_url="http://localhost", client=LOOPBACK) as c:
        raw = '{"vector":[1,0],"k":1,"weights":[NaN,1]}'
        r = c.post(
            "/v1/collections/c/search", content=raw, headers={"Content-Type": "application/json"}
        )
        assert r.status_code == 422
    coll = Database(tmp_path / "lib").create_collection("c", dim=2)
    coll.upsert("a", np.array([1.0, 0.0]))
    for bad in ([float("nan"), 1.0], [1.0, float("inf")], [-1.0, 1.0], [1.0], ["x", 1.0]):
        with pytest.raises(QueryError):
            coll.search(np.array([1.0, 0.0]), k=1, weights=bad)


def _nested(depth: int) -> dict:
    out: dict = {"leaf": 1}
    for _ in range(depth - 1):
        out = {"x": out}
    return out


def _nested_list(depth: int) -> list:
    out: list = [1]
    for _ in range(depth - 1):
        out = [out]
    return out


def test_deep_metadata_is_refused_before_it_can_poison_reads(protected, tmp_path):
    coll = Database(tmp_path / "lib").create_collection("c", dim=2)
    coll.upsert("ok", np.array([1.0, 0.0]), _nested(32))
    with pytest.raises(SchemaError):
        coll.upsert("deep", np.array([1.0, 0.0]), _nested(33))
    with pytest.raises(SchemaError):
        coll.upsert("lists", np.array([1.0, 0.0]), {"a": _nested_list(33)})
    with TestClient(protected, base_url="http://localhost", client=LOOPBACK) as c:
        raw = (
            '{"documents":[{"id":"p","vector":[1,1],"metadata":'
            + '{"x":' * 500
            + "1"
            + "}" * 500
            + "}]}"
        )
        r = c.post(
            "/v1/collections/c/documents", content=raw, headers={"Content-Type": "application/json"}
        )
        assert r.status_code == 400
        assert (
            c.post("/v1/collections/c/search", json={"vector": [1, 1], "k": 5}).status_code == 200
        )
        assert c.get("/v1/collections/c").status_code == 200


def test_non_strict_json_metadata_and_oversize_text_are_refused(tmp_path):
    coll = Database(tmp_path / "lib").create_collection("c", dim=2)
    v = np.array([1.0, 0.0])
    for meta in ({"a": float("nan")}, {"a": float("inf")}, {"a": [float("-inf")]}):
        with pytest.raises(SchemaError):
            coll.upsert("n", v, meta)
    with pytest.raises(SchemaError):
        coll.upsert("t", v, {}, text="w" * ((1 << 20) + 1))
    with pytest.raises(SchemaError):
        coll.upsert("m", v, {"blob": "z" * (1 << 20)})
    with pytest.raises(SchemaError):
        coll.upsert_many([{"id": "l", "vector": v, "metadata": ["not", "an", "object"]}])
    coll.upsert_many(
        [{"id": "none", "vector": v, "metadata": None}]
    )  # None still means "no metadata"
    assert coll.get("none").metadata == {}


def _raft_app(tmp_path):
    from annex.cluster import InProcessTransport, RaftNode, RaftService
    from annex.cluster.state_machine import CollectionStateMachine

    db = Database(tmp_path / "raft")
    machine = CollectionStateMachine(db.create_collection("c", dim=4))
    node = RaftNode(
        "n1",
        ["n1", "n2"],
        seed=5,
        apply_fn=machine,
        snapshot_fn=machine.snapshot,
        restore_fn=machine.restore,
    )
    return create_app(db, api_key="k", raft=RaftService(node, InProcessTransport())), node


def _vote(**payload):
    body = {"term": 1, "candidate_id": "n2", "last_log_index": 0, "last_log_term": 0, **payload}
    return {"src": "n2", "dst": "n1", "kind": "RequestVote", "payload": body}


@pytest.mark.parametrize(
    "envelope",
    [
        _vote(term="100"),
        _vote(term=10**30),
        _vote(term=-1),
        _vote(term=True),
        _vote(candidate_id=7),
        {"dst": "n1", "kind": "RequestVote", "payload": _vote()["payload"]},
        {**_vote(), "payload": [1, 2]},
        {**_vote(), "kind": ["RequestVote"]},
        {
            "src": "n2",
            "dst": "n1",
            "kind": "AppendEntries",
            "payload": {
                "term": 1,
                "leader_id": "n2",
                "prev_log_index": 0,
                "prev_log_term": 0,
                "entries": [{"index": 1}],
                "leader_commit": 0,
            },
        },
    ],
)
def test_malformed_raft_envelopes_are_refused_without_harm(tmp_path, envelope):
    app, node = _raft_app(tmp_path)
    auth = {"Authorization": "Bearer k"}
    with TestClient(app, base_url="http://localhost", client=LOOPBACK) as c:
        assert c.post("/v1/raft/message", json=envelope, headers=auth).status_code == 400
        assert node.current_term == 0
        ok = c.post("/v1/raft/message", json=_vote(term=3), headers=auth)
        assert ok.status_code == 200 and node.current_term == 3


def test_query_text_is_capped(protected, tmp_path):
    coll = Database(tmp_path / "lib").create_collection("c", dim=2)
    coll.upsert("a", np.array([1.0, 0.0]), {}, text="hello world")
    assert coll.search(None, text="hello " * 1000, k=1).hits
    with pytest.raises(QueryError):
        coll.search(None, text="hello " * 20000, k=1)
    with TestClient(protected, base_url="http://localhost", client=LOOPBACK) as c:
        r = c.post("/v1/collections/c/search", json={"text": "x " * 40000, "k": 1})
        assert r.status_code == 422
