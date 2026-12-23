"""Deletes, erasures and ``mark_used`` count against ``write_records_per_minute`` (L38, T105).

Before: only upserts and promotions were charged, so a caller with a write budget could delete, erase or mark records
as used without limit (each an fsync), over HTTP and MCP.
"""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from annex import Database  # noqa: E402
from annex.authority import Authority, Limits, Principal, RateLimiter, hash_key  # noqa: E402
from annex.mcp import McpServer  # noqa: E402
from annex.server.app import create_app  # noqa: E402

LOOPBACK = ("127.0.0.1", 50000)
COLL = "/v1/collections/m"
DIM = 4
V = [1.0, 0.0, 0.0, 0.0]


class Clock:
    t = 1000.0

    def __call__(self) -> float:
        return self.t


def hdr(who):
    return {"Authorization": f"Bearer key-{who}"}


@pytest.fixture
def env(tmp_path):
    people = [
        Principal("root", admin=True),
        Principal("seeder", write=("s",), read=("s",)),
        Principal("w", write=("s",), read=("s",), limits=Limits(write_records_per_minute=3)),
    ]
    app = create_app(
        Database(tmp_path / "srv"),
        authority=Authority([(p, hash_key(f"key-{p.id}")) for p in people]),
        limiter=RateLimiter(Clock()),
    )
    with TestClient(app, base_url="http://localhost", client=LOOPBACK) as c:
        c.post(
            "/v1/collections",
            json={"name": "m", "dim": DIM, "index": "flat", "metric": "l2"},
            headers=hdr("root"),
        )
        yield c


def seed(c, n):  # written by a principal with no budget
    docs = [{"id": f"d{i}", "vector": V, "scope": "s"} for i in range(n)]
    assert (
        c.post(f"{COLL}/documents", json={"documents": docs}, headers=hdr("seeder")).status_code
        == 200
    )


def test_deletes_are_charged(env):
    seed(env, 6)
    codes = [
        env.delete(f"{COLL}/documents/d{i}?scope=s", headers=hdr("w")).status_code for i in range(5)
    ]
    assert codes[:3] == [204, 204, 204] and codes[3] == 429


def test_an_erasure_is_charged_per_id(env):
    seed(env, 6)
    over = env.post(
        f"{COLL}/erase", json={"ids": [f"d{i}" for i in range(4)], "scope": "s"}, headers=hdr("w")
    )
    assert over.status_code == 429
    ok = env.post(f"{COLL}/erase", json={"ids": ["d0", "d1", "d2"], "scope": "s"}, headers=hdr("w"))
    assert ok.status_code == 200, ok.text


def test_marking_uses_is_charged_per_id(env):
    seed(env, 6)
    body = {"ids": [f"d{i}" for i in range(4)], "session": "x", "scope": "s"}
    assert env.post(f"{COLL}/used", json=body, headers=hdr("w")).status_code == 429


def test_an_mcp_delete_is_charged(tmp_path):
    db = Database(tmp_path / "db")
    db.create_collection("m", dim=DIM, index="flat", metric="l2", scoped=True)
    limiter = RateLimiter(Clock())

    def server(principal):
        s = McpServer(db, principal, limiter=limiter)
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
        req = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": args},
        }
        return s.handle(req)["result"]

    seeder = server(Principal("seeder", write=("s",), read=("s",)))
    for i in range(4):
        assert not call(seeder, "memory_write", collection="m", id=f"x{i}", vector=V, scope="s")[
            "isError"
        ]
    s = server(Principal("w", write=("s",), read=("s",), limits=Limits(write_records_per_minute=2)))
    assert not call(s, "memory_delete", collection="m", id="x0", scope="s")["isError"]
    assert not call(s, "memory_delete", collection="m", id="x1", scope="s")["isError"]
    res = call(s, "memory_delete", collection="m", id="x2", scope="s")
    assert res["isError"] and res["structuredContent"]["error"] == "RateLimited"
