"""The HTTP API as an AI client meets it: tool calls with hostile or careless arguments.

Everything runs inside a fresh temporary sandbox; destructive cases can only reach the sandbox.

H1 path traversal in collection names (Python API and HTTP)
H2 authentication when ANNEX_API_KEY is unset
H3 document ids that are URLs (common for RAG sources) round-tripped through the id-in-path routes
   (Starlette's TestClient decodes paths twice, so an id containing a literal "%2F" fails here but
   round-trips through a real uvicorn server)
H4 oversized and malformed bodies: status codes (4xx expected, never 500), size limits, and whether a
   batch with one bad document is applied partially
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

os.environ.pop("ANNEX_API_KEY", None)

from fastapi.testclient import TestClient  # noqa: E402

from annex import Database  # noqa: E402
from annex.server.app import create_app  # noqa: E402

DIM = 8


def sandbox():
    root = Path(tempfile.mkdtemp(prefix="annex-h-", dir=os.environ.get("ANNEX_SANDBOX")))
    (root / "outer" / "data").mkdir(parents=True)
    (root / "outer" / "precious.txt").write_text("must survive")
    (root / "victim").mkdir()
    (root / "victim" / "keep.txt").write_text("must survive")
    return root


def h1():
    out = {}
    root = sandbox()
    db = Database(root / "outer" / "data")
    for name in ("../../victim", str(root / "victim")):
        try:
            db.drop_collection(name)
            out[
                f"python drop_collection({name if not name.startswith('/') else '<absolute path>'})"
            ] = "DELETED " + ("victim dir" if not (root / "victim").exists() else "?")
        except Exception as e:  # noqa: BLE001
            out[
                f"python drop_collection({name if not name.startswith('/') else '<absolute path>'})"
            ] = f"rejected: {type(e).__name__}"
        (root / "victim").mkdir(exist_ok=True)
        (root / "victim" / "keep.txt").write_text("must survive")
    try:
        db.create_collection("..", dim=DIM)
        out["python create_collection('..')"] = "accepted"
    except Exception as e:  # noqa: BLE001
        out["python create_collection('..')"] = f"rejected: {type(e).__name__}"

    root = sandbox()
    client = TestClient(
        create_app(Database(root / "outer" / "data")), raise_server_exceptions=False
    )
    for raw in ("%2E%2E", "..", "%2e%2e"):
        r = client.delete(f"/v1/collections/{raw}")
        alive = (root / "outer").exists() and (root / "outer" / "precious.txt").exists()
        out[f"HTTP DELETE /v1/collections/{raw}"] = (
            f"status {r.status_code}; parent of data dir {'intact' if alive else 'DELETED'}"
        )
        if not alive:
            (root / "outer" / "data").mkdir(parents=True, exist_ok=True)
            (root / "outer" / "precious.txt").write_text("must survive")
            client = TestClient(
                create_app(Database(root / "outer" / "data")), raise_server_exceptions=False
            )
    return out


def h2():
    root = sandbox()
    client = TestClient(
        create_app(Database(root / "outer" / "data")), raise_server_exceptions=False
    )
    r = client.post("/v1/collections", json={"name": "c", "dim": DIM})
    return {"create collection with no credentials, no key configured": f"status {r.status_code}"}


def h3():
    out = {}
    root = sandbox()
    client = TestClient(
        create_app(Database(root / "outer" / "data")), raise_server_exceptions=False
    )
    client.post("/v1/collections", json={"name": "c", "dim": DIM})
    for doc_id in ("https://example.com/a/b?x=1#frag", "a/b", "a%2Fb", "..", "id with spaces"):
        r = client.post(
            "/v1/collections/c/documents",
            json={"documents": [{"id": doc_id, "vector": [0.1] * DIM}]},
        )
        if r.status_code >= 400:
            out[doc_id] = f"upsert rejected {r.status_code}"
            continue
        from urllib.parse import quote

        g = client.get(f"/v1/collections/c/documents/{quote(doc_id, safe='')}")
        d = client.delete(f"/v1/collections/c/documents/{quote(doc_id, safe='')}")
        out[doc_id] = f"upsert {r.status_code}; get {g.status_code}; delete {d.status_code}"
    return out


def h4():
    out = {}
    root = sandbox()
    client = TestClient(
        create_app(Database(root / "outer" / "data")), raise_server_exceptions=False
    )
    client.post("/v1/collections", json={"name": "c", "dim": DIM})
    cases = {
        "wrong dimension": {"documents": [{"id": "x", "vector": [0.1] * (DIM + 1)}]},
        "NaN as string": {"documents": [{"id": "x", "vector": ["NaN"] * DIM}]},
        "vector of strings": {"documents": [{"id": "x", "vector": ["a"] * DIM}]},
        "nested vector": {"documents": [{"id": "x", "vector": [[0.1] * DIM]}]},
        "200k documents in one call (~20 MB)": {
            "documents": [{"id": f"d{i}", "vector": [0.1] * DIM} for i in range(200_000)]
        },
    }
    for name, body in cases.items():
        data = json.dumps(body)
        r = client.post(
            "/v1/collections/c/documents",
            content=data,
            headers={"content-type": "application/json"},
        )
        out[f"upsert: {name}"] = f"status {r.status_code} ({len(data) / 1e6:.1f} MB body)"
    bad_mid = {
        "documents": [
            {"id": "p1", "vector": [0.1] * DIM},
            {"id": "p2", "vector": [0.1] * (DIM - 1)},
            {"id": "p3", "vector": [0.1] * DIM},
        ]
    }
    r = client.post("/v1/collections/c/documents", json=bad_mid)
    kept = [
        i
        for i in ("p1", "p2", "p3")
        if client.get(f"/v1/collections/c/documents/{i}").status_code == 200
    ]
    out["upsert: batch with one bad document in the middle"] = (
        f"status {r.status_code}; persisted {kept or 'none'}"
    )
    seed = [{"id": f"s{i}", "vector": [0.1 + i] * DIM, "metadata": {"x": i}} for i in range(5)]
    client.post(
        "/v1/collections/c/documents", json={"documents": seed}
    )  # searches below run on data
    for name, body in {
        "k = 10**9": {"vector": [0.1] * DIM, "k": 10**9},
        "k = -1": {"vector": [0.1] * DIM, "k": -1},
        "unknown filter field": {"vector": [0.1] * DIM, "k": 3, "filter": {"no_such_field": 1}},
        "filter operator typo": {"vector": [0.1] * DIM, "k": 3, "filter": {"x": {"$gtt": 1}}},
        "query all zeros (cosine)": {"vector": [0.0] * DIM, "k": 3},
    }.items():
        r = client.post("/v1/collections/c/search", json=body)
        detail = r.text[:90].replace("\n", " ")
        out[f"search: {name}"] = f"status {r.status_code} {detail}"
    return out


if __name__ == "__main__":
    for title, fn in (("H1", h1), ("H2", h2), ("H3", h3), ("H4", h4)):
        for k, v in fn().items():
            print(f"{title} {k:58s} -> {v}")
