"""``POST /v1/collections/{name}/search_many``: a batch on one snapshot, open servers only (T102, L45)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from annex import Database  # noqa: E402
from annex.authority import Authority, Principal, hash_key  # noqa: E402
from annex.server.app import create_app  # noqa: E402

LOCAL = {"base_url": "http://localhost", "client": ("127.0.0.1", 50000)}
DIM = 6


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("ANNEX_API_KEY", raising=False)
    monkeypatch.delenv("ANNEX_PRINCIPALS", raising=False)


@pytest.fixture
def seeded(tmp_path):
    rng = np.random.default_rng(1)
    vecs = rng.normal(size=(300, DIM)).astype(np.float32)
    with TestClient(create_app(Database(tmp_path / "srv")), **LOCAL) as c:
        c.post("/v1/collections", json={"name": "docs", "dim": DIM, "metric": "cosine"})
        docs = [
            {"id": f"d{i}", "vector": vecs[i].tolist(), "metadata": {"g": i % 3}}
            for i in range(300)
        ]
        assert c.post("/v1/collections/docs/documents", json={"documents": docs}).status_code == 200
        yield c, vecs


def test_each_row_equals_the_single_search(seeded):
    c, vecs = seeded
    queries = vecs[:5] + 0.01
    body = c.post(
        "/v1/collections/docs/search_many", json={"vectors": queries.tolist(), "k": 4}
    ).json()
    assert len(body["ids"]) == 5 and body["plan"]["queries"] == 5
    for i, q in enumerate(queries):
        one = c.post(
            "/v1/collections/docs/search", json={"vector": q.tolist(), "k": 4, "explain": False}
        ).json()
        assert body["ids"][i] == [h["id"] for h in one["hits"]]
        assert body["scores"][i] == [h["score"] for h in one["hits"]]
        assert body["versions"][i] == [h["version"] for h in one["hits"]]


def test_a_filter_is_applied(seeded):
    c, vecs = seeded
    body = c.post(
        "/v1/collections/docs/search_many",
        json={"vectors": vecs[:3].tolist(), "k": 5, "filter": {"g": 1}},
    ).json()
    assert all(int(i[1:]) % 3 == 1 for row in body["ids"] for i in row)


@pytest.mark.parametrize(
    "payload",
    [
        {"vectors": []},
        {"vectors": [[1, 2, 3]]},  # wrong dimension: a query error, 400
        {"vectors": [[1.0] * DIM] * 1001},  # over the batch cap: 422
        {"vectors": [[1.0] * DIM], "k": 0},
        '{"vectors": [[NaN, 1, 1, 1, 1, 1]]}',  # JSON text a client library would refuse to write
        {"vectors": "text"},
    ],
)
def test_bad_batches_are_refused(seeded, payload):
    c, _ = seeded
    if isinstance(payload, str):
        r = c.post(
            "/v1/collections/docs/search_many",
            content=payload,
            headers={"Content-Type": "application/json"},
        )
    else:
        r = c.post("/v1/collections/docs/search_many", json=payload)
    assert r.status_code in (400, 422), r.text


def test_a_missing_collection_is_404(seeded):
    c, _ = seeded
    assert (
        c.post("/v1/collections/ghost/search_many", json={"vectors": [[1.0] * DIM]}).status_code
        == 404
    )


def test_a_principals_file_scopes_the_batch_instead_of_refusing_it(tmp_path):
    # L45 closed: a batch under a principals file is scoped per query (tests/test_scoped_search_many.py has the detail)
    authority = Authority([(Principal("root", admin=True), hash_key("key-root"))])
    with TestClient(create_app(Database(tmp_path / "srv"), authority=authority), **LOCAL) as c:
        h = {"Authorization": "Bearer key-root"}
        c.post("/v1/collections", json={"name": "m", "dim": DIM}, headers=h)
        r = c.post("/v1/collections/m/search_many", json={"vectors": [[1.0] * DIM]}, headers=h)
        assert r.status_code == 200 and r.json()["ids"] == [[]]
        # authority-only fields are still refused on an open server
    with TestClient(create_app(Database(tmp_path / "open")), **LOCAL) as c:
        c.post("/v1/collections", json={"name": "m", "dim": DIM})
        r = c.post(
            "/v1/collections/m/search_many",
            json={"vectors": [[1.0] * DIM], "scopes": ["user:alice"]},
        )
        assert r.status_code == 400 and "principals file" in r.text
