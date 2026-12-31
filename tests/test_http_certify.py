"""Certified search and verification over HTTP, and hostile bodies against the two endpoints: never a 5xx."""

from __future__ import annotations

import copy

import numpy as np
import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from annex import Database  # noqa: E402
from annex.server.app import create_app  # noqa: E402

LOCAL = {"base_url": "http://localhost", "client": ("127.0.0.1", 50000)}


@pytest.fixture
def client(tmp_path):
    app = create_app(Database(tmp_path / "srv"))
    with TestClient(app, raise_server_exceptions=False, **LOCAL) as c:
        c.post("/v1/collections", json={"name": "docs", "dim": 6, "metric": "l2", "index": "flat"})
        rng = np.random.default_rng(4)
        docs = [
            {"id": f"d{i}", "vector": rng.normal(size=6).tolist(), "metadata": {"g": i % 3}}
            for i in range(80)
        ]
        c.post("/v1/collections/docs/documents", json={"documents": docs})
        yield c


Q = np.random.default_rng(9).normal(size=6).tolist()


def test_a_certified_search_returns_a_certificate_the_server_can_verify(client):
    r = client.post("/v1/collections/docs/search", json={"vector": Q, "k": 5, "certify": True})
    assert r.status_code == 200
    cert = r.json()["certificate"]
    assert cert["claim"] == "exact_top_k" and len(cert["hits"]) == 5
    v = client.post("/v1/collections/docs/verify", json={"certificate": cert, "vector": Q})
    assert v.status_code == 200 and v.json()["ok"] is True
    assert (
        client.post("/v1/collections/docs/search", json={"vector": Q, "k": 5}).json()["certificate"]
        is None
    )


def test_a_tampered_certificate_is_reported_not_an_error(client):
    cert = client.post(
        "/v1/collections/docs/search", json={"vector": Q, "k": 5, "certify": True}
    ).json()["certificate"]
    bad = copy.deepcopy(cert)
    bad["hits"] = [bad["hits"][0]] * 5
    r = client.post("/v1/collections/docs/verify", json={"certificate": bad, "vector": Q})
    assert r.status_code == 200 and r.json()["ok"] is False


def test_certify_with_neither_vector_nor_text_is_a_400(client):
    r = client.post("/v1/collections/docs/search", json={"k": 3, "certify": True})
    assert r.status_code == 400


HOSTILE = [
    None,
    [],
    {},
    "",
    "x" * 5000,
    -1,
    0,
    10**30,
    1e308,
    True,
    [[1]],
    {"a": {"b": [1]}},
    "ü\x00",
    float("1e5"),
]


@pytest.mark.parametrize(
    "field", ["vector", "k", "filter", "certify", "ef", "text", "weights", "strict"]
)
def test_hostile_search_fields_never_give_a_5xx(client, field):
    for bad in HOSTILE:
        body = {"vector": Q, "k": 3, "certify": True}
        body[field] = bad
        r = client.post("/v1/collections/docs/search", json=body)
        assert r.status_code < 500, (field, bad, r.status_code, r.text[:200])


@pytest.mark.parametrize("field", ["certificate", "vector"])
def test_hostile_verify_fields_never_give_a_5xx(client, field):
    cert = client.post(
        "/v1/collections/docs/search", json={"vector": Q, "k": 3, "certify": True}
    ).json()["certificate"]
    for bad in HOSTILE:
        body = {"certificate": cert, "vector": Q}
        body[field] = bad
        r = client.post("/v1/collections/docs/verify", json=body)
        assert r.status_code < 500, (field, bad, r.status_code, r.text[:200])
    # every field that carries a claim must matter; the others (work, bound, method, kernel) only describe how it was found
    for key in (
        "format",
        "claim",
        "canonical",
        "metric",
        "dim",
        "k",
        "snapshot",
        "query_sha256",
        "scope",
        "hits",
    ):
        mutated = {**cert, key: "junk"}
        r = client.post("/v1/collections/docs/verify", json={"certificate": mutated, "vector": Q})
        assert r.status_code < 500 and (r.status_code != 200 or r.json()["ok"] is False), key


def test_hostile_certificates_inside_the_known_fields_never_give_a_5xx(client):
    cert = client.post(
        "/v1/collections/docs/search", json={"vector": Q, "k": 3, "certify": True}
    ).json()["certificate"]
    for key in ("scope", "hits", "bound", "work", "filter", "snapshot", "k", "dim", "metric"):
        for bad in HOSTILE:
            r = client.post(
                "/v1/collections/docs/verify", json={"certificate": {**cert, key: bad}, "vector": Q}
            )
            assert r.status_code < 500, (key, bad, r.status_code, r.text[:200])


def test_search_returns_a_compact_bundle_on_request(client):
    body = {"vector": Q, "k": 5, "certify": True, "bundle": True}
    full = client.post("/v1/collections/docs/search", json=body).json()["bundle"]
    r = client.post("/v1/collections/docs/search", json=body | {"compact": True})
    assert r.status_code == 200
    small = r.json()["bundle"]
    assert all(type(row["vector"]) is str for row in small["rows"]) and type(small["query"]) is str
    assert [row["id"] for row in small["rows"]] == [row["id"] for row in full["rows"]]


@pytest.mark.parametrize("extra", [{}, {"certify": True}])
def test_compact_without_a_bundle_is_a_400(client, extra):
    body = {"vector": Q, "k": 5, "compact": True} | extra
    assert client.post("/v1/collections/docs/search", json=body).status_code == 400
