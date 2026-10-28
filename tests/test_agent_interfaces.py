"""Interfaces agents depend on: filter diagnostics, compare-and-set writes, protected mode."""

import numpy as np
import pytest

from annex import Database
from annex.errors import ConflictError, QueryError

LOCAL = {"base_url": "http://localhost", "client": ("127.0.0.1", 50000)}  # a real local client

DIM = 4


@pytest.fixture
def papers(tmp_path):
    db = Database(tmp_path / "db")
    c = db.create_collection("p", dim=DIM)
    for i, (year, venue) in enumerate([(2019, "NeurIPS"), (2020, "ICML"), (2021, "NeurIPS")]):
        c.upsert(f"p{i}", np.ones(DIM) + i, {"year": year, "venue": venue, "meta": {"lang": "en"}})
    yield c
    db.close()


@pytest.mark.parametrize(
    ("flt", "says"),
    [
        ({"yr": 2020}, "did you mean 'year'"),
        ({"year": "2020"}, "holds number values"),
        ({"venue": "neurips"}, "differs only in case"),
        ({"$or": [{"venu": "ICML"}, {"year": 2020}]}, "unknown field 'venu'"),
        ({"meta.lang": "EN"}, "differs only in case"),
        ({"year": {"$in": ["2020", 2021]}}, "the string '2020'"),
    ],
)
def test_filters_that_cannot_mean_what_they_say_are_explained(papers, flt, says):
    res = papers.search(np.ones(DIM), k=3, filter=flt)
    assert any(says in d for d in res.plan["diagnostics"])
    with pytest.raises(QueryError, match=says.split("'")[0]):
        papers.search(np.ones(DIM), k=3, filter=flt, strict=True)


@pytest.mark.parametrize(
    "flt",
    [{"year": 2020}, {"year": {"$gte": 2020}}, {"venue": {"$in": ["ICML"]}}, {"meta.lang": "en"}],
)
def test_sound_filters_get_no_diagnostics(papers, flt):
    res = papers.search(np.ones(DIM), k=3, filter=flt, strict=True)
    assert res.hits and "diagnostics" not in res.plan


def test_diagnostics_follow_deletes(papers):
    for i in range(3):
        papers.delete(f"p{i}")
    papers.vacuum()
    papers.upsert("x", np.ones(DIM), {"yr": 1})
    assert papers.search(np.ones(DIM), k=1, filter={"yr": 1}, strict=True).hits


def test_compare_and_set_rejects_a_stale_version(papers):
    v = papers.get("p0").version
    papers.upsert("p0", np.ones(DIM), {"year": 2019, "edited": True}, if_version=v)
    with pytest.raises(ConflictError):
        papers.upsert(
            "p0", np.ones(DIM), {"year": 1999}, if_version=v
        )  # another agent's stale write
    assert papers.get("p0").metadata["edited"] is True
    with pytest.raises(ConflictError):
        papers.upsert("new", np.ones(DIM), if_version=7)
    papers.upsert("new", np.ones(DIM), if_version=0)  # create-only
    with pytest.raises(ConflictError):
        papers.upsert("new", np.ones(DIM), if_version=0)
    with pytest.raises(ConflictError):
        papers.delete("p1", if_version=v)


def test_a_batch_with_one_stale_condition_applies_nothing(papers):
    v = papers.get("p0").version
    papers.upsert("p0", np.ones(DIM), {"bump": 1})
    with pytest.raises(ConflictError):
        papers.upsert_many(
            [
                {"id": "fresh", "vector": np.ones(DIM)},
                {"id": "p0", "vector": np.ones(DIM), "if_version": v},
            ]
        )
    assert papers.get("fresh") is None


def test_search_hits_carry_versions(papers):
    hit = papers.search(np.ones(DIM), k=1).hits[0]
    assert hit.version == papers.get(hit.id).version > 0


fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from annex.server.app import create_app  # noqa: E402


def test_without_a_key_only_loopback_clients_are_served(tmp_path, monkeypatch):
    monkeypatch.delenv("ANNEX_API_KEY", raising=False)
    app = create_app(Database(tmp_path / "srv"))
    with TestClient(app, **LOCAL) as local:
        assert local.post("/v1/collections", json={"name": "c", "dim": DIM}).status_code == 201
    with TestClient(app, client=("203.0.113.9", 4000)) as remote:
        r = remote.get("/v1/collections")
        assert r.status_code == 403 and "ANNEX_API_KEY" in r.json()["detail"]
    open_app = create_app(Database(tmp_path / "srv2"), allow_unauthenticated=True)
    with TestClient(open_app, client=("203.0.113.9", 4000)) as remote:
        assert remote.get("/v1/collections").status_code == 200


def test_the_raft_endpoint_requires_the_key(tmp_path):
    from annex.cluster import InProcessTransport, RaftNode, RaftService

    service = RaftService(RaftNode("n1", ["n1"]), InProcessTransport())
    app = create_app(Database(tmp_path / "srv"), api_key="s3cret", raft=service)
    envelope = {
        "src": "evil",
        "dst": "n1",
        "kind": "RequestVote",
        "payload": {"term": 99, "candidate_id": "evil", "last_log_index": 0, "last_log_term": 0},
    }
    with TestClient(app, **LOCAL) as c:
        assert c.post("/v1/raft/message", json=envelope).status_code == 401
        ok = c.post("/v1/raft/message", json=envelope, headers={"Authorization": "Bearer s3cret"})
        assert ok.status_code == 200


def test_http_compare_and_set_and_strict_filters(tmp_path):
    with TestClient(create_app(Database(tmp_path / "srv")), **LOCAL) as c:
        c.post("/v1/collections", json={"name": "c", "dim": DIM})
        c.post(
            "/v1/collections/c/documents",
            json={"documents": [{"id": "a", "vector": [1, 2, 3, 4], "metadata": {"year": 2020}}]},
        )
        v = c.get("/v1/collections/c/documents/a").json()["version"]
        doc = {"id": "a", "vector": [1, 2, 3, 4], "if_version": v}
        assert c.post("/v1/collections/c/documents", json={"documents": [doc]}).status_code == 200
        assert c.post("/v1/collections/c/documents", json={"documents": [doc]}).status_code == 409
        r = c.post(
            "/v1/collections/c/search",
            json={"vector": [1, 2, 3, 4], "k": 1, "filter": {"yr": 2020}},
        )
        assert r.status_code == 200 and "diagnostics" in r.json()["plan"]
        r = c.post(
            "/v1/collections/c/search",
            json={"vector": [1, 2, 3, 4], "k": 1, "filter": {"yr": 2020}, "strict": True},
        )
        assert r.status_code == 400
