"""L45: a batch of queries under a principals file is scoped exactly as a single search is scoped, and charged to the
principal's request budget per query. Over HTTP it is served; before, it was refused because a batch had no such account.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from annex import Database  # noqa: E402
from annex.authority import (  # noqa: E402
    Authority,
    Limits,
    Principal,
    ScopedCollection,
    hash_key,
)
from annex.errors import AuthorizationError, SchemaError  # noqa: E402
from annex.server.app import create_app  # noqa: E402

DIM = 4
LOOPBACK = ("127.0.0.1", 50000)
PRINCIPALS = [
    Principal("alice", write=("user:alice",), read=("user:alice", "shared")),
    Principal("mallory", write=("user:mallory",), read=("user:mallory",)),
    Principal("curator", write=("shared",), read=("shared",), promote=("shared",)),
    Principal("root", admin=True),
    Principal(
        "metered",
        write=("user:metered",),
        read=("user:metered",),
        limits=Limits(requests_per_minute=6, max_k=3),
    ),
]


def authority() -> Authority:
    return Authority([(p, hash_key(f"key-{p.id}")) for p in PRINCIPALS])


def h(who: str) -> dict[str, str]:
    return {"Authorization": f"Bearer key-{who}"}


def principal(who: str) -> Principal:
    return next(p for p in PRINCIPALS if p.id == who)


@pytest.fixture
def seeded(tmp_path):
    """Alice, mallory and a shared scope each hold records near the same query points."""
    db = Database(tmp_path / "srv")
    app = create_app(db, authority=authority())
    with TestClient(app, base_url="http://localhost", client=LOOPBACK) as c:
        assert (
            c.post(
                "/v1/collections",
                json={"name": "m", "dim": DIM, "index": "flat", "metric": "l2"},
                headers=h("root"),
            ).status_code
            == 201
        )
        rng = np.random.default_rng(3)
        for who, scope in (
            ("alice", "user:alice"),
            ("mallory", "user:mallory"),
            ("curator", "shared"),
        ):
            docs = [
                {"id": f"{who}-{i}", "vector": rng.normal(size=DIM).tolist(), "scope": scope}
                for i in range(12)
            ]
            r = c.post("/v1/collections/m/documents", json={"documents": docs}, headers=h(who))
            assert r.status_code in (200, 201), r.text
        yield c, db
    db.close()


def batch(c, who, vectors, **body):
    body.setdefault("k", 6)
    return c.post(
        "/v1/collections/m/search_many", json={"vectors": vectors, **body}, headers=h(who)
    )


def single(c, who, vector, **body):
    body.setdefault("k", 6)
    body.setdefault("explain", False)
    return c.post("/v1/collections/m/search", json={"vector": vector, **body}, headers=h(who))


QUERIES = [[1, 0, 0, 0], [0, 1, 0, 0], [0.3, -0.2, 0.9, 0.1], [-1, -1, 0, 0]]


def test_a_batch_is_scoped_like_the_single_searches_it_stands_for(seeded):
    c, _ = seeded
    r = batch(c, "alice", QUERIES)
    assert r.status_code == 200, r.text
    got = r.json()
    for i, q in enumerate(QUERIES):
        one = single(c, "alice", q).json()
        assert got["ids"][i] == [x["id"] for x in one["hits"]]
        assert got["scores"][i] == [x["score"] for x in one["hits"]]
        assert got["versions"][i] == [x["version"] for x in one["hits"]]


def test_a_batch_never_returns_another_tenants_records(seeded):
    c, _ = seeded
    got = batch(c, "alice", QUERIES, k=30).json()
    ids = {i for row in got["ids"] for i in row}
    assert ids and all(i.startswith(("alice-", "curator-")) for i in ids), ids
    assert not any(i.startswith("mallory-") for i in ids)
    # an id is the client's own, with the scope stripped: nothing leaks the engine's composed form
    assert all("\x1f" not in i for i in ids)


def test_a_batch_may_name_a_subset_of_scopes_and_not_a_foreign_one(seeded):
    c, _ = seeded
    only = batch(c, "alice", QUERIES, scopes=["shared"], k=30).json()
    assert {i for row in only["ids"] for i in row} <= {f"curator-{n}" for n in range(12)}
    r = batch(c, "alice", QUERIES, scopes=["user:mallory"])
    assert r.status_code == 403, r.text


def test_the_filter_cannot_widen_a_batch(seeded):
    c, _ = seeded
    r = batch(
        c,
        "alice",
        QUERIES,
        filter={"$or": [{"_scope": "user:mallory"}, {"x": {"$exists": False}}]},
        k=30,
    )
    ids = {i for row in r.json()["ids"] for i in row} if r.status_code == 200 else set()
    assert not any(i.startswith("mallory-") for i in ids)


def test_superseded_versions_are_hidden_unless_asked_for(seeded):
    c, db = seeded
    scoped = ScopedCollection(db["m"], principal("alice"))
    old = scoped.search([1, 0, 0, 0], k=1).hits[0]
    scoped.supersede(old.id, {"id": "alice-new", "vector": [9, 9, 9, 9], "scope": "user:alice"})
    current = batch(c, "alice", [[1, 0, 0, 0]], k=40).json()["ids"][0]
    assert old.id not in current and "alice-new" in current
    everything = batch(c, "alice", [[1, 0, 0, 0]], k=40, include_superseded=True).json()["ids"][0]
    assert old.id in everything


def test_the_batch_costs_the_request_budget_one_per_query(seeded):
    c, _ = seeded
    # 6 requests a minute: a batch of 6 is all of them (one charged on arrival, five more for the rest)
    assert (
        batch(c, "metered", QUERIES + [[0, 0, 1, 0], [0, 0, 0, 1]], k=2).status_code == 200
    )  # six queries
    again = batch(c, "metered", [[1, 0, 0, 0]], k=2)
    assert again.status_code == 429 and int(again.headers["retry-after"]) >= 1


def test_a_batch_larger_than_the_allowance_can_never_fit(seeded):
    c, _ = seeded
    r = batch(c, "metered", [[1, 0, 0, 0]] * 7, k=2)
    assert r.status_code == 429 and "retry-after" not in r.headers  # a quota, not a wait


def test_max_k_applies_to_a_batch(seeded):
    c, _ = seeded
    r = batch(c, "metered", [[1, 0, 0, 0]], k=4)
    assert r.status_code == 400 and "max_k" in r.text


def test_the_plan_of_a_batch_shows_a_tenant_nothing_of_the_collection(seeded):
    c, _ = seeded
    tenant = batch(c, "alice", QUERIES).json()["plan"]
    assert set(tenant) <= {"k", "queries"}
    admin = batch(c, "root", QUERIES).json()["plan"]
    assert "strategy" in admin


def test_a_collection_not_made_under_an_authority_is_closed_to_a_tenant(tmp_path):
    db = Database(tmp_path / "plain")
    plain = db.create_collection("p", DIM, index="flat", metric="l2")
    plain.upsert("a", np.ones(DIM, dtype=np.float32))
    with pytest.raises(AuthorizationError):
        ScopedCollection(plain, principal("alice")).search_many([[1, 0, 0, 0]])
    db.close()


def test_k_must_be_a_positive_integer(seeded):
    _, db = seeded
    scoped = ScopedCollection(db["m"], principal("alice"))
    with pytest.raises(Exception, match="k"):
        scoped.search_many([[1, 0, 0, 0]], k=0)
    with pytest.raises(SchemaError):
        scoped.search_many([[1, 0, 0, 0]], filter=[1])  # type: ignore[arg-type]
