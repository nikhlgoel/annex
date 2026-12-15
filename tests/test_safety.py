"""Regressions for failures found by the agent and HTTP abuse suites (benchmarks/experiments/agents)."""

import numpy as np
import pytest

from annex import Database
from annex.errors import ConfigError, ConflictError, CorruptionError, QueryError, SchemaError
from annex.storage import LSMStore

LOCAL = {"base_url": "http://localhost", "client": ("127.0.0.1", 50000)}  # a real local client

DIM = 4


@pytest.fixture
def coll(tmp_path):
    db = Database(tmp_path / "db")
    yield db, db.create_collection("mem", dim=DIM)
    db.close()


@pytest.mark.parametrize("name", ["..", "../victim", "/abs/path", "a/b", "", "x" * 65])
def test_collection_names_cannot_escape_the_data_dir(tmp_path, name):
    (tmp_path / "victim").mkdir()
    db = Database(tmp_path / "db")
    with pytest.raises(ConfigError):
        db.drop_collection(name)
    with pytest.raises(ConfigError):
        db.open_collection(name)
    assert (tmp_path / "victim").exists()


@pytest.mark.parametrize("doc_id", ["..", ".", "a/../b", "x/.", ""])
def test_ids_http_clients_would_rewrite_are_rejected(coll, doc_id):
    _, c = coll
    with pytest.raises(SchemaError):
        c.upsert(doc_id, np.ones(DIM))


def test_transaction_with_one_bad_write_applies_nothing(coll, tmp_path):
    db, c = coll
    t = c.transaction()
    t.upsert("good1", np.ones(DIM))
    t.upsert("bad", np.ones(DIM + 1))
    t.upsert("good2", np.ones(DIM))
    with pytest.raises(SchemaError):
        t.commit()
    assert c.get("good1") is None and c.get("good2") is None
    db.close()
    assert Database(tmp_path / "db").open_collection("mem").get("good1") is None


def test_batch_with_one_bad_record_applies_nothing(coll):
    _, c = coll
    with pytest.raises(SchemaError):
        c.upsert_many(
            [
                {"id": "a", "vector": np.ones(DIM)},
                {"id": "b", "vector": np.ones(DIM), "metadata": {"tags": {1, 2}}},
            ]
        )
    assert c.get("a") is None


def test_transaction_conflicts_with_a_concurrent_delete(coll):
    _, c = coll
    c.upsert("x", np.ones(DIM))
    t = c.transaction()
    c.delete("x")
    t.upsert("x", np.ones(DIM))
    with pytest.raises(ConflictError):
        t.commit()
    assert c.get("x") is None


def test_a_read_inside_a_transaction_is_validated_at_commit(coll):
    _, c = coll
    c.upsert("counter", np.ones(DIM), {"count": 0})
    t = c.transaction()
    seen = t.get("counter").metadata["count"]
    c.upsert(
        "counter", np.ones(DIM), {"count": 5}
    )  # another agent's increment lands after the read
    t.upsert("counter", np.ones(DIM), {"count": seen + 1})
    with pytest.raises(ConflictError):
        t.commit()
    assert c.get("counter").metadata["count"] == 5


def test_a_read_after_an_earlier_write_does_not_conflict(coll):
    _, c = coll
    c.upsert("counter", np.ones(DIM), {"count": 0})
    t = c.transaction()
    c.upsert("counter", np.ones(DIM), {"count": 5})  # lands before the transaction reads
    t.upsert("counter", np.ones(DIM), {"count": t.get("counter").metadata["count"] + 1})
    t.commit()
    assert c.get("counter").metadata["count"] == 6


def test_delete_history_survives_vacuum_while_a_transaction_is_open(coll):
    _, c = coll
    c.upsert("x", np.ones(DIM))
    t = c.transaction()
    c.delete("x")
    c.vacuum()
    t.upsert("x", np.ones(DIM))
    with pytest.raises(ConflictError):
        t.commit()


def test_recovery_drops_a_transaction_without_its_commit_marker(tmp_path):
    store = LSMStore(tmp_path / "s", DIM)
    store.put("before", np.ones(DIM))
    store.begin_txn()
    store.put("half", np.ones(DIM), txn=True)
    store.wal.flush()  # crash here: frames on disk, no commit marker
    store2 = LSMStore(tmp_path / "s", DIM)
    assert store2.get("before") is not None
    assert store2.get("half") is None


def test_recovery_applies_a_committed_transaction(tmp_path):
    store = LSMStore(tmp_path / "s", DIM)
    store.begin_txn()
    store.put("a", np.ones(DIM), txn=True)
    store.put("b", np.ones(DIM), txn=True)
    store.commit_txn()
    store.wal.flush()
    store2 = LSMStore(tmp_path / "s", DIM)
    assert store2.get("a") is not None and store2.get("b") is not None


def test_failure_half_way_stops_writes_until_reopen(coll, monkeypatch):
    # the batch is logged in one append, then applied record by record: a failure on the second
    # record leaves memory holding the first, so writes stop until reopen; the frames are
    # withdrawn from the log, so the failed batch is not there after it either
    db, c = coll
    calls = {"n": 0}
    real_apply = c._store.apply

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("No space left on device")
        return real_apply(*a, **k)

    monkeypatch.setattr(c._store, "apply", flaky)
    with pytest.raises(OSError):
        c.upsert_many([{"id": "a", "vector": np.ones(DIM)}, {"id": "b", "vector": np.ones(DIM)}])
    with pytest.raises(CorruptionError):
        c.upsert("c", np.ones(DIM))
    db.close()
    c2 = Database(db.path).open_collection(c.name)
    assert c2.get("a") is None and c2.get("b") is None


def test_snapshots_never_see_half_a_transaction(coll, monkeypatch):
    _, c = coll
    seen = []
    real_apply = c._store.apply

    def spy(*a, **k):
        seen.append(c.current_seq)  # what a reader opening a snapshot right now would get
        return real_apply(*a, **k)

    monkeypatch.setattr(c._store, "apply", spy)
    with c.transaction() as t:
        t.upsert("a", np.ones(DIM), {"pair": 1})
        t.upsert("b", np.ones(DIM), {"pair": 1})
    assert len(set(seen)) == 1
    assert c.current_seq > seen[0]


@pytest.mark.parametrize(
    "vector", [np.ones((2, DIM // 2)), np.zeros(DIM), np.full(DIM, 1e-50), np.ones((DIM, 1))]
)
def test_vectors_that_are_not_one_direction_are_rejected(coll, vector):
    _, c = coll
    with pytest.raises(SchemaError):
        c.upsert("x", vector)


def test_a_single_row_matrix_is_accepted(coll):
    _, c = coll
    c.upsert("x", np.ones((1, DIM)))
    assert c.get("x") is not None


@pytest.mark.parametrize("k", [0, -5, 2.5, True])
def test_k_must_be_a_positive_integer(coll, k):
    _, c = coll
    c.upsert("x", np.ones(DIM))
    with pytest.raises(QueryError):
        c.search(np.ones(DIM), k=k)


def test_zero_query_is_rejected_for_cosine(coll):
    _, c = coll
    c.upsert("x", np.ones(DIM))
    with pytest.raises(SchemaError):
        c.search(np.zeros(DIM), k=1)


@pytest.mark.parametrize(
    "flt",
    [
        {"x": {"$gtt": 1}},
        {"x": {"$in": 3}},
        {"x": {"$between": [1]}},
        {"x": {"$regex": "("}},
        {"x": {"$gt": 1, "y": 2}},
    ],
)
@pytest.mark.parametrize("field_present", [False, True])
def test_malformed_filters_fail_whatever_the_data(coll, flt, field_present):
    _, c = coll
    c.upsert("d", np.ones(DIM), {"x": 5} if field_present else {"other": 1})
    with pytest.raises(QueryError):
        c.search(np.ones(DIM), k=1, filter=flt)


@pytest.mark.parametrize("doc_id", ["x" * 4097, "a\x00b"])
def test_oversized_or_nul_ids_are_rejected(coll, doc_id):
    _, c = coll
    with pytest.raises(SchemaError):
        c.upsert(doc_id, np.ones(DIM))


fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from annex.server.app import create_app  # noqa: E402


@pytest.fixture
def http(tmp_path):
    (tmp_path / "outer" / "data").mkdir(parents=True)
    (tmp_path / "outer" / "keep.txt").write_text("x")
    with TestClient(
        create_app(Database(tmp_path / "outer" / "data")), raise_server_exceptions=False, **LOCAL
    ) as c:
        yield c, tmp_path


@pytest.mark.parametrize("raw", ["%2E%2E", "%2e%2e", "a.b"])
def test_http_drop_with_a_dot_name_is_refused(http, raw):
    client, root = http
    r = client.delete(f"/v1/collections/{raw}")
    assert r.status_code in (400, 404)
    assert (root / "outer" / "keep.txt").exists()


def test_http_url_shaped_ids_round_trip(http):
    from urllib.parse import quote

    client, _ = http
    client.post("/v1/collections", json={"name": "c", "dim": DIM})
    doc_id = "https://example.com/a/b?x=1#frag"
    r = client.post(
        "/v1/collections/c/documents", json={"documents": [{"id": doc_id, "vector": [0.1] * DIM}]}
    )
    assert r.status_code == 200
    assert (
        client.get(f"/v1/collections/c/documents/{quote(doc_id, safe='')}").json()["id"] == doc_id
    )
    assert client.delete(f"/v1/collections/c/documents/{quote(doc_id, safe='')}").status_code == 204
    assert client.get("/v1/collections/c").status_code == 200


def test_http_batch_with_one_bad_document_applies_nothing(http):
    client, _ = http
    client.post("/v1/collections", json={"name": "c", "dim": DIM})
    docs = [{"id": "p1", "vector": [0.1] * DIM}, {"id": "p2", "vector": [0.1] * (DIM - 1)}]
    assert client.post("/v1/collections/c/documents", json={"documents": docs}).status_code == 400
    assert client.get("/v1/collections/c/documents/p1").status_code == 404
