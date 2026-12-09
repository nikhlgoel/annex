"""Certified hybrid and text search: the BM25 stage and the fusion are checked by arithmetic the engine did not do."""

from __future__ import annotations

import copy
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from annex import Database
from annex.authority import Principal, ScopedCollection
from annex.errors import QueryError

TOOL = Path(__file__).resolve().parent.parent / "tools" / "verify_certificate.py"
WORDS = [
    "alpha",
    "beta",
    "gamma",
    "delta",
    "running",
    "index",
    "vector",
    "graph",
    "Ünïcode",
    "don't",
    "the",
    "a1",
]
DIM = 8


def make_text(rng: random.Random) -> str:
    return " ".join(rng.choice(WORDS) for _ in range(rng.randint(0, 10)))


@pytest.fixture(params=["l2", "cosine", "dot"])
def world(request, tmp_path):
    rng = random.Random(5)
    nrng = np.random.default_rng(5)
    db = Database(tmp_path / "db")
    c = db.create_collection("c", DIM, metric=request.param, index="flat")
    for i in range(120):
        c.upsert(
            f"d{i}", nrng.standard_normal(DIM).astype(np.float32), {"g": i % 4}, text=make_text(rng)
        )
    q = nrng.standard_normal(DIM).astype(np.float32)
    yield c, q
    db.close()


def run_tool(tmp_path, bundle) -> subprocess.CompletedProcess:
    path = tmp_path / "b.json"
    path.write_text(json.dumps(bundle))
    return subprocess.run(
        [sys.executable, "-I", str(TOOL), str(path)], capture_output=True, text=True, check=False
    )


def test_a_certified_hybrid_search_is_the_same_answer_and_verifies(world):
    c, q = world
    plain = c.search(q, text="alpha beta", k=6)
    res = c.search(q, text="alpha beta", k=6, certify=True)
    cert = res.certificate
    assert cert["claim"] == "exact_hybrid" and cert["dense"]["claim"] == "exact_top_k"
    assert [(h.id, h.score) for h in res.hits] == [(h.id, h.score) for h in plain.hits]
    report = c.verify(cert, q)
    assert report["ok"], report["checks"]


def test_text_only_and_filtered_and_deep_fetch_claims_verify(world):
    c, q = world
    for kwargs in (
        {"vector": None, "text": "gamma running"},
        {"vector": q, "text": "vector graph", "filter": {"g": {"$ne": 1}}},
        {"vector": q, "text": "alpha", "oversample": 4.0, "weights": (1.0, 0.3), "rrf_k": 10.0},
        {"vector": q, "text": "alpha", "filter": {"g": 2}, "oversample": 3.0},
        {"vector": q, "text": "zzzznotaword"},  # nothing matches: the dense answer, scored as such
    ):
        vec = kwargs.pop("vector")
        res = c.search(vec, k=5, certify=True, **kwargs)
        report = c.verify(res.certificate, vec)
        assert report["ok"], (kwargs, [x for x in report["checks"] if not x[1]])


def test_the_standalone_verifier_accepts_hybrid_and_text_bundles(world, tmp_path):
    c, q = world
    for vec, text in ((q, "alpha beta"), (None, "gamma delta"), (q, "zzzznotaword")):
        cert = c.search(vec, text=text, k=5, certify=True).certificate
        out = run_tool(tmp_path, c.export_proof_bundle(cert, vec))
        assert out.returncode == 0 and "VERIFIED" in out.stdout, out.stdout + out.stderr


def tamper_cases(cert):
    def swap_final(x):
        x["hits"][0], x["hits"][1] = x["hits"][1], x["hits"][0]

    def lexical_score(x):
        x["lexical"]["hits"][0]["score"] = (
            float.fromhex(x["lexical"]["hits"][0]["score"]) * 1.001
        ).hex()

    def drop_lexical(x):
        del x["lexical"]["hits"][0]

    def swap_lexical(x):
        h = x["lexical"]["hits"]
        h[0], h[-1] = h[-1], h[0]

    def corpus_digest(x):
        x["lexical"]["corpus"]["digest"] = "0" * 64

    def texts_digest(x):
        x["lexical"]["corpus"]["texts_sha256"] = "0" * 64

    def candidates(x):
        x["lexical"]["candidates"]["rows"] += 1

    def rrf_k(x):
        x["fusion"]["rrf_k"] = 5.0

    def weights(x):
        x["fusion"]["weights"] = [1.0, 2.0]

    def text(x):
        x["text"] = "delta delta"

    def dense_hit(x):
        h = x["dense"]["hits"]
        h[0], h[1] = h[1], h[0]

    return [
        swap_final,
        lexical_score,
        drop_lexical,
        swap_lexical,
        corpus_digest,
        texts_digest,
        candidates,
        rrf_k,
        weights,
        text,
        dense_hit,
    ]


def test_every_tampering_is_reported_by_both_verifiers(world, tmp_path):
    c, q = world
    cert = c.search(q, text="alpha beta gamma", k=5, certify=True, oversample=3.0).certificate
    assert len(cert["lexical"]["hits"]) >= 3 and len(cert["hits"]) >= 2
    assert c.verify(cert, q)["ok"]
    for mutate in tamper_cases(cert):
        bad = copy.deepcopy(cert)
        mutate(bad)
        assert c.verify(bad, q)["ok"] is False, mutate.__name__
        bundle = c.export_proof_bundle(cert, q)
        bundle["certificate"] = bad
        out = run_tool(tmp_path, bundle)
        assert out.returncode == 1 and "NOT VERIFIED" in out.stdout, (mutate.__name__, out.stdout)


def test_altered_bundle_rows_are_caught_by_the_standalone_verifier(world, tmp_path):
    c, q = world
    cert = c.search(q, text="alpha beta", k=5, certify=True).certificate
    base = c.export_proof_bundle(cert, q)
    victim = next(
        r for r in base["rows"] if r["corpus"] and r["text"] and "alpha" in r["text"].lower()
    )
    for edit in ("text", "drop", "vector"):
        b = copy.deepcopy(base)
        row = next(r for r in b["rows"] if r["id"] == victim["id"])
        if edit == "text":
            row["text"] = row["text"] + " alpha alpha alpha"
        elif edit == "drop":
            b["rows"] = [r for r in b["rows"] if r["id"] != victim["id"]]
        else:
            if row["vector"] is None:
                continue
            row["vector"][0] += 1.0
        out = run_tool(tmp_path, b)
        assert out.returncode == 1, (edit, out.stdout)


def test_the_certificate_survives_later_writes_while_its_snapshot_is_pinned(world):
    c, q = world
    snap = c.snapshot()
    cert = c.search(q, text="alpha beta", k=5, certify=True, snapshot=snap).certificate
    for i in range(10):
        c.upsert(f"n{i}", q, {"g": 0}, text="alpha beta alpha beta")
    c.delete("d3")
    c.upsert("d4", q, {"g": 1}, text="beta")
    assert c.verify(cert, q)["ok"]
    c.vacuum()  # the pinned snapshot keeps the rows the certificate speaks for
    assert c.verify(cert, q)["ok"]
    # and a claim made now about the older snapshot (statistics of exactly what it could see) verifies too
    again = c.search(q, text="alpha beta", k=5, certify=True, snapshot=snap).certificate
    assert c.verify(again, q)["ok"] and again["hits"] == cert["hits"]
    snap.close()


def test_text_certification_needs_the_text_index(tmp_path):
    db = Database(tmp_path / "t")
    c = db.create_collection("c", 4, metric="l2", index="flat", enable_text_index=False)
    c.upsert("a", np.ones(4, dtype=np.float32), {}, text="alpha")
    with pytest.raises(QueryError):
        c.search(np.ones(4, dtype=np.float32), text="alpha", k=1, certify=True)
    db.close()


@pytest.mark.parametrize("seed", range(12))
def test_random_hybrid_queries_always_verify(seed, tmp_path):
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)
    db = Database(tmp_path / f"r{seed}")
    c = db.create_collection("c", 6, metric=rng.choice(["l2", "cosine", "dot"]), index="flat")
    n_docs = rng.randint(1, 150)
    for i in range(n_docs):
        c.upsert(
            f"d{i}",
            nrng.standard_normal(6).astype(np.float32),
            {"g": i % 5, "v": float(i)},
            text=make_text(rng),
        )
    for i in rng.sample(range(n_docs), min(n_docs, 20)):
        c.upsert(
            f"d{i}",
            nrng.standard_normal(6).astype(np.float32),
            {"g": 0, "v": 0.0},
            text=make_text(rng),
        )
    for _ in range(15):
        vec = rng.choice([None, nrng.standard_normal(6).astype(np.float32)])
        text = " ".join(rng.choice(WORDS) for _ in range(rng.randint(1, 4)))
        flt = rng.choice([None, {"g": rng.randrange(5)}, {"v": {"$lt": 40.0}}, {"g": {"$ne": 2}}])
        res = c.search(
            vec,
            text=text,
            k=rng.choice([1, 3, 10, 50]),
            filter=flt,
            certify=True,
            oversample=rng.choice([1.0, 2.0, 5.0]),
            weights=(rng.choice([0.0, 1.0, 2.0]), rng.choice([0.0, 1.0, 0.5])),
            rrf_k=rng.choice([1.0, 60.0]),
        )
        report = c.verify(res.certificate, vec)
        assert report["ok"], (seed, text, flt, [x for x in report["checks"] if not x[1]])
    db.close()


# ---- the verifier catches an engine that is wrong ------------------------------------------------


def test_a_wrong_fusion_or_a_wrong_lexical_stage_cannot_pass(world, monkeypatch):
    import annex.db as db_mod
    from annex.text.bm25 import BM25Index

    c, q = world
    good = c.search(q, text="alpha beta", k=5, certify=True).certificate
    assert c.verify(good, q)["ok"]

    real_rrf = db_mod.reciprocal_rank_fusion

    def off_by_one(rankings, *, weights=None, k_constant=60.0, top_k=None):
        return real_rrf(rankings, weights=weights, k_constant=k_constant + 1.0, top_k=top_k)

    monkeypatch.setattr(db_mod, "reciprocal_rank_fusion", off_by_one)
    assert c.verify(c.search(q, text="alpha beta", k=5, certify=True).certificate, q)["ok"] is False
    monkeypatch.setattr(db_mod, "reciprocal_rank_fusion", real_rrf)

    real_search = BM25Index.search

    def drops_the_best(self, query, k=10, **kw):
        return real_search(self, query, k, **kw)[1:]

    monkeypatch.setattr(BM25Index, "search", drops_the_best)
    bad = c.search(q, text="alpha beta", k=5, certify=True, oversample=3.0).certificate
    assert c.verify(bad, q)["ok"] is False


# ---- scoped callers ---------------------------------------------------------------------------------


@pytest.fixture
def scoped(tmp_path):
    db = Database(tmp_path / "s")
    coll = db.create_collection("m", dim=DIM, index="flat", metric="l2", scoped=True)
    rng = random.Random(2)
    nrng = np.random.default_rng(2)
    alice = ScopedCollection(
        coll, Principal("alice", write=("user:alice",), read=("user:alice", "shared"))
    )
    mallory = ScopedCollection(
        coll, Principal("mallory", write=("user:mallory",), read=("user:mallory",))
    )
    curator = ScopedCollection(coll, Principal("curator", write=("shared",), read=("shared",)))
    root = ScopedCollection(coll, Principal("root", admin=True))
    for who, scope, tag in (
        (alice, "user:alice", "a"),
        (mallory, "user:mallory", "m"),
        (curator, "shared", "c"),
    ):
        for i in range(30):
            who.upsert_many(
                [
                    {
                        "id": f"{tag}{i}",
                        "vector": nrng.standard_normal(DIM).astype(np.float32),
                        "text": make_text(rng) + " alpha",
                        "scope": scope,
                    }
                ]
            )
    q = nrng.standard_normal(DIM).astype(np.float32)
    yield alice, mallory, curator, root, q
    db.close()


def test_a_scoped_hybrid_certificate_covers_only_the_callers_rows(scoped):
    alice, mallory, curator, root, q = scoped
    res = alice.search(q, text="alpha beta", k=5, certify=True)
    cert = res.certificate
    assert cert["claim"] == "exact_hybrid"
    assert (
        cert["lexical"]["corpus"]["rows"] <= 60
    )  # alice's and the shared documents, never mallory's
    assert alice.verify(cert, q)["ok"] is True
    assert root.verify(cert, q)["ok"] is True
    assert "user:mallory" not in json.dumps(cert)
    assert mallory.verify(cert, q)["ok"] is False
    assert curator.verify(cert, q)["ok"] is False
    # confined export: a foreign caller's bundle holds only that caller's rows
    ids = {r["id"] for r in mallory.export_proof_bundle(cert, q)["rows"]}
    assert all("user:mallory" in i for i in ids)  # nothing of alice's or the shared scope


def test_a_scoped_hybrid_answer_is_the_same_as_without_certify(scoped):
    alice, _, _, _, q = scoped
    plain = alice.search(q, text="alpha beta", k=6)
    cert = alice.search(q, text="alpha beta", k=6, certify=True)
    assert [(h.id, h.score) for h in cert.hits] == [(h.id, h.score) for h in plain.hits]
    narrowed = alice.search(q, text="alpha", k=4, scopes=["user:alice"], certify=True)
    assert alice.verify(narrowed.certificate, q)["ok"] is True


# ---- a certificate is untrusted input ------------------------------------------------------------------

HOSTILE = [
    None,
    [],
    {},
    "",
    "x" * 3000,
    -1,
    0,
    10**30,
    1e308,
    True,
    [[1]],
    {"a": {"b": [1]}},
    "ü\x00",
    float("1e5"),
    "0x1p+0",
    ["0x1p+0"],
]


def test_hostile_hybrid_certificates_never_raise_and_never_verify(world):
    c, q = world
    cert = c.search(q, text="alpha beta", k=5, certify=True).certificate
    for key in (
        "text",
        "k",
        "snapshot",
        "metric",
        "dim",
        "filter",
        "query_sha256",
        "fusion",
        "lexical",
        "dense",
        "hits",
        "claim",
        "format",
    ):
        for bad in HOSTILE:
            report = c.verify({**cert, key: bad}, q)
            assert report["ok"] is False or (
                key in ("filter", "metric", "dim") and bad == cert[key]
            ), (key, bad)
    for sec, keys in (
        ("fusion", ("rrf_k", "weights", "fetch_k", "rule")),
        ("lexical", ("hits", "corpus", "candidates", "definition", "k1", "b", "corpus_filter")),
    ):
        for key in keys:
            for bad in HOSTILE:
                if key == "corpus_filter" and not bad:
                    continue  # the same (no restriction) as the original
                mutated = copy.deepcopy(cert)
                mutated[sec][key] = bad
                assert c.verify(mutated, q)["ok"] is False, (sec, key, bad)
    for bad in HOSTILE:
        c.verify(cert, bad)  # a hostile query vector: reported, not raised


def test_hybrid_certify_and_verify_over_http_with_hostile_bodies(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from annex.server.app import create_app

    rng = random.Random(1)
    nrng = np.random.default_rng(1)
    app = create_app(Database(tmp_path / "srv"))
    with TestClient(
        app, raise_server_exceptions=False, base_url="http://localhost", client=("127.0.0.1", 50000)
    ) as http:
        http.post(
            "/v1/collections", json={"name": "docs", "dim": 4, "metric": "l2", "index": "flat"}
        )
        docs = [
            {
                "id": f"d{i}",
                "vector": nrng.normal(size=4).tolist(),
                "text": make_text(rng),
                "metadata": {"g": i % 3},
            }
            for i in range(60)
        ]
        http.post("/v1/collections/docs/documents", json={"documents": docs})
        qv = nrng.normal(size=4).tolist()
        r = http.post(
            "/v1/collections/docs/search",
            json={"vector": qv, "text": "alpha beta", "k": 4, "certify": True},
        )
        assert r.status_code == 200, r.text
        cert = r.json()["certificate"]
        assert cert["claim"] == "exact_hybrid"
        assert (
            http.post(
                "/v1/collections/docs/verify", json={"certificate": cert, "vector": qv}
            ).json()["ok"]
            is True
        )
        t = http.post(
            "/v1/collections/docs/search", json={"text": "gamma", "k": 3, "certify": True}
        ).json()["certificate"]
        assert (
            http.post("/v1/collections/docs/verify", json={"certificate": t}).json()["ok"] is True
        )
        for key in ("text", "fusion", "lexical", "dense", "hits", "k"):
            for bad in HOSTILE:
                r = http.post(
                    "/v1/collections/docs/verify",
                    json={"certificate": {**cert, key: bad}, "vector": qv},
                )
                assert r.status_code < 500 and (r.status_code != 200 or r.json()["ok"] is False), (
                    key,
                    bad,
                    r.status_code,
                )
        for field in ("text", "weights", "k", "certify"):
            for bad in HOSTILE:
                body = {"vector": qv, "text": "alpha", "k": 3, "certify": True}
                body[field] = bad
                assert http.post("/v1/collections/docs/search", json=body).status_code < 500, (
                    field,
                    bad,
                )


@pytest.mark.parametrize("bad", [-1, -0.5, float("nan"), float("inf"), True, "60", None, [1]])
def test_a_bad_rrf_k_is_a_query_error_not_a_crash(world, bad):
    c, q = world
    with pytest.raises(QueryError):
        c.search(q, text="alpha", k=3, rrf_k=bad)
    with pytest.raises(QueryError):
        c.search(q, text="alpha", k=3, rrf_k=bad, certify=True)
