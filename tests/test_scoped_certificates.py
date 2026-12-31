"""Certified search for scoped callers: the certificate covers exactly what the caller may read, and cannot be used to look at
anything else."""

from __future__ import annotations

import copy
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from annex import Database
from annex.authority import Authority, Principal, ScopedCollection, hash_key
from annex.errors import SchemaError

TOOL = Path(__file__).resolve().parent.parent / "tools" / "verify_certificate.py"
ALICE = Principal("alice", write=("user:alice",), read=("user:alice", "shared"))
MALLORY = Principal("mallory", write=("user:mallory",), read=("user:mallory",))
CURATOR = Principal("curator", write=("shared",), read=("shared",))
ROOT = Principal("root", admin=True)
DIM = 6


def ext(stored_id: str) -> str:
    """Certificates name rows as stored: the scope, U+001F, then the id the caller knows."""
    return stored_id.split("", 1)[-1]


@pytest.fixture
def world(tmp_path):
    db = Database(tmp_path / "db")
    coll = db.create_collection("m", dim=DIM, index="flat", metric="l2", scoped=True)
    rng = np.random.default_rng(3)
    who = {p.id: ScopedCollection(coll, p) for p in (ALICE, MALLORY, CURATOR, ROOT)}
    owner, vectors = {}, {}
    for i in range(40):
        for pid, scope in (
            ("alice", "user:alice"),
            ("mallory", "user:mallory"),
            ("curator", "shared"),
        ):
            doc_id = f"{pid[0]}{i}"
            vectors[doc_id] = rng.standard_normal(DIM).astype(np.float32)
            who[pid].upsert_many([{"id": doc_id, "vector": vectors[doc_id], "scope": scope}])
            owner[doc_id] = scope
    q = rng.standard_normal(DIM).astype(np.float32)
    coll.vectors = vectors  # for the tests' own brute force
    yield coll, who, owner, q
    db.close()


def test_a_scoped_search_certifies_the_rows_the_caller_may_read(world):
    coll, who, owner, q = world
    res = who["alice"].search(q, k=7, certify=True)
    cert = res.certificate
    assert cert is not None and cert["claim"] == "exact_top_k"
    assert [ext(h["id"]) for h in cert["hits"]] == [h.id for h in res.hits]
    assert cert["scope"]["rows"] == 80  # alice's 40 and the 40 shared; none of mallory's
    assert {owner[h.id] for h in res.hits} <= {"user:alice", "shared"}
    assert who["alice"].verify(cert, q)["ok"] is True


def test_the_certified_answer_is_the_exact_one_over_the_visible_rows(world):
    coll, who, owner, q = world
    vis = [i for i, s in owner.items() if s in ("user:alice", "shared")]
    X = np.stack([coll.vectors[i].astype(np.float64) for i in vis])
    want = [vis[j] for j in np.argsort(((X - q.astype(np.float64)) ** 2).sum(1), kind="stable")[:9]]
    got = who["alice"].search(q, k=9, certify=True)
    assert [h.id for h in got.hits] == want
    assert [ext(h["id"]) for h in got.certificate["hits"]] == want


def test_a_foreign_principal_cannot_verify_or_probe_with_someone_elses_certificate(world):
    coll, who, owner, q = world
    cert = who["alice"].search(q, k=5, certify=True).certificate
    report = who["mallory"].verify(cert, q)
    assert report["ok"] is False
    text = json.dumps(report)
    # the report names no document of another scope except those the certificate itself already carried
    named = {ext(h["id"]) for h in cert["hits"]}
    for doc_id, scope in owner.items():
        if scope != "user:mallory" and doc_id not in named:
            assert not re.search(rf"(?<![0-9A-Za-z.]){doc_id}(?![0-9A-Za-z])", text), doc_id


def test_the_proof_bundle_for_a_scoped_caller_holds_only_their_rows(world):
    coll, who, owner, q = world
    cert = who["alice"].search(q, k=5, certify=True).certificate
    bundle = who["alice"].export_proof_bundle(cert, q)
    assert {owner[ext(r["id"])] for r in bundle["rows"]} == {"user:alice", "shared"}
    assert len(bundle["rows"]) == 80
    # the same certificate in mallory's hands exports only mallory's own rows, never alice's
    assert not any(
        owner[ext(r["id"])] != "user:mallory"
        for r in who["mallory"].export_proof_bundle(cert, q)["rows"]
    )


def test_the_standalone_verifier_accepts_a_scoped_bundle(world, tmp_path):
    _, who, _, q = world
    cert = who["alice"].search(q, k=6, certify=True).certificate
    path = tmp_path / "b.json"
    path.write_text(json.dumps(who["alice"].export_proof_bundle(cert, q)))
    out = subprocess.run(
        [sys.executable, "-I", str(TOOL), str(path)], capture_output=True, text=True, check=False
    )
    assert out.returncode == 0 and "VERIFIED" in out.stdout, out.stdout + out.stderr


def test_a_certificate_over_more_than_the_caller_may_read_fails(world):
    coll, who, _, q = world
    everything = who["root"].search(q, k=5, certify=True).certificate
    assert who["root"].verify(everything, q)["ok"] is True
    assert who["mallory"].verify(everything, q)["ok"] is False
    assert who["alice"].verify(everything, q)["ok"] is False


def test_a_certificate_whose_filter_is_stripped_is_still_confined(world):
    coll, who, _, q = world
    cert = copy.deepcopy(who["mallory"].search(q, k=5, certify=True).certificate)
    cert["filter"] = None
    # same rows as before for mallory (the fence supplies the clause), so the claim it makes is still true...
    assert who["mallory"].verify(cert, q)["ok"] is True
    # ...but alice's certificate with its filter stripped is not turned into a view of everyone's rows
    wide = copy.deepcopy(who["alice"].search(q, k=5, certify=True).certificate)
    wide["filter"] = None
    assert who["alice"].verify(wide, q)["ok"] is True
    assert who["mallory"].verify(wide, q)["ok"] is False


def test_the_admin_verifies_a_callers_certificate(world):
    _, who, _, q = world
    cert = who["alice"].search(q, k=5, certify=True).certificate
    assert who["root"].verify(cert, q)["ok"] is True


def test_narrowing_a_principals_read_access_invalidates_older_certificates(world):
    coll, who, _, q = world
    cert = who["alice"].search(q, k=5, certify=True).certificate
    narrowed = ScopedCollection(
        coll, Principal("alice", write=("user:alice",), read=("user:alice",))
    )
    assert narrowed.verify(cert, q)["ok"] is False
    assert who["alice"].verify(cert, q)["ok"] is True


def test_a_certificate_stays_valid_after_other_tenants_write(world):
    coll, who, _, q = world
    cert = who["alice"].search(q, k=5, certify=True).certificate
    who["mallory"].upsert_many([{"id": "m-new", "vector": q, "scope": "user:mallory"}])
    who["curator"].upsert_many(
        [{"id": "c-new", "vector": q, "scope": "shared"}]
    )  # nearer than anything
    assert who["alice"].verify(cert, q)["ok"] is True


def test_a_tampered_scoped_certificate_is_reported_not_raised(world):
    _, who, _, q = world
    cert = who["alice"].search(q, k=5, certify=True).certificate
    bad = copy.deepcopy(cert)
    bad["hits"] = [bad["hits"][0]] * 5
    assert who["alice"].verify(bad, q)["ok"] is False
    bad = copy.deepcopy(cert)
    bad["scope"]["rows"] += 1
    assert who["alice"].verify(bad, q)["ok"] is False


def test_certify_with_a_prior_weight_is_refused(world):
    _, who, _, q = world
    with pytest.raises(SchemaError):
        who["alice"].search(q, k=5, certify=True, prior_weight=0.5)


def test_the_certificate_carries_no_other_scopes_counts(world):
    _, who, _, q = world
    cert = who["alice"].search(q, k=5, certify=True).certificate
    text = json.dumps(cert)
    # rows is her visible 80, never the collection's 120; the work figures are about her rows too
    assert cert["scope"]["rows"] == 80 and cert["work"]["full_scan_bytes"] % 80 == 0
    assert cert["work"]["canonical_rows"] <= 80 and "user:mallory" not in text


# ---- over HTTP -------------------------------------------------------------------------------

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from annex.server.app import create_app  # noqa: E402

LOCAL = {"base_url": "http://localhost", "client": ("127.0.0.1", 50000)}


def _h(who):
    return {"Authorization": f"Bearer key-{who}"}


@pytest.fixture
def http(tmp_path, monkeypatch):
    monkeypatch.delenv("ANNEX_API_KEY", raising=False)
    monkeypatch.delenv("ANNEX_PRINCIPALS", raising=False)
    auth = Authority([(p, hash_key(f"key-{p.id}")) for p in (ALICE, MALLORY, CURATOR, ROOT)])
    app = create_app(Database(tmp_path / "srv"), authority=auth)
    with TestClient(app, raise_server_exceptions=False, **LOCAL) as c:
        assert (
            c.post(
                "/v1/collections",
                json={"name": "m", "dim": 4, "index": "flat", "metric": "l2"},
                headers=_h("root"),
            ).status_code
            == 201
        )
        rng = np.random.default_rng(5)
        for pid, scope in (("alice", "user:alice"), ("mallory", "user:mallory")):
            docs = [
                {"id": f"{pid}{i}", "vector": rng.normal(size=4).tolist(), "scope": scope}
                for i in range(30)
            ]
            assert (
                c.post(
                    "/v1/collections/m/documents", json={"documents": docs}, headers=_h(pid)
                ).status_code
                < 300
            )
        yield c


Q4 = [0.3, -0.2, 0.5, 0.1]


def test_http_scoped_certify_and_verify(http):
    r = http.post(
        "/v1/collections/m/search",
        json={"vector": Q4, "k": 4, "certify": True},
        headers=_h("alice"),
    )
    assert r.status_code == 200, r.text
    cert = r.json()["certificate"]
    assert cert["scope"]["rows"] == 30 and all(
        ext(h["id"]).startswith("alice") for h in cert["hits"]
    )
    ok = http.post(
        "/v1/collections/m/verify", json={"certificate": cert, "vector": Q4}, headers=_h("alice")
    )
    assert ok.status_code == 200 and ok.json()["ok"] is True
    foreign = http.post(
        "/v1/collections/m/verify", json={"certificate": cert, "vector": Q4}, headers=_h("mallory")
    )
    assert foreign.status_code == 200 and foreign.json()["ok"] is False
    assert "alice" not in json.dumps(foreign.json())


def test_http_scoped_certify_with_prior_weight_is_a_400(http):
    r = http.post(
        "/v1/collections/m/search",
        json={"vector": Q4, "k": 4, "certify": True, "prior_weight": 0.5},
        headers=_h("alice"),
    )
    assert r.status_code == 400


@pytest.mark.parametrize("junk", [None, [], {}, "x", 7, {"scope": 1}, {"hits": "x", "scope": {}}])
def test_http_hostile_certificates_from_a_scoped_caller_never_give_a_5xx(http, junk):
    r = http.post(
        "/v1/collections/m/verify", json={"certificate": junk, "vector": Q4}, headers=_h("alice")
    )
    assert r.status_code < 500, r.text[:200]


def test_a_scoped_caller_gets_a_compact_bundle_of_their_rows(world):
    coll, who, owner, q = world
    alice = who["alice"]
    res = alice.search(q, k=5, certify=True, bundle=True, compact=True)
    plain = alice.export_proof_bundle(res.certificate, q)
    assert res.bundle == alice.export_proof_bundle(res.certificate, q, compact=True) != plain
    assert all(type(r["vector"]) is str for r in res.bundle["rows"])
    assert {owner[ext(r["id"])] for r in res.bundle["rows"]} == {"user:alice", "shared"}
