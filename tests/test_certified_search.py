"""Certified search: an exact answer with a certificate, and a verifier that does not use the search path."""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from annex import Database, kernel
from annex.errors import QueryError


@pytest.fixture
def make(tmp_path):
    opened = []

    def build(metric="l2", n=300, dim=24, index="flat", seed=1):
        db = Database(tmp_path / f"{metric}-{index}-{n}-{seed}")
        opened.append(db)
        c = db.create_collection("c", dim=dim, metric=metric, index=index)
        rng = np.random.default_rng(seed)
        data = rng.standard_normal((n, dim)).astype(np.float32)
        for i in range(n):
            c.upsert(f"d{i}", data[i], {"g": i % 5, "year": 2000 + i % 20})
        return c, data, rng

    yield build
    for db in opened:
        db.close()


@pytest.mark.parametrize("metric", ["l2", "cosine", "dot"])
def test_a_certified_answer_verifies_and_matches_the_plain_exact_answer(make, metric):
    c, data, rng = make(metric)
    q = rng.standard_normal(24).astype(np.float32)
    res = c.search(q, k=10, certify=True)
    cert = res.certificate
    assert cert is not None and cert["claim"] == "exact_top_k" and len(cert["hits"]) == 10
    report = c.verify(cert, q)
    assert report["ok"], report["checks"]
    plain = c.search(q, k=10)  # the planner's own choice; at this size an exact scan
    assert res.ids() == plain.ids()


def test_the_certificate_is_plain_json_and_states_the_work(make):
    c, _, rng = make("l2", n=2000)
    q = rng.standard_normal(24).astype(np.float32)
    cert = c.search(q, k=5, certify=True).certificate
    assert json.loads(json.dumps(cert)) == cert
    w = cert["work"]
    assert w["canonical_rows"] + w["skipped_by_bound"] == cert["scope"]["rows"] == 2000
    assert w["skipped_by_bound"] > 0, (
        "the proof should rule most rows out without a canonical distance each"
    )
    assert cert["bound"]["threshold"] is not None


def test_a_filter_and_a_snapshot_are_part_of_what_is_certified(make):
    c, _, rng = make("cosine")
    q = rng.standard_normal(24).astype(np.float32)
    snap = c.snapshot()
    try:
        cert = c.search(
            q, k=7, filter={"g": 2, "year": {"$gte": 2010}}, snapshot=snap, certify=True
        ).certificate
        assert cert["filter"] == {"g": 2, "year": {"$gte": 2010}} and cert["scope"]["rows"] < 300
        # the collection moves on: rows are deleted and replaced
        for i in range(0, 300, 3):
            c.delete(f"d{i}")
        c.upsert("new", rng.standard_normal(24).astype(np.float32), {"g": 2, "year": 2015})
        assert c.verify(cert, q)["ok"], (
            "a certificate names its snapshot, so it still holds after later writes"
        )
    finally:
        snap.close()


def test_the_verifier_rejects_a_swapped_dropped_or_edited_answer(make):
    c, _, rng = make("l2")
    q = rng.standard_normal(24).astype(np.float32)
    cert = c.search(q, k=6, certify=True).certificate
    assert c.verify(cert, q)["ok"]

    bad = copy.deepcopy(cert)  # a farther document in place of the 6th hit
    plain = c.search(q, k=12).ids()
    bad["hits"][-1] = {"id": plain[-1], "distance": bad["hits"][-1]["distance"]}
    assert not c.verify(bad, q)["ok"]

    bad = copy.deepcopy(cert)  # one hit dropped
    bad["hits"].pop(2)
    assert not c.verify(bad, q)["ok"]

    bad = copy.deepcopy(cert)  # a distance edited by one bit
    d = float.fromhex(bad["hits"][0]["distance"])
    bad["hits"][0]["distance"] = float(np.nextafter(d, np.inf)).hex()
    assert not c.verify(bad, q)["ok"]

    bad = copy.deepcopy(cert)  # replayed against a different scope
    bad["scope"]["digest"] = "0" * 64
    assert not c.verify(bad, q)["ok"]

    other = rng.standard_normal(24).astype(np.float32)  # and for another query
    assert not c.verify(cert, other)["ok"]


@pytest.mark.parametrize("path", ["numpy", "kernel"])
def test_a_wrong_engine_cannot_pass_its_own_certificate(make, monkeypatch, path):
    """The point of a certificate: if the pruning is broken, the answer is wrong, and the verifier says so."""
    if path == "kernel" and not (kernel.HAS_NATIVE and kernel.HAS_CANDIDATES):
        pytest.skip("the installed annex-kernel has no exact_candidates")
    c, _, rng = make("l2", n=2000)
    q = rng.standard_normal(24).astype(np.float32)
    real, real_native = kernel._candidates, kernel._candidates_native

    def farther_half(cand, fast):  # drops the nearer half of the candidates
        order = np.argsort(fast)
        return np.sort(cand[order[len(order) // 2 :]])

    def too_few(fast, norms, qnorm, metric, k, dim, info=None):
        cand = real(fast, norms, qnorm, metric, k, dim, info)
        return cand if cand is None else farther_half(cand, fast[cand])

    def too_few_native(data, norms, query, qnorm, metric, k, keys, info=None):
        cand = real_native(data, norms, query, qnorm, metric, k, keys, info)
        if cand is None:
            return cand
        rows = cand if keys is None else keys[cand]
        return farther_half(cand, kernel.fast_gather(data, rows, query, metric))

    if path == "numpy":
        monkeypatch.setattr(kernel, "HAS_CANDIDATES", False)
        monkeypatch.setattr(kernel, "_candidates", too_few)
    else:
        monkeypatch.setattr(kernel, "_candidates_native", too_few_native)
    cert = c.search(q, k=10, certify=True).certificate
    monkeypatch.undo()
    report = c.verify(cert, q)
    assert not report["ok"], "a broken bound produced a wrong answer that the verifier accepted"
    assert any(name.startswith("no row outside") and not ok for name, ok, _ in report["checks"])


def test_ties_are_reported_not_failed(make):
    c, _, _ = make("l2", n=50)
    v = np.full(24, 0.01, dtype=np.float32)
    for i in range(6):
        c.upsert(
            f"same{i}", v
        )  # six identical rows, nearer to the query than any other: three of them are returned
    cert = c.search(np.zeros(24, dtype=np.float32), k=3, certify=True).certificate
    report = c.verify(cert, np.zeros(24, dtype=np.float32))
    assert report["ok"] and report["ties_within_rounding"] >= 3


def test_certify_refuses_what_it_cannot_certify(make):
    c, _, _ = make("l2")
    with pytest.raises(QueryError):
        c.search(k=3, certify=True)  # neither a vector nor text


def test_certify_needs_exact_vectors(tmp_path):
    with Database(tmp_path / "pq") as db:
        c = db.create_collection("c", dim=16, metric="l2", index="hnsw_pq")
        rng = np.random.default_rng(3)
        for i in range(300):
            c.upsert(f"d{i}", rng.standard_normal(16).astype(np.float32))
        with pytest.raises(QueryError):
            c.search(rng.standard_normal(16).astype(np.float32), k=3, certify=True)


def test_an_empty_scope_and_k_larger_than_the_scope(make):
    c, _, rng = make("l2", n=5)
    q = rng.standard_normal(24).astype(np.float32)
    res = c.search(q, k=50, certify=True)
    assert len(res) == 5 and c.verify(res.certificate, q)["ok"]
    none = c.search(q, k=3, filter={"g": 99}, certify=True)
    assert len(none) == 0 and c.verify(none.certificate, q)["ok"]
