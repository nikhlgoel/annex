"""A recall report states a measured recall that anyone can recompute.

The ground truth of every query is the engine's certified exact answer; here it is cross-checked against a brute-force
oracle written in this file (NumPy float64, no engine code), so the report cannot agree with itself and be wrong
together. The summary is recomputed from the per-query counts, tampering with a count, the mean, the interval or a signed
field is caught, and the measurement is repeated on the same snapshot.
"""

from __future__ import annotations

import copy
import hashlib

import numpy as np
import pytest

from annex import Database
from annex.config import HNSWConfig
from annex.errors import SchemaError
from annex.recall import FORMAT, recall_report, verify_recall_report
from annex.signing import SigningKey

DIM = 16
N = 600


def unit(rng, n):
    x = rng.normal(size=(n, DIM)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


@pytest.fixture
def world(tmp_path):
    rng = np.random.default_rng(7)
    rows = unit(rng, N)
    db = Database(tmp_path / "db")
    col = db.create_collection(
        "c",
        dim=DIM,
        index="hnsw",
        metric="cosine",
        hnsw=HNSWConfig(m=4, ef_construction=16, ef_search=32, seed=3),
    )
    col.upsert_many(
        {"id": f"d{i}", "vector": rows[i], "metadata": {"g": i % 3}, "text": f"doc {i}"}
        for i in range(N)
    )
    queries = unit(np.random.default_rng(8), 40)
    yield db, col, rows, queries
    db.close()


def oracle(rows, queries, k, keep=None):
    """Brute force in float64, no engine code: the k nearest ids per query by cosine similarity."""
    idx = np.arange(len(rows)) if keep is None else np.array(keep)
    r = rows[idx].astype(np.float64)
    out = []
    for q in queries.astype(np.float64):
        sim = r @ q / (np.linalg.norm(r, axis=1) * np.linalg.norm(q))
        order = np.argsort(-sim, kind="stable")[:k]
        out.append({f"d{int(idx[j])}" for j in order})
    return out


def test_the_counts_match_an_independent_brute_force(world):
    _, col, rows, queries = world
    rep = recall_report(col, queries, k=10, ef=12, seed=3)
    assert rep["format"] == FORMAT and rep["queries"]["count"] == len(queries)
    truth = oracle(rows, queries, 10)
    approx = [{h.id for h in col.search(q, k=10, ef=12, explain=False).hits} for q in queries]
    assert rep["per_query"]["truth"] == [10] * len(queries)
    assert rep["per_query"]["found"] == [len(t & a) for t, a in zip(truth, approx, strict=True)]
    total = sum(rep["per_query"]["found"]) / sum(rep["per_query"]["truth"])
    assert rep["recall"]["mean"] == total
    iv = rep["recall"]["interval"]
    assert iv["lo"] <= rep["recall"]["mean"] <= iv["hi"] <= 1.0
    assert rep["scope"]["rows"] == N and rep["ef"] == 12


def test_a_narrow_beam_costs_recall_and_the_report_says_so(world):
    _, col, _, queries = world
    low = recall_report(col, queries, k=10, ef=10, seed=1)
    high = recall_report(col, queries, k=10, ef=400, seed=1)
    assert low["recall"]["mean"] < high["recall"]["mean"] <= 1.0
    assert (
        low["recall"]["interval"]["hi"] < 1.0
    )  # a visible shortfall is not hidden inside the interval


def test_a_flat_index_has_recall_one_exactly(tmp_path):
    rng = np.random.default_rng(1)
    rows = unit(rng, 100)
    with Database(tmp_path / "db") as db:
        col = db.create_collection("c", dim=DIM, index="flat", metric="cosine")
        col.upsert_many({"id": f"d{i}", "vector": rows[i]} for i in range(100))
        rep = recall_report(col, unit(rng, 10), k=5)
        assert rep["recall"]["mean"] == 1.0 and rep["recall"]["queries_with_full_recall"] == 10
        assert rep["recall"]["interval"]["lo"] == rep["recall"]["interval"]["hi"] == 1.0


def test_a_filter_narrows_the_scope_and_the_truth(world):
    _, col, rows, queries = world
    rep = recall_report(col, queries, k=5, ef=64, filter={"g": 1})
    assert rep["scope"]["rows"] == N // 3
    keep = [i for i in range(N) if i % 3 == 1]
    truth = oracle(rows, queries, 5, keep)
    approx = [
        {h.id for h in col.search(q, k=5, ef=64, filter={"g": 1}, explain=False).hits}
        for q in queries
    ]
    assert rep["per_query"]["found"] == [len(t & a) for t, a in zip(truth, approx, strict=True)]
    assert rep["filter"] is not None


def test_the_same_inputs_give_the_same_report(world):
    _, col, _, queries = world
    a = recall_report(col, queries, k=10, ef=16, seed=5)
    b = recall_report(col, queries, k=10, ef=16, seed=5)
    assert a == b
    c = recall_report(col, queries, k=10, ef=16, seed=6)
    assert c["per_query"] == a["per_query"] and c["recall"]["interval"] != a["recall"]["interval"]


def test_a_wider_level_gives_a_wider_interval(world):
    _, col, _, queries = world
    a = recall_report(col, queries, k=10, ef=10, level=0.5, seed=2)["recall"]["interval"]
    b = recall_report(col, queries, k=10, ef=10, level=0.99, seed=2)["recall"]["interval"]
    assert b["lo"] <= a["lo"] and a["hi"] <= b["hi"] and (b["hi"] - b["lo"]) > (a["hi"] - a["lo"])


def test_verify_accepts_an_honest_report_and_repeats_the_measurement(world):
    _, col, _, queries = world
    rep = recall_report(col, queries, k=10, ef=12)
    out = verify_recall_report(rep, col=col, vectors=queries)
    assert out["ok"], out
    assert {n for n, _, _ in out["checks"]} == {
        "format",
        "shape",
        "summary",
        "signature",
        "queries",
        "rerun",
        "graph coverage (information)",
    }
    assert not any("skipped" in d for n, _, d in out["checks"] if n == "rerun")


@pytest.mark.parametrize(
    "tamper",
    [
        lambda r: (
            r["per_query"]["found"].__setitem__(0, r["per_query"]["found"][0] - 1)
            or r["per_query"]["found"].__setitem__(1, 0)
        ),
        lambda r: r["recall"].__setitem__("mean", 1.0),
        lambda r: r["recall"]["interval"].__setitem__("lo", 0.99),
        lambda r: r["recall"]["interval"].__setitem__("hi", r["recall"]["interval"]["hi"] + 0.001),
        lambda r: r["recall"].__setitem__("worst_query", 1.0),
        lambda r: r["per_query"]["truth"].__setitem__(0, 11),
        lambda r: r["per_query"]["found"].__setitem__(0, 11),
        lambda r: r["per_query"]["found"].pop(),
        lambda r: r["queries"].__setitem__("count", 3),
    ],
)
def test_verify_catches_a_doctored_report(world, tamper):
    _, col, _, queries = world
    rep = recall_report(col, queries, k=10, ef=10)
    assert rep["recall"]["mean"] < 1.0  # so that "mean = 1.0" is a lie
    bad = copy.deepcopy(rep)
    tamper(bad)
    assert not verify_recall_report(bad)["ok"]


def test_a_signed_report_fails_when_any_signed_field_changes_and_names_its_key(world):
    _, col, _, queries = world
    key = SigningKey.generate()
    col.signing_key = key
    rep = recall_report(col, queries, k=10, ef=10)
    assert rep["signature"]["key_id"] == key.key_id
    assert verify_recall_report(rep, trusted_keys=[key.public_hex])["ok"]
    assert not verify_recall_report(rep, trusted_keys=[SigningKey.generate().public_hex])["ok"]
    # a field the summary does not look at: the note, the snapshot, the scope digest
    for edit in (
        lambda r: r.__setitem__("note", "recall is excellent"),
        lambda r: r.__setitem__("snapshot", r["snapshot"] + 1),
        lambda r: r["scope"].__setitem__("digest", "0" * 64),
        lambda r: r.__setitem__("ef", 999),
    ):
        bad = copy.deepcopy(rep)
        edit(bad)
        out = verify_recall_report(bad)
        assert not out["ok"] and not {n: ok for n, ok, _ in out["checks"]}["signature"]
    # an unsigned report asked about trusted keys is not trusted
    col.signing_key = None
    assert not verify_recall_report(
        recall_report(col, queries, k=10), trusted_keys=[key.public_hex]
    )["ok"]


def test_the_rerun_is_skipped_after_a_write_and_the_wrong_queries_fail(world):
    _, col, rows, queries = world
    rep = recall_report(col, queries, k=10, ef=12)
    assert not verify_recall_report(rep, col=col, vectors=queries[::-1])["ok"]
    col.upsert("new", rows[0] * 0 + 1.0 / np.sqrt(DIM), {"g": 0}, "new doc")
    out = verify_recall_report(rep, col=col, vectors=queries)
    detail = {n: d for n, _, d in out["checks"]}["rerun"]
    assert out["ok"] and detail.startswith("skipped")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"k": 0},
        {"k": True},
        {"k": 1001},
        {"ef": 0},
        {"level": 1.0},
        {"level": 0.2},
        {"level": 1},
        {"resamples": 10},
        {"resamples": 10**6},
        {"seed": -1},
        {"seed": 2**32},
    ],
)
def test_bad_parameters_are_refused_before_any_work(world, kwargs):
    _, col, _, queries = world
    with pytest.raises(SchemaError):
        recall_report(col, queries, **kwargs)


@pytest.mark.parametrize(
    "vectors",
    [
        np.zeros((0, DIM), np.float32),
        np.zeros((3, DIM + 1), np.float32),
        np.zeros(DIM, np.float32),
        np.full((2, DIM), np.nan, np.float32),
        np.full((2, DIM), np.inf, np.float32),
    ],
)
def test_bad_queries_are_refused(world, vectors):
    _, col, _, _ = world
    with pytest.raises(SchemaError):
        recall_report(col, vectors)


def test_garbage_in_place_of_a_report_fails_without_raising():
    for junk in (None, 5, [], {}, {"format": FORMAT}, {"format": FORMAT, "per_query": 3}):
        assert not verify_recall_report(junk)["ok"]


def test_the_report_carries_the_graph_coverage_of_its_snapshot(world):
    _, col, _, queries = world
    rep = recall_report(col, queries, k=10, ef=12)
    cov = rep["graph_coverage"]
    assert cov["ok"] and cov["rows"] == cov["reachable"] == N and not cov["missing"]
    assert (
        cov["digest"] == cov["scope_digest"] == rep["scope"]["digest"]
    )  # unfiltered: the certificate's scope


def test_a_report_on_a_damaged_graph_says_which_row_is_missing_and_still_verifies(world):
    _, col, _, queries = world
    key = next(k for k, v in col._versions.items() if v.doc_id == "d11")
    col._index.purge(key)  # a lost insert, seen from outside
    rep = recall_report(col, queries, k=10, ef=12)
    assert not rep["graph_coverage"]["ok"] and rep["graph_coverage"]["missing"] == ["d11"]
    out = verify_recall_report(rep, col=col, vectors=queries)
    assert out["ok"], out  # the report is true; it says the graph is damaged
    detail = {n: d for n, _, d in out["checks"]}["graph coverage (information)"]
    assert "NOT covered" in detail and "d11" in detail


def test_the_rerun_notices_a_change_in_coverage(world):
    _, col, _, queries = world
    rep = recall_report(col, queries, k=10, ef=12)
    key = next(k for k, v in col._versions.items() if v.doc_id == "d11")
    col._index.purge(key)  # same snapshot sequence, graph changed behind the engine's back
    out = verify_recall_report(rep, col=col, vectors=queries)
    assert not out["ok"] and not {n: ok for n, ok, _ in out["checks"]}["rerun"]


def test_a_version_1_report_still_verifies_and_re_runs(world):
    """It names its scopes as ``annex-certificate/1`` did: the digest of each row's ``repr``."""
    _, col, _, queries = world
    rep = recall_report(col, queries, k=10, ef=12, filter={"g": 1})
    assert rep["format"] == "annex-recall-report/2"

    def version_1(pairs):
        return hashlib.sha256(b"".join(repr(p).encode() + b"\n" for p in sorted(pairs))).hexdigest()

    rows = [(v.doc_id, v.born) for v in col._versions.values()]
    old = rep | {
        "format": "annex-recall-report/1",
        "scope": rep["scope"]
        | {
            "digest": version_1(
                [(v.doc_id, v.born) for v in col._versions.values() if v.metadata["g"] == 1]
            )
        },
        "graph_coverage": rep["graph_coverage"]
        | {"digest": version_1(rows), "scope_digest": version_1(rows)},
    }
    out = verify_recall_report(old, col=col, vectors=queries)
    assert out["ok"] and "rerun" in [n for n, _, _ in out["checks"]], out
    renamed = old | {"format": "annex-recall-report/2"}
    assert not verify_recall_report(renamed, col=col, vectors=queries)["ok"]
    assert not verify_recall_report(rep | {"format": "annex-recall-report/3"})["ok"]
