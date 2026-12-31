"""The two verifiers, ``Collection.verify`` and ``tools/verify_certificate.py``, give the same verdict: on the order of
equal distances and equal text scores, on certificates of any age, and on bundles that try to say more than their digests."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
import random
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from annex import Database, QueryError
from annex.certify_hybrid import fuse
from annex.text import bm25 as bm25_module

TOOL = Path(__file__).resolve().parent.parent / "tools" / "verify_certificate.py"
#: certificates and bundles written by the engine before the standalone verifier checked ties
OLD = Path(__file__).resolve().parent / "golden" / "certificates_v1.json"

_spec = importlib.util.spec_from_file_location("verify_certificate_tool", TOOL)
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)


def standalone(bundle) -> bool:
    """What the tool says, after the bundle has been through JSON as a file would (malformed is a failure)."""
    try:
        return all(ok for _, ok, _ in tool.verify(json.loads(json.dumps(bundle))))
    except (KeyError, TypeError, ValueError, AttributeError, IndexError, ArithmeticError):
        return False


def failed(bundle) -> list[str]:
    return [name for name, ok, _ in tool.verify(bundle) if not ok]


@pytest.fixture
def db(tmp_path):
    d = Database(tmp_path / "db")
    yield d
    d.close()


def tied(db, metric="l2"):
    """``far``, then five rows at one distance with one text, in an order that is not the order of their ids."""
    c = db.create_collection("c", 4, metric=metric, index="flat")
    c.upsert("far", np.array([0, 0, 0, 1], np.float32), {"g": 0}, text="plum")
    for name in ("m", "z", "a", "k", "b"):
        c.upsert(name, np.array([1, 0, 0, 0], np.float32), {"g": 1}, text="apple pie")
    c.upsert("m", np.array([1, 0, 0, 0], np.float32), {"g": 1}, text="apple pie")  # now the last
    return c, np.array([1, 0, 0, 0], np.float32)


# ---- the tie rule -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("metric", ["l2", "cosine", "dot"])
def test_an_equal_distance_row_swapped_in_fails_in_both_verifiers(db, metric):
    c, q = tied(db, metric)
    cert = c.search(q, k=2, certify=True).certificate
    assert [h["id"] for h in cert["hits"]] == ["z", "a"]
    bundle = c.export_proof_bundle(cert, q)
    assert c.verify(cert, q)["ok"] and standalone(bundle)
    for name, ids in {"a later row": ["z", "b"], "out of order": ["a", "z"]}.items():
        forged = copy.deepcopy(cert)
        for hit, doc in zip(forged["hits"], ids, strict=True):
            hit["id"] = doc
        assert not c.verify(forged, q)["ok"], name
        assert not standalone(bundle | {"certificate": forged}), name


def test_equal_text_scores_swapped_fail_in_both_verifiers(db):
    c, _ = tied(db)
    cert = c.search(text="apple", k=2, certify=True).certificate
    assert [h["id"] for h in cert["lexical"]["hits"]] == ["z", "a"]
    bundle = c.export_proof_bundle(cert, None)
    assert c.verify(cert, None)["ok"] and standalone(bundle)
    for ids in (["z", "b"], ["a", "z"]):
        forged = copy.deepcopy(cert)
        for hits in (forged["hits"], forged["lexical"]["hits"]):
            for hit, doc in zip(hits, ids, strict=True):
                hit["id"] = doc
        assert not c.verify(forged, None)["ok"], ids
        assert not standalone(bundle | {"certificate": forged}), ids


@pytest.mark.parametrize("towards", [0.0, 9.0])
def test_scores_an_ulp_off_do_not_excuse_a_swap_of_rows_that_score_alike(db, towards):
    """A score that is not the recomputed one may come from another logarithm. That moves the scores of equal rows
    together, so it is no reason to rank them in another order, or to leave one out."""
    c, _ = tied(db)
    cert = c.search(text="apple", k=2, certify=True).certificate
    bundle = c.export_proof_bundle(cert, None)

    def claim(ids, nudged):
        forged = copy.deepcopy(cert)
        for hits in (forged["hits"], forged["lexical"]["hits"]):
            for hit, doc, nudge in zip(hits, ids, nudged, strict=True):
                score = float.fromhex(hit["score"])
                hit["id"], hit["score"] = (
                    doc,
                    (math.nextafter(score, towards) if nudge else score).hex(),
                )
        here = c.verify(forged, None)["ok"]
        assert here == standalone(bundle | {"certificate": forged}), (ids, nudged)
        return here

    assert claim(["z", "a"], (True, True)), "what another logarithm could have given"
    for ids in (["b", "k"], ["z", "b"], ["a", "z"], ["a", "k"]):
        assert not claim(ids, (True, True)), ids
    for nudged in ((True, False), (False, True)):  # one row's score moved and its equal's did not
        assert not claim(["z", "a"], nudged)
        assert not claim(["a", "z"], nudged)


def test_rows_that_score_alike_cannot_be_given_two_scores_to_reorder_them(db):
    """As above when every matching row is in the answer, so that no row left out gives the swap away."""
    c, _ = tied(db)
    cert = c.search(text="apple", k=9, certify=True).certificate
    assert [h["id"] for h in cert["hits"]] == ["z", "a", "k", "b", "m"]
    bundle = c.export_proof_bundle(cert, None)
    forged = copy.deepcopy(cert)
    for hits in (forged["hits"], forged["lexical"]["hits"]):
        hits[0]["id"], hits[1]["id"] = "a", "z"
        hits[0]["score"] = math.nextafter(float.fromhex(hits[0]["score"]), 9.0).hex()
    assert not c.verify(forged, None)["ok"]
    assert not standalone(bundle | {"certificate": forged})


def test_scores_that_differ_a_little_are_in_their_own_order(db):
    """Whatever logarithm made them, the claimed scores are of one machine, which sorted them."""
    c = db.create_collection("c", 2, metric="l2", index="flat")
    for doc, text in (("one", "apple pie"), ("two", "pie plum"), ("pad", "fig")):
        c.upsert(doc, np.zeros(2, np.float32), text=text)
    cert = c.search(text="apple plum", k=2, certify=True).certificate
    bundle = c.export_proof_bundle(cert, None)
    assert [h["id"] for h in cert["hits"]] == ["one", "two"]
    forged = copy.deepcopy(cert)
    for hits in (forged["hits"], forged["lexical"]["hits"]):
        hits[0]["score"] = math.nextafter(float.fromhex(hits[0]["score"]), 0.0).hex()
    assert not c.verify(forged, None)["ok"]
    assert not standalone(bundle | {"certificate": forged})


@pytest.mark.parametrize("seed", range(4))
def test_a_certificate_from_a_machine_with_another_logarithm_verifies(tmp_path, monkeypatch, seed):
    """The engine's ``math.log`` an ulp off either way, by its argument: every honest claim still holds in both."""

    def log(x):
        value = math.log(x)
        return math.nextafter(value, random.Random(f"{seed} {x!r}").choice([-1e9, value, 1e9]))

    monkeypatch.setattr(bm25_module, "math", types.SimpleNamespace(log=log))
    rng = random.Random(seed)
    db = Database(tmp_path / "db")
    c = db.create_collection("c", 2, metric="l2", index="flat")
    words = ["apple", "pie", "plum", "fig", "pear"]
    moved = 0
    for i in range(60):
        text = " ".join(rng.choice(words) for _ in range(rng.randint(0, 4)))
        c.upsert(f"d{rng.randrange(50)}", np.zeros(2, np.float32), {"g": i % 3}, text=text)
        query = " ".join(rng.choice(words) for _ in range(rng.randint(1, 4)))
        flt = rng.choice([None, {"g": 1}])
        cert = c.search(text=query, k=rng.randint(1, 8), filter=flt, certify=True).certificate
        bundle = c.export_proof_bundle(cert, None)
        assert c.verify(cert, None)["ok"], c.verify(cert, None)["checks"]
        assert standalone(bundle), failed(bundle)
        lexical = [r for r in bundle["rows"] if r["corpus"]]
        here, _ = tool.bm25(lexical, {r["id"] for r in lexical if r["candidate"]}, query)
        moved += any(float.fromhex(h["score"]) != here[h["id"]] for h in cert["hits"])
    assert moved > 10
    db.close()


# ---- the filter ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "nothing", [{"$or": []}, {"$not": {}}, {"$and": [{"$or": []}]}, {"$not": {"$and": []}}]
)
def test_a_filter_that_matches_nothing_by_its_structure(db, nothing):
    """Such a filter has no clauses, as the empty filter has none, and is the opposite of it."""
    c, q = tied(db)
    for vec, text in ((q, None), (q, "apple"), (None, "apple")):
        answer = c.search(vec, text=text, k=2, filter=nothing, certify=True)
        cert = answer.certificate
        assert not answer.hits and not cert["hits"]
        if text:
            assert cert["lexical"]["candidates"]["rows"] == 0
            assert cert["lexical"]["corpus"]["rows"] == 6
        bundle = c.export_proof_bundle(cert, vec)
        assert not any(r.get("dense") or r.get("candidate") for r in bundle["rows"])
        assert c.verify(cert, vec)["ok"], c.verify(cert, vec)["checks"]
        assert standalone(bundle), failed(bundle)
        # the answer to the unfiltered query is not the answer to this one
        forged = c.search(vec, text=text, k=2, certify=True).certificate
        for part in (forged, forged.get("dense")):
            if part:
                part["filter"] = nothing
        assert len(forged["hits"]) == 2
        assert not c.verify(forged, vec)["ok"]
        assert not standalone(c.export_proof_bundle(forged, vec))
        if text:  # nor is a corpus of nothing the whole corpus
            forged = c.search(vec, text=text, k=2, certify=True).certificate
            forged["lexical"]["corpus_filter"] = nothing
            assert not c.verify(forged, vec)["ok"]


def test_a_certificate_that_does_not_state_its_filter_fails_in_both_verifiers(db):
    c, q = tied(db)
    for vec, text in ((q, None), (q, "apple"), (None, "apple")):
        cert = c.search(vec, text=text, k=2, certify=True).certificate
        assert cert["filter"] is None
        bundle = c.export_proof_bundle(cert, vec)
        for parts in ((cert,), (cert.get("dense"),), (cert, cert.get("dense"))):
            if None in parts:
                continue
            for part in parts:
                del part["filter"]
            assert not c.verify(cert, vec)["ok"]
            assert not standalone(bundle)
            for part in parts:
                part["filter"] = None
        assert c.verify(cert, vec)["ok"] and standalone(bundle)


def test_the_dimension_and_metric_of_a_text_claim_are_the_databases_to_check(db):
    """A bundle of a text-only claim holds no vector: the tool's docstring lists this among what it takes on trust."""
    c, _ = tied(db)
    cert = c.search(text="apple", k=2, certify=True).certificate
    bundle = c.export_proof_bundle(cert, None)
    for name, value in {"dim": 5, "metric": "dot"}.items():
        forged = cert | {name: value}
        assert not c.verify(forged, None)["ok"]
        assert standalone(bundle | {"certificate": forged})


def refuse(cert, metric):
    """The fusion of the (altered) lists of ``cert``, so that only the altered list is wrong."""
    dense = cert["dense"] and [
        (h["id"], float.fromhex(h["distance"])) for h in cert["dense"]["hits"]
    ]
    lexical = [(h["id"], float.fromhex(h["score"])) for h in cert["lexical"]["hits"]]
    f = cert["fusion"]
    want = fuse(dense, lexical, cert["k"], f["rrf_k"], f["weights"], metric)
    cert["hits"] = [{"id": d, "score": float(s).hex()} for d, s in want]


@pytest.mark.parametrize("seed", range(6))
def test_both_verifiers_agree_after_any_history(tmp_path, seed):
    """Few vectors and few texts, so most rows are tied; overwrites, deletes, vacuums, rebuilds and reopens, which
    renumber the engine's row keys. Then honest certificates, and certificates with rows swapped for their equals."""
    rng = random.Random(seed)
    db = Database(tmp_path / "db")
    metric = rng.choice(["l2", "cosine", "dot"])
    c = db.create_collection("c", 4, metric=metric, index=rng.choice(["flat", "hnsw"]))
    points = [np.eye(4, dtype=np.float32)[i] for i in range(3)]
    texts = ["apple", "apple pie", "plum", "", "pie pie apple"]
    verdicts = set()
    for step in range(12):
        for _ in range(12):
            doc = f"d{rng.randrange(40)}"
            if rng.random() < 0.2:
                c.delete(doc)
            else:
                c.upsert(doc, rng.choice(points), {"g": rng.randrange(3)}, text=rng.choice(texts))
        action = rng.choice(["vacuum", "rebuild", "reopen", "erase", "none"])
        if action == "vacuum":
            c.vacuum()
        elif action == "rebuild":
            c.rebuild_index()
        elif action == "erase":
            c.erase(f"d{rng.randrange(40)}")
        elif action == "reopen":
            db.close()
            db = Database(tmp_path / "db")
            c = db.open_collection("c")
        c._check_visibility_arrays()  # keys are in birth order, whatever happened
        q = rng.choice(points)
        for vec, text in ((q, None), (q, "apple pie"), (None, "apple")):
            flt = rng.choice([None, {"g": 1}, {"g": {"$ne": 0}}])
            cert = c.search(vec, text=text, k=rng.randint(1, 5), filter=flt, certify=True)
            cert = cert.certificate
            bundle = c.export_proof_bundle(cert, vec, compact=rng.random() < 0.5)
            assert c.verify(cert, vec)["ok"], c.verify(cert, vec)["checks"]
            assert standalone(bundle), failed(bundle)
            for _ in range(4):
                forged = copy.deepcopy(cert)
                part = rng.choice([forged, forged.get("dense"), forged.get("lexical")])
                if not part or not part["hits"]:
                    continue
                hits = part["hits"]
                if rng.random() < 0.5:
                    i, j = rng.randrange(len(hits)), rng.randrange(len(hits))
                    hits[i], hits[j] = hits[j], hits[i]
                else:
                    hits[rng.randrange(len(hits))]["id"] = rng.choice(bundle["rows"])["id"]
                if "lexical" in forged and part is not forged:
                    refuse(forged, c.metric)
                here = c.verify(forged, vec)["ok"]
                assert here == standalone(bundle | {"certificate": forged}), (step, part)
                assert here == (forged == cert), "an altered answer was accepted"
                verdicts.add(here)
    db.close()
    assert verdicts == {True, False}


# ---- certificates of any age --------------------------------------------------------------------------------------


def old_world(db):
    c = db.create_collection("c", 3, metric="l2", index="flat")
    near = np.array([0.1, 0, 0], np.float32)
    for doc, vec, text in (
        ("late", np.full(3, 9, np.float32), "pear"),
        ("b", near, "apple pie"),
        ("a", near, "apple pie"),
        ("far", np.full(3, 3, np.float32), "plum"),
        ("c", near, "apple tart"),
        ("b", near, "apple pie"),
    ):
        c.upsert(doc, vec, {"g": len(doc) % 2}, text=text)
    return c, np.zeros(3, np.float32)


@pytest.mark.parametrize("name", ["dense", "hybrid", "text", "filtered"])
def test_an_old_certificate_still_verifies_and_now_has_its_ties_checked(db, name):
    old = json.loads(OLD.read_text(encoding="utf-8"))[name]
    cert = old["certificate"]
    assert standalone(old), failed(old)
    c, q = old_world(db)
    vec = None if name == "text" else q
    assert c.verify(cert, vec)["ok"]
    assert c.export_proof_bundle(cert, vec) == old, "a bundle is what it was"
    dense = cert if name == "dense" else cert["dense"]
    if dense is None:
        return
    forged = copy.deepcopy(old)
    part = forged["certificate"] if name == "dense" else forged["certificate"]["dense"]
    assert [h["id"] for h in part["hits"]] == ["a", "c"]
    part["hits"][1]["id"] = "b"  # as near as c, and written after it
    if name != "dense":
        refuse(forged["certificate"], c.metric)
    assert not c.verify(forged["certificate"], vec)["ok"]
    assert not standalone(forged)


#: ``annex-scope-digest/2`` of ``old_world``: every row, and the rows that pass ``{"g": 1}``
ALL_ROWS_2 = "2c43bf8d45e2e04430d66c29c89ec66877463d9abbacbc5cc02512fe41b987e7"
FILTERED_2 = "998a2c46969aa575835f8ec316ae1ab08a2fa517f88bc09c94bd1a94c672ea77"


def in_version_2(cert, *, filtered: bool):
    """A frozen version 1 certificate with what version 2 changes: the name and the scope digests."""
    cert = copy.deepcopy(cert)
    dense = cert if cert["claim"] == "exact_top_k" else cert["dense"]
    for part in (cert, dense):
        if part:
            part["format"] = "annex-certificate/2"
    if dense:
        dense["scope"]["digest"] = FILTERED_2 if filtered else ALL_ROWS_2
    if "lexical" in cert:
        cert["lexical"]["corpus"]["digest"] = ALL_ROWS_2
        cert["lexical"]["candidates"]["digest"] = FILTERED_2 if filtered else ALL_ROWS_2
    return cert


def test_the_definition_has_not_moved(db):
    """The digests, hits and scores of the certificates the engine makes now are those it made before."""
    old = json.loads(OLD.read_text(encoding="utf-8"))
    c, q = old_world(db)
    for name, kwargs in {
        "dense": {"vector": q},
        "hybrid": {"vector": q, "text": "apple"},
        "text": {"text": "apple pie"},
        "filtered": {"vector": q, "text": "apple", "filter": {"g": 1}},
    }.items():
        for _ in range(2):  # the second from remembered digests
            now = c.search(k=2, certify=True, **kwargs).certificate
            then = in_version_2(old[name]["certificate"], filtered=name == "filtered")
            for a, b in ((now, then), (now.get("dense"), then.get("dense"))):
                if b is None:
                    assert a is None
                    continue
                # how the engine got there may differ between backends, and a logarithm between C libraries
                skip = {"kernel", "bound", "method", "work", "dense", "lexical", "hits"}
                assert {k: v for k, v in a.items() if k not in skip} == {
                    k: v for k, v in b.items() if k not in skip
                }
                assert [h["id"] for h in a["hits"]] == [h["id"] for h in b["hits"]]
                if "lexical" in b:
                    for part in ("corpus", "candidates"):
                        assert a["lexical"][part] == b["lexical"][part]


# ---- a bundle cannot say more than its digests --------------------------------------------------------------------


def test_a_vector_spelled_more_precisely_than_float32_changes_nothing(db):
    """A float32 has many decimal spellings. The digest covers the float32; the arithmetic must too, or a bundle could
    nudge a nearer row behind a farther one and still carry the certified digest."""
    c = db.create_collection("c", 2, metric="l2", index="flat")
    tiny = np.float32(1e-4)
    c.upsert("near", np.array([1, tiny], np.float32))
    c.upsert("next", np.array([1, np.nextafter(tiny, np.float32(1))], np.float32))
    q = np.zeros(2, np.float32)
    cert = c.search(q, k=1, certify=True).certificate
    assert [h["id"] for h in cert["hits"]] == ["near"]
    bundle = c.export_proof_bundle(cert, q)
    near, nxt = bundle["rows"]
    near["vector"][0] = (
        1.00000003  # as a float32 this is 1.0; as a double it puts "near" behind "next"
    )
    assert np.float32(near["vector"][0]) == np.float32(1)
    assert standalone(bundle), "another spelling of the same values is the same bundle"
    x, y = nxt["vector"]
    forged = copy.deepcopy(cert)
    forged["hits"] = [{"id": "next", "distance": (x * x + y * y).hex()}]
    assert not c.verify(forged, q)["ok"]
    assert not standalone(bundle | {"certificate": forged})


def rewrite(bundle, scope_rows):
    """Make the certificate of ``bundle`` name ``scope_rows`` honestly, as a forger with no key can."""
    cert = bundle["certificate"]
    pairs = [(r["id"], r["born"]) for r in scope_rows]
    cert["scope"]["rows"] = len(pairs)
    cert["scope"]["digest"] = tool.scope_digest(pairs)
    h = tool.hashlib.sha256()
    for r in sorted(scope_rows, key=lambda r: (r["id"], r["born"])):
        h.update(tool.struct.pack(f"<{len(r['vector'])}f", *r["vector"]))
    cert["scope"]["vectors_sha256"] = h.hexdigest()


def test_a_bundle_that_hides_a_nearer_row_behind_its_own_id_fails(db):
    c, q = tied(db)
    cert = c.search(q, k=1, certify=True, filter={"g": 0}).certificate
    bundle = c.export_proof_bundle(cert, q)
    assert [r["id"] for r in bundle["rows"]] == ["far"]
    nearer = {"id": "far", "born": 0, "vector": q.tolist()}
    bundle["rows"].insert(0, nearer)
    rewrite(bundle, bundle["rows"])
    assert not standalone(bundle)


@pytest.mark.parametrize("born", ["3", 3.0, 3.5, True, None, -1])
def test_a_birth_sequence_of_the_wrong_type_fails(db, born):
    c, q = tied(db)
    bundle = c.export_proof_bundle(c.search(q, k=2, certify=True).certificate, q)
    row = next(r for r in bundle["rows"] if r["id"] == "z")
    assert row["born"] == 3
    row["born"] = born
    assert not standalone(bundle)


def test_a_snapshot_from_before_a_row_was_written_fails_in_both_verifiers(db):
    c, q = tied(db)
    for vec, text in ((q, None), (q, "apple"), (None, "apple")):
        cert = c.search(vec, text=text, k=2, certify=True).certificate
        bundle = c.export_proof_bundle(cert, vec)
        forged = copy.deepcopy(cert)
        for part in (forged, forged.get("dense")):
            if part:
                part["snapshot"] = 2
        assert not c.verify(forged, vec)["ok"]
        assert not standalone(bundle | {"certificate": forged})


def test_a_dense_stage_over_another_metric_or_set_of_candidates_fails_in_both_verifiers(db):
    c, q = tied(db)
    cert = c.search(q, text="zzz", k=2, filter={"g": 1}, certify=True).certificate
    bundle = c.export_proof_bundle(cert, q)
    assert standalone(bundle)
    forged = copy.deepcopy(cert)
    forged["metric"] = "dot"  # the answer is then the dense list, scored as dot would score it
    refuse(forged, type(c.metric)("dot"))
    assert not c.verify(forged, q)["ok"]
    assert not standalone(bundle | {"certificate": forged})
    # the candidates of the text stage are the rows the filter passes; here one of them is dropped
    swapped = copy.deepcopy(bundle)
    dropped = next(r for r in swapped["rows"] if r["candidate"])
    dropped["candidate"] = False
    named = swapped["certificate"]["lexical"]["candidates"]
    left = [(r["id"], r["born"]) for r in swapped["rows"] if r["candidate"]]
    named["rows"], named["digest"] = len(left), tool.scope_digest(left)
    assert not c.verify(swapped["certificate"], q)["ok"]
    assert not standalone(swapped)


@pytest.mark.parametrize("bad", ["x", None, [1], {}, float("nan"), float("inf"), 1e300])
def test_a_value_that_is_not_a_float32_fails_without_a_traceback(db, tmp_path, bad):
    c, q = tied(db)
    bundle = c.export_proof_bundle(c.search(q, k=2, certify=True).certificate, q)
    bundle["rows"][0]["vector"][1] = bad
    if isinstance(bad, float) and bad != 1e300:
        rewrite(bundle, bundle["rows"])  # even with a certificate that names the value
    path = tmp_path / "b.json"
    path.write_text(json.dumps(bundle))
    out = subprocess.run(
        [sys.executable, "-I", str(TOOL), str(path)], capture_output=True, text=True, check=False
    )
    assert out.returncode == 1 and "Traceback" not in out.stderr, out.stderr


# ---- compact bundles ----------------------------------------------------------------------------------------------


def test_a_compact_bundle_says_the_same_in_a_quarter_of_the_space(tmp_path):
    db = Database(tmp_path / "db")
    c = db.create_collection("c", 128, metric="cosine", index="flat")
    rng = np.random.default_rng(4)
    for i in range(60):
        c.upsert(f"d{i}", rng.standard_normal(128).astype(np.float32), {"g": i % 2}, text=f"w{i}")
    q = rng.standard_normal(128).astype(np.float32)
    for vec, text in ((q, None), (q, "w3 w4"), (None, "w3")):
        cert = c.search(vec, text=text, k=5, certify=True).certificate
        full = c.export_proof_bundle(cert, vec)
        small = c.export_proof_bundle(cert, vec, compact=True)
        assert standalone(full) and standalone(small), failed(small)
        if vec is None:
            assert small == full
            continue
        assert len(json.dumps(small)) < 0.35 * len(json.dumps(full))
        for row, other in zip(small["rows"], full["rows"], strict=True):
            assert list(tool.f32_values(tool.f32_bytes(row["vector"]))) == other["vector"]
            assert {k: v for k, v in row.items() if k != "vector"} == {
                k: v for k, v in other.items() if k != "vector"
            }
        for bad in ("", "!!!!", small["rows"][1]["vector"], small["rows"][0]["vector"][:-8], "é"):
            broken = copy.deepcopy(small)
            broken["rows"][0]["vector"] = bad
            assert not standalone(broken), bad
    db.close()


def test_search_makes_a_compact_bundle(db):
    c, q = tied(db)
    for vec, text in ((q, None), (q, "apple"), (None, "apple")):
        res = c.search(vec, text=text, k=2, certify=True, bundle=True, compact=True)
        assert res.bundle == c.export_proof_bundle(res.certificate, vec, compact=True)
        assert res.bundle != c.export_proof_bundle(res.certificate, vec) or vec is None
        assert standalone(res.bundle), failed(res.bundle)


def test_compact_without_a_bundle_is_refused(db):
    c, q = tied(db)
    with pytest.raises(QueryError, match="compact"):
        c.search(q, k=2, certify=True, compact=True)


# ---- the scope digest and the certificate formats ------------------------------------------------------------------

#: U+1FAE9 is new in Unicode 16: ``repr`` escapes it on a Python with older tables and not on a newer one
ODD_IDS = ["a", "é", "飛", "\U0001fae9", "'\"\\\n%s", "x" * 300]


def framed_scope(pairs) -> str:
    """The version 2 scope digest, written out from its definition."""
    h = hashlib.sha256(b"annex-scope-digest/2\n")
    for doc_id, born in sorted(pairs):
        raw = doc_id.encode("utf-8")
        h.update(len(raw).to_bytes(8, "little") + raw + born.to_bytes(8, "little"))
    return h.hexdigest()


def repr_scope(pairs) -> str:
    """The version 1 scope digest."""
    return hashlib.sha256(b"".join(repr(p).encode() + b"\n" for p in sorted(pairs))).hexdigest()


def odd(db):
    c = db.create_collection("odd", 4, metric="l2", index="flat")
    for i, doc in enumerate(ODD_IDS):
        c.upsert(doc, np.array([i, 0, 0, 0], np.float32), {"g": i % 2}, text="apple pie")
    return c, np.zeros(4, np.float32)


def named_scopes(cert, rows):
    """Every (scope digest holder, the rows it names) of a bundle's certificate."""
    if cert["claim"] == "exact_top_k":
        return [(cert["scope"], [(r["id"], r["born"]) for r in rows])]
    out = [
        (cert["lexical"][part], [(r["id"], r["born"]) for r in rows if r[flag]])
        for part, flag in (("corpus", "corpus"), ("candidates", "candidate"))
    ]
    if cert["dense"] is not None:
        out.append((cert["dense"]["scope"], [(r["id"], r["born"]) for r in rows if r["dense"]]))
    return out


def as_version_1(bundle):
    """The bundle as an engine that issued ``annex-certificate/1`` would have written it."""
    old = copy.deepcopy(bundle)
    cert = old["certificate"]
    for part in (cert, cert.get("dense")):
        if part:
            part["format"] = "annex-certificate/1"
    for named, pairs in named_scopes(cert, old["rows"]):
        named["digest"] = repr_scope(pairs)
    return old


@pytest.mark.parametrize("text", [None, "apple"])
def test_the_scope_digest_is_over_the_utf8_bytes_of_each_id(db, text):
    c, q = odd(db)
    cert = c.search(q, text=text, filter={"g": 0}, k=2, certify=True).certificate
    assert cert["format"] == "annex-certificate/2"
    bundle = c.export_proof_bundle(cert, q)
    for named, pairs in named_scopes(cert, bundle["rows"]):
        assert pairs and named["digest"] == framed_scope(pairs)
    assert c.verify(cert, q)["ok"] and standalone(bundle), failed(bundle)


@pytest.mark.parametrize("text", [None, "apple"])
def test_a_version_1_certificate_still_verifies(db, text):
    c, q = odd(db)
    cert = c.search(q, text=text, filter={"g": 0}, k=2, certify=True).certificate
    old = as_version_1(c.export_proof_bundle(cert, q))
    assert standalone(old), failed(old)
    report = c.verify(old["certificate"], q)
    assert report["ok"], report["checks"]


def refused_by_both(c, q, bundle) -> bool:
    return not c.verify(bundle["certificate"], q)["ok"] and not standalone(bundle)


@pytest.mark.parametrize("text", [None, "apple"])
@pytest.mark.parametrize(
    "name",
    [
        "annex-certificate/1",
        "annex-certificate/3",
        "annex-certificate/2 ",
        None,
        2,
        ["annex-certificate/2"],
        {},
    ],
)
def test_a_certificate_under_another_format_name_fails_in_both_verifiers(db, text, name):
    c, q = odd(db)
    bundle = c.export_proof_bundle(c.search(q, text=text, k=2, certify=True).certificate, q)
    bundle["certificate"]["format"] = name
    if text:
        bundle["certificate"]["dense"]["format"] = name
    assert refused_by_both(c, q, bundle)


@pytest.mark.parametrize("outer", [1, 2])
def test_a_dense_stage_of_the_other_format_fails_in_both_verifiers(db, outer):
    c, q = odd(db)
    new = c.export_proof_bundle(c.search(q, text="apple", k=2, certify=True).certificate, q)
    old = as_version_1(new)
    mixed, other = (old, new) if outer == 1 else (new, old)
    assert standalone(mixed) and standalone(other)
    mixed["certificate"]["dense"] = other["certificate"]["dense"]  # honest under its own name
    assert refused_by_both(c, q, mixed)


def test_an_empty_scope_cannot_be_renamed_to_the_other_format(db):
    c, q = odd(db)
    bundle = c.export_proof_bundle(c.search(q, k=2, filter={"g": 7}, certify=True).certificate, q)
    assert standalone(bundle) and not bundle["rows"]
    bundle["certificate"]["format"] = "annex-certificate/1"
    assert refused_by_both(c, q, bundle)


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("text", [None, "apple"])
def test_a_truncated_or_altered_scope_digest_fails_in_both_verifiers(db, version, text):
    c, q = odd(db)
    bundle = c.export_proof_bundle(c.search(q, text=text, k=2, certify=True).certificate, q)
    if version == 1:
        bundle = as_version_1(bundle)
    cert = bundle["certificate"]
    named = cert["scope"] if text is None else cert["lexical"]["corpus"]
    good = named["digest"]
    for bad in (good[:-1], "", good[::-1], good.upper(), None):
        named["digest"] = bad
        assert refused_by_both(c, q, bundle), bad


def test_a_damaged_bundle_file_fails_without_a_traceback(db, tmp_path):
    c, q = odd(db)
    bundle = c.export_proof_bundle(c.search(q, k=2, certify=True).certificate, q)
    whole = json.dumps(bundle).encode()
    huge, unpaired = copy.deepcopy(bundle), copy.deepcopy(bundle)
    huge["rows"][0]["born"] = 2**64
    unpaired["rows"][0]["id"] = "\ud800"
    path = tmp_path / "bundle.json"
    for data in (
        whole[: len(whole) // 2],
        b"",
        b"\xff" + whole,
        json.dumps(huge).encode(),
        json.dumps(unpaired).encode(),
    ):
        path.write_bytes(data)
        out = subprocess.run(
            [sys.executable, "-I", str(TOOL), str(path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert out.returncode == 1 and "Traceback" not in out.stderr, out.stderr
