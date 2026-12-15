"""A certificate is untrusted input. These are forgeries that a verifier once accepted, and filters that once crashed
the certifier: a wrong answer inside the rounding window, a tie taken out of the engine's order, numbers of the wrong JSON
type, and filter values JSON cannot carry."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from annex import Database
from annex.certify import _canonical_py
from annex.errors import QueryError
from annex.signing import SigningKey
from annex.text import Tokenizer
from annex.types import Metric

TOOL = Path(__file__).resolve().parent.parent / "tools" / "verify_certificate.py"


def standalone():
    spec = importlib.util.spec_from_file_location("verify_certificate_tool", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def standalone_ok(bundle) -> bool:
    """What ``tools/verify_certificate.py`` says (a malformed bundle is a failure, as its ``main`` reports it)."""
    tool = standalone()
    try:
        checks = tool.verify(bundle) + tool.signature_checks(bundle["certificate"], [])
    except (KeyError, TypeError, ValueError, AttributeError, IndexError, ArithmeticError):
        return False
    return all(ok for _, ok, _ in checks)


@pytest.fixture
def db(tmp_path):
    d = Database(tmp_path / "db")
    yield d
    d.close()


# ---- 1. soundness: a wrong answer inside the rounding window ------------------------------------------------------


def near_pair(dim: int = 8):
    """Two rows whose distances to the zero query differ by a few ulps of float64: well inside the NumPy pass's
    rounding bound, but different canonical values."""
    tiny = np.float32(1e-4)
    a = np.zeros(dim, np.float32)
    a[0], a[1] = 1.0, tiny
    b = a.copy()
    b[1] = np.nextafter(tiny, np.float32(1.0))
    return a, b


def test_a_wrong_top1_inside_the_rounding_window_fails(db):
    c = db.create_collection("c", 8, metric="l2", index="flat")
    near, far = near_pair()
    q = np.zeros(8, np.float32)
    c.upsert("near", near)
    c.upsert("far", far)
    rng = np.random.default_rng(3)
    for i in range(20):
        c.upsert(f"o{i}", (rng.standard_normal(8) * 5 + 10).astype(np.float32))
    d_near, d_far = _canonical_py(near, q, Metric.L2), _canonical_py(far, q, Metric.L2)
    assert d_near < d_far and d_far - d_near < 1e-14, "the probe needs two rows a few ulps apart"

    cert = c.search(q, k=1, certify=True).certificate
    assert [h["id"] for h in cert["hits"]] == ["near"]
    assert c.verify(cert, q)["ok"]
    forged = copy.deepcopy(cert)
    forged["hits"] = [{"id": "far", "distance": d_far.hex()}]
    report = c.verify(forged, q)
    assert not report["ok"], "the library verifier accepted a wrong top-1"
    assert any(n.startswith("no row outside") and not ok for n, ok, _ in report["checks"])
    bundle = c.export_proof_bundle(forged, q)
    assert not standalone_ok(bundle)


def test_the_same_forgery_fails_in_the_dense_stage_of_a_hybrid_claim(db):
    c = db.create_collection("c", 8, metric="l2", index="flat")
    near, far = near_pair()
    q = np.zeros(8, np.float32)
    c.upsert("near", near, text="apple")
    c.upsert("far", far, text="pear")
    for i in range(5):
        c.upsert(f"o{i}", np.full(8, 3.0 + i, np.float32), text="plum")
    cert = c.search(q, text="apple", k=1, certify=True).certificate
    assert cert["claim"] == "exact_hybrid" and c.verify(cert, q)["ok"]
    fetch_k = cert["fusion"]["fetch_k"]
    if (
        fetch_k != 1
    ):  # the dense stage holds both rows; the window matters at the boundary of the list only
        pytest.skip(
            "the planner fetches more than one row; the dense test above covers the boundary"
        )
    from annex.certify_hybrid import fuse

    forged = copy.deepcopy(cert)
    d_far = _canonical_py(far, q, Metric.L2)
    forged["dense"]["hits"] = [{"id": "far", "distance": d_far.hex()}]
    lexical = [(h["id"], float.fromhex(h["score"])) for h in cert["lexical"]["hits"]]
    fusion = cert["fusion"]
    answer = fuse([("far", d_far)], lexical, 1, fusion["rrf_k"], fusion["weights"], Metric.L2)
    forged["hits"] = [{"id": d, "score": float(s).hex()} for d, s in answer]
    report = c.verify(forged, q)
    assert not report["ok"]
    failed = [n for n, ok, _ in report["checks"] if not ok]
    assert failed and all(
        n.startswith("dense") or n.startswith("the dense stage") for n in failed
    ), failed


def test_an_equal_row_taken_out_of_the_engines_tie_order_fails(db):
    c = db.create_collection("c", 6, metric="l2", index="flat")
    v = np.full(6, 0.25, np.float32)
    for i in range(5):
        c.upsert(f"same{i}", v)
    for i in range(10):
        c.upsert(f"far{i}", np.full(6, 5.0 + i, np.float32))
    q = np.zeros(6, np.float32)
    cert = c.search(q, k=2, certify=True).certificate
    assert [h["id"] for h in cert["hits"]] == ["same0", "same1"]
    report = c.verify(cert, q)
    assert report["ok"] and report["ties_within_rounding"] == 3
    swapped = copy.deepcopy(cert)
    swapped["hits"][1]["id"] = "same4"  # the same distance, but not the row the engine's rule picks
    assert not c.verify(swapped, q)["ok"]
    reordered = copy.deepcopy(cert)
    reordered["hits"].reverse()
    assert not c.verify(reordered, q)["ok"]


def equal_bm25_world(c):
    """Two documents whose BM25 scores are equal as real numbers (avgdl 3: tf 1 in 1 word, tf 2 in 3 words), so their
    float64 scores are equal or an ulp apart: well inside the old 1e-12 window."""
    tok = Tokenizer()
    texts = {"a": "xq", "b": "xq xq zz", "c": "pp rr vv ww yy"}
    assert [len(tok.tokenize(t)) for t in texts.values()] == [1, 3, 5]
    for i, (doc, text) in enumerate(texts.items()):
        c.upsert(doc, np.full(4, float(i), np.float32), text=text)


def test_lexical_hits_out_of_the_engines_order_fail(db):
    c = db.create_collection("c", 4, metric="l2", index="flat")
    equal_bm25_world(c)
    cert = c.search(text="xq", k=2, certify=True).certificate
    assert c.verify(cert, None)["ok"]
    lex = cert["lexical"]["hits"]
    assert sorted(h["id"] for h in lex) == ["a", "b"]
    forged = copy.deepcopy(cert)
    forged["lexical"]["hits"].reverse()
    forged["hits"].reverse()
    report = c.verify(forged, None)
    assert not report["ok"], "the library verifier accepted lexical hits out of the engine's order"


def test_a_left_out_candidate_above_the_last_hit_fails_by_any_margin():
    from annex.certify_hybrid import check_lexical

    checks = []

    def check(name, ok, detail=""):
        checks.append((name, bool(ok), detail))
        return bool(ok)

    above = math.nextafter(2.0, 3.0)
    # the claimed score is the recomputed one bit for bit: the verifier's arithmetic is the engine's, nothing to excuse
    check_lexical(check, {"a": 2.0, "b": above}, [("a", 2.0)], 1, 1, {"a": 0, "b": 1})
    assert not all(ok for _, ok, _ in checks)
    checks.clear()
    # equal scores: the tie rule decides (the lower row key ranks first)
    check_lexical(check, {"a": 2.0, "b": 2.0}, [("a", 2.0)], 1, 1, {"a": 5, "b": 1})
    assert not all(ok for _, ok, _ in checks)
    checks.clear()
    check_lexical(check, {"a": 2.0, "b": 2.0}, [("a", 2.0)], 1, 1, {"a": 1, "b": 5})
    assert all(ok for _, ok, _ in checks)
    checks.clear()
    # a claimed score an ulp off (another C library's log): rows within a few dozen ulps are ties, not more
    check_lexical(check, {"a": 2.0, "b": above}, [("a", math.nextafter(2.0, 0.0))], 1, 1, None)
    assert all(ok for _, ok, _ in checks)
    checks.clear()
    check_lexical(
        check, {"a": 2.0, "b": 2.0 * (1 + 1e-13)}, [("a", math.nextafter(2.0, 0.0))], 1, 1, None
    )
    assert not all(ok for _, ok, _ in checks), "1e-13 relative is far more than a logarithm's ulp"


# ---- 2. numbers of the wrong JSON type ------------------------------------------------------------------------------


def dense_world(db):
    c = db.create_collection("c", 8, metric="l2", index="flat")
    rng = np.random.default_rng(9)
    for i in range(40):
        c.upsert(
            f"d{i}",
            rng.standard_normal(8).astype(np.float32),
            {"g": i % 2},
            text=f"w{i % 7} common",
        )
    return c, rng.standard_normal(8).astype(np.float32)


def set_path(doc, path, value):
    *head, last = path
    for p in head:
        doc = doc[p]
    doc[last] = value


DENSE_TYPE_FORGERIES = [
    (("scope", "rows"), "str"),
    (("scope", "rows"), "float"),
    (("scope", "rows"), "half"),
    (("k",), "str"),
    (("k",), "float"),
    (("k",), "bool"),
    (("dim",), "str"),
    (("dim",), "float"),
    (("snapshot",), "str"),
    (("snapshot",), "float"),
]


def retype(value, how):
    return {
        "str": str(value),
        "float": float(value),
        "half": value + 0.5,
        "bool": bool(value),
    }[how]


@pytest.mark.parametrize(("path", "how"), DENSE_TYPE_FORGERIES)
def test_a_dense_certificate_with_a_mistyped_number_fails_in_both_verifiers(db, path, how):
    c, q = dense_world(db)
    k = 1 if how == "bool" else 5
    cert = c.search(q, k=k, filter={"g": 0}, certify=True).certificate
    assert c.verify(cert, q)["ok"]
    bad = copy.deepcopy(cert)
    value = bad
    for p in path:
        value = value[p]
    set_path(bad, path, retype(value, how))
    assert not c.verify(bad, q)["ok"], f"{'.'.join(path)}={retype(value, how)!r} was accepted"
    assert not standalone_ok(c.export_proof_bundle(cert, q) | {"certificate": bad})


HYBRID_TYPE_FORGERIES = [
    (("fusion", "fetch_k"), lambda v: str(v)),
    (("fusion", "fetch_k"), lambda v: float(v)),
    (("fusion", "rrf_k"), lambda v: str(v)),
    (("fusion", "rrf_k"), lambda v: True),
    (("fusion", "rrf_k"), lambda v: float("nan")),
    (("fusion", "weights"), lambda v: [str(v[0]), v[1]]),
    (("fusion", "weights"), lambda v: v[:1]),
    (("fusion", "weights"), lambda v: {"0": v[0], "1": v[1]}),
    (("k",), lambda v: str(v)),
    (("k",), lambda v: float(v)),
    (("snapshot",), lambda v: str(v)),
    (("dim",), lambda v: float(v)),
    (("lexical", "corpus", "rows"), lambda v: str(v)),
    (("lexical", "candidates", "rows"), lambda v: float(v)),
]


@pytest.mark.parametrize(("path", "change"), HYBRID_TYPE_FORGERIES)
def test_a_hybrid_certificate_with_a_mistyped_number_fails_in_both_verifiers(db, path, change):
    c, q = dense_world(db)
    cert = c.search(q, text="common w3", k=3, certify=True).certificate
    assert c.verify(cert, q)["ok"]
    bad = copy.deepcopy(cert)
    value = bad
    for p in path:
        value = value[p]
    set_path(bad, path, change(value))
    assert not c.verify(bad, q)["ok"], f"{'.'.join(path)}={change(value)!r} was accepted"
    assert not standalone_ok(c.export_proof_bundle(cert, q) | {"certificate": bad})


def test_an_integer_rrf_k_and_weights_are_the_same_numbers(db):
    """JSON does not tell 60 from 60.0; a certificate rewritten by another JSON library still verifies (unsigned)."""
    c, q = dense_world(db)
    cert = c.search(q, text="common w3", k=3, certify=True).certificate
    cert["fusion"]["rrf_k"] = int(cert["fusion"]["rrf_k"])
    cert["fusion"]["weights"] = [int(w) for w in cert["fusion"]["weights"]]
    assert c.verify(cert, q)["ok"]
    assert standalone_ok(c.export_proof_bundle(cert, q))


# ---- 3. filters JSON cannot carry -----------------------------------------------------------------------------------


@pytest.mark.parametrize("signed", [False, True])
@pytest.mark.parametrize(
    "bad", [math.inf, -math.inf, math.nan, np.float32(0.5), np.float64(np.inf)]
)
def test_a_filter_json_cannot_carry_is_refused_not_crashed(db, signed, bad):
    c, q = dense_world(db)
    if signed:
        c.signing_key = SigningKey.generate()
    with pytest.raises(QueryError):
        c.search(q, k=3, filter={"x": {"$lt": bad}}, certify=True)
    with pytest.raises(QueryError):
        c.search(q, text="common", k=3, filter={"x": {"$lt": bad}}, certify=True)


@pytest.mark.parametrize(
    "flt",
    [
        {"g": np.int64(1)},
        {"g": {"$in": [np.int32(0), 5]}},
        {"g": {"$in": {1, 0}}},
        {"g": {"$between": (np.int64(0), 0.5)}},
        {"g": {"$gte": np.float64(0.5)}},
        {"g": {"$exists": np.bool_(True)}, "x": {"$ne": np.str_("y")}},
    ],
)
def test_numpy_values_and_operand_tuples_become_the_json_the_verifiers_recompile(db, flt):
    c, q = dense_world(db)
    c.signing_key = SigningKey.generate()
    for text in (None, "common"):
        res = c.search(q, text=text, k=3, filter=flt, certify=True)
        cert = res.certificate
        wire = json.loads(json.dumps(cert, allow_nan=False))
        assert wire == cert, "the certificate is not plain JSON"
        report = c.verify(wire, q)
        assert report["ok"], report["checks"]
        assert report["signature"]["valid"]
        assert standalone_ok(c.export_proof_bundle(wire, q))
        plain = c.search(q, text=text, k=3, filter=json.loads(json.dumps(wire["filter"])))
        assert res.ids() == plain.ids()


def test_the_certificate_does_not_alias_the_callers_filter(db):
    c, q = dense_world(db)
    flt = {"g": {"$in": [0]}}
    cert = c.search(q, k=3, filter=flt, certify=True).certificate
    flt["g"]["$in"].append(1)
    assert cert["filter"] == {"g": {"$in": [0]}}
    assert c.verify(cert, q)["ok"]


def test_a_filter_json_cannot_carry_is_refused_before_the_search_runs(db, monkeypatch):
    # Refusing after the search was correct but wasteful, and the search ran on the caller's object rather than
    # on the copy the certificate carries; the filter is now converted first.
    import annex.db as dbmod

    c, q = dense_world(db)
    compiled = []
    real = dbmod.compile_filter
    monkeypatch.setattr(dbmod, "compile_filter", lambda spec: compiled.append(spec) or real(spec))
    with pytest.raises(QueryError):
        c.search(q, k=3, filter={"x": {"$lt": math.inf}}, certify=True)
    assert compiled == []
    c.search(q, k=3, filter={"g": {"$in": {1, 0}}}, certify=True)
    assert compiled and all(spec == {"g": {"$in": [0, 1]}} for spec in compiled)


def test_certificate_filter_refuses_what_would_change_meaning():
    from annex.certify import certificate_filter

    assert certificate_filter(None) is None
    assert certificate_filter({"a": {"$in": (1, 2)}}) == {"a": {"$in": [1, 2]}}
    for bad in (
        {"a": (1, 2)},  # a tuple never equals the list JSON makes of it
        {"a": {"$eq": np.float32(0.1)}},
        {1: 2},
        {"a": b"x"},
        {"a": {"$in": [math.nan]}},
    ):
        with pytest.raises(QueryError):
            certificate_filter(bad)
