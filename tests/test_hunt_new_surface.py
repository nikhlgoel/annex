"""Bugs found by hunting the new surface (certify, the facades, the importers). Each test failed on the code before its fix."""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from annex import Database
from annex.compat import faiss as afaiss
from annex.compat import hnswlib as ahnsw
from annex.migrate import import_arrays, import_jsonl

RNG = np.random.default_rng(21)
D = RNG.standard_normal((80, 8)).astype(np.float32)
Q = RNG.standard_normal((3, 8)).astype(np.float32)


def hidx(space="l2", n=80):
    i = ahnsw.Index(space, 8)
    i.init_index(200)
    i.add_items(D[:n])
    i.set_ef(200)
    return i


# ----------------------------------------------------------------------------- hnswlib facade
@pytest.mark.parametrize("bad", [[-3], [1.5], [2**64], ["a"], [True]])
def test_labels_must_be_non_negative_integers(bad):
    with pytest.raises(ValueError):
        ahnsw.Index("l2", 8).init_index(10) or hidx().add_items(D[:1], bad)


def test_large_labels_round_trip():
    i = ahnsw.Index("l2", 8)
    i.init_index(10)
    i.add_items(D[:2], np.array([2**63 + 5, 2**64 - 1], dtype=np.uint64))
    assert sorted(i.get_ids_list()) == [2**63 + 5, 2**64 - 1]
    assert int(i.knn_query(D[:1], 1)[0][0, 0]) == 2**63 + 5


def test_re_adding_a_deleted_label_does_not_count_twice():
    i = hidx(n=10)
    i.mark_deleted(3)
    i.add_items(D[:1], [3])
    assert i.get_current_count() == 10 and 3 in i.get_ids_list()


def test_a_selective_filter_still_finds_its_k_answers():
    big = RNG.standard_normal((1500, 8)).astype(np.float32)
    i = ahnsw.Index("l2", 8)
    i.init_index(1600)
    i.add_items(big)
    i.set_ef(200)
    keep = {
        7,
        411,
        963,
        1377,
    }  # 0.3% of the labels: a search that asks for a wider list and filters it finds almost none of them
    labels = i.knn_query(Q[:1], k=4, filter=lambda lb: lb in keep)[0][0]
    d = ((big - Q[0]) ** 2).sum(1)
    assert [int(x) for x in labels] == sorted(keep, key=lambda lb: d[lb])


def test_save_index_never_replaces_a_directory_that_is_not_its_own(tmp_path):
    (tmp_path / "precious.txt").write_text("keep me")
    with pytest.raises(FileExistsError):
        hidx().save_index(str(tmp_path))
    assert (tmp_path / "precious.txt").read_text() == "keep me"
    hidx().save_index(str(tmp_path / "mine"))
    hidx().save_index(str(tmp_path / "mine"))  # its own earlier save may be replaced


def test_load_index_refuses_another_space_or_dimension(tmp_path):
    hidx("l2").save_index(str(tmp_path / "s"))
    with pytest.raises(RuntimeError):
        ahnsw.Index("cosine", 8).load_index(str(tmp_path / "s"))
    with pytest.raises(RuntimeError):
        ahnsw.Index("l2", 5).load_index(str(tmp_path / "s"))


def test_faiss_write_index_never_replaces_a_foreign_directory(tmp_path):
    (tmp_path / "precious.txt").write_text("keep me")
    idx = afaiss.IndexFlatL2(8)
    idx.add(D[:5])
    with pytest.raises(FileExistsError):
        afaiss.write_index(idx, str(tmp_path))
    assert (tmp_path / "precious.txt").exists()


# ----------------------------------------------------------------------------- importers
def test_an_empty_source_is_an_error_that_says_so(tmp_path):
    (tmp_path / "e.jsonl").write_text("")
    with Database(tmp_path / "db") as db, pytest.raises(ValueError, match="no usable records"):
        import_jsonl(db, "c", tmp_path / "e.jsonl", metric="l2", index="flat")
    with Database(tmp_path / "db2") as db, pytest.raises(ValueError, match="no vectors"):
        import_arrays(db, "c", np.empty((0, 8)), metric="l2", index="flat")


def test_one_bad_row_does_not_reject_the_rows_around_it(tmp_path):
    x = D[:6].copy()
    x[2, 3] = np.nan
    with Database(tmp_path / "db") as db:
        rep = import_arrays(
            db,
            "c",
            x,
            ids=["a", "b", "c", None, "e", "f"],
            metadata=[None, [1], None, None, {"k": float("nan")}, None],
            metric="l2",
            index="flat",
        )
        assert rep.written == 2 and len(rep.skipped) == 4, rep.skipped
        assert {h for h in ["a", "f"] if h in db.open_collection("c")} == {"a", "f"}
        assert any("NaN or infinity" in s for s in rep.skipped) and any(
            "null id" in s for s in rep.skipped
        )
        assert any("not an object" in s for s in rep.skipped)


def test_cosine_import_skips_zero_vectors_and_names_them(tmp_path):
    x = D[:3].copy()
    x[1] = 0
    with Database(tmp_path / "db") as db:
        rep = import_arrays(db, "c", x, metric="cosine", index="flat")
        assert rep.written == 2 and "zero vector" in rep.skipped[0]


def test_importing_into_an_existing_collection_with_another_metric_is_refused(tmp_path):
    with Database(tmp_path / "db") as db:
        import_arrays(db, "c", D[:5], metric="l2", index="flat")
        with pytest.raises(ValueError, match="metric"):
            import_arrays(db, "c", D[5:8], metric="cosine", index="flat")
        assert len(db.open_collection("c")) == 5


def test_jsonl_bad_lines_are_named_and_skipped_not_fatal(tmp_path):
    ok = json.dumps({"id": "a", "vector": D[0].tolist()})
    lines = [
        ok,
        "{oops",
        json.dumps({"id": "b", "vector": [1, 2]}),
        json.dumps({"id": "c", "vector": ["x"] * 8}),
        json.dumps({"id": "d", "vector": D[1].tolist()}),
        json.dumps({"id": "e"}),
    ]
    (tmp_path / "x.jsonl").write_text("\n".join(lines))
    with Database(tmp_path / "db") as db:
        rep = import_jsonl(db, "c", tmp_path / "x.jsonl", metric="l2", index="flat")
        assert rep.written == 2 and rep.read == 6
        assert [s.split(":")[0] for s in rep.skipped] == ["line 2", "line 3", "line 4", "line 6"]


# ----------------------------------------------------------------------------- the verifier takes untrusted input
@pytest.fixture
def cert_case(tmp_path):
    db = Database(tmp_path / "db")
    c = db.create_collection("c", 8, metric="l2", index="flat")
    for i in range(60):
        c.upsert(f"d{i}", D[i])
    yield c, c.search(Q[0], k=3, certify=True).certificate
    db.close()


def test_a_certificate_repeating_the_nearest_hit_is_rejected(cert_case):
    c, cert = cert_case
    bad = copy.deepcopy(cert)
    bad["hits"] = [cert["hits"][0]] * 3  # "the 3 nearest are the nearest, three times"
    assert not c.verify(bad, Q[0])["ok"]


@pytest.mark.parametrize(
    "mutate",
    [
        lambda c: None,
        lambda c: {},
        lambda c: {"format": "annex-certificate/1", "claim": "exact_top_k"},
        lambda c: {**c, "hits": 5},
        lambda c: {**c, "hits": [{"nope": 1}]},
        lambda c: {**c, "hits": [{"id": "d1"}]},
        lambda c: {**c, "scope": None},
        lambda c: {**c, "k": "three"},
        lambda c: {**c, "snapshot": "x"},
        lambda c: {**c, "dim": None},
    ],
)
def test_a_malformed_certificate_fails_cleanly(cert_case, mutate):
    c, cert = cert_case
    report = c.verify(mutate(copy.deepcopy(cert)), Q[0])
    assert report["ok"] is False


def test_a_certificate_cannot_speak_for_a_snapshot_that_does_not_exist_yet(cert_case):
    c, cert = cert_case
    assert not c.verify({**cert, "snapshot": c.current_seq + 10}, Q[0])["ok"]


def test_an_old_certificate_after_vacuum_fails_instead_of_passing_on_less(cert_case):
    c, _ = cert_case
    snap = c.snapshot()
    cert = c.search(Q[0], k=3, certify=True, snapshot=snap).certificate
    snap.close()
    for i in range(0, 60, 2):
        c.upsert(f"d{i}", D[i] + 1.0)  # the rows the certificate was about are replaced
    c.vacuum()
    report = c.verify(cert, Q[0])
    assert not report["ok"] or c.search(Q[0], k=3, certify=True).ids() is not None
    assert report["ok"] is False, "versions the certificate named are gone: it must say so"
