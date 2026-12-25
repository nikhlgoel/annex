"""The hnswlib and FAISS facades and the importers: same shapes and distance conventions, exact on small data."""

from __future__ import annotations

import json

import numpy as np
import pytest

from annex import Database
from annex.compat import faiss as afaiss
from annex.compat import hnswlib as ahnsw
from annex.migrate import import_arrays, import_jsonl, import_npy

RNG = np.random.default_rng(5)
DATA = RNG.standard_normal((400, 16)).astype(np.float32)
QUERIES = RNG.standard_normal((9, 16)).astype(np.float32)


def brute(metric: str, k: int):
    if metric == "l2":
        d = ((QUERIES[:, None, :] - DATA[None]) ** 2).sum(-1)
    elif metric == "ip":
        d = 1.0 - QUERIES @ DATA.T
    else:
        a = DATA / np.linalg.norm(DATA, axis=1, keepdims=True)
        b = QUERIES / np.linalg.norm(QUERIES, axis=1, keepdims=True)
        d = 1.0 - b @ a.T
    order = np.argsort(d, axis=1)[:, :k]
    return order, np.take_along_axis(d, order, axis=1)


@pytest.mark.parametrize("space", ["l2", "ip", "cosine"])
def test_hnswlib_facade_has_the_library_shapes_and_distances(space):
    idx = ahnsw.Index(space, 16)
    idx.init_index(max_elements=500, M=16, ef_construction=200)
    idx.add_items(DATA)
    idx.set_ef(200)
    labels, dist = idx.knn_query(QUERIES, k=5)
    assert (
        labels.shape == dist.shape == (9, 5)
        and labels.dtype == np.uint64
        and dist.dtype == np.float32
    )
    want_l, want_d = brute(space, 5)
    assert (labels.astype(np.int64) == want_l).all()
    assert np.allclose(dist, want_d, atol=1e-4)
    assert idx.get_current_count() == 400 and idx.get_max_elements() == 500


def test_hnswlib_facade_ids_delete_filter_resize_and_errors():
    idx = ahnsw.Index("l2", 16)
    idx.init_index(max_elements=500)
    ids = np.arange(1000, 1400)
    idx.add_items(DATA, ids)
    assert idx.get_ids_list()[:2] == [1000, 1001]
    assert np.allclose(idx.get_items([1003])[0], DATA[3])
    idx.set_ef(200)
    first = int(idx.knn_query(QUERIES[:1], k=1)[0][0, 0])
    idx.mark_deleted(first)
    assert int(idx.knn_query(QUERIES[:1], k=1)[0][0, 0]) != first
    only_even = idx.knn_query(QUERIES[:1], k=3, filter=lambda lb: lb % 2 == 0)[0][0]
    assert all(int(x) % 2 == 0 for x in only_even)
    with pytest.raises(RuntimeError):
        idx.add_items(RNG.standard_normal((200, 16)).astype(np.float32))  # past max_elements
    idx.resize_index(2000)
    with pytest.raises(NotImplementedError):
        idx.unmark_deleted(first)
    with pytest.raises(RuntimeError):
        ahnsw.Index("l2", 16).knn_query(QUERIES, k=1)  # not initialised


def test_hnswlib_facade_saves_and_loads(tmp_path):
    idx = ahnsw.Index("cosine", 16)
    idx.init_index(max_elements=500)
    idx.add_items(DATA)
    idx.set_ef(200)
    want = idx.knn_query(QUERIES, k=4)
    idx.save_index(str(tmp_path / "saved"))
    other = ahnsw.Index("cosine", 16)
    other.load_index(str(tmp_path / "saved"))
    other.set_ef(200)
    got = other.knn_query(QUERIES, k=4)
    assert (got[0] == want[0]).all() and np.allclose(got[1], want[1])


def test_faiss_flat_facades_match_brute_force():
    l2 = afaiss.IndexFlatL2(16)
    l2.add(DATA)
    D, I = l2.search(QUERIES, 6)  # noqa: E741
    want_i, want_d = brute("l2", 6)
    assert (want_i == I).all() and np.allclose(D, want_d, atol=1e-4) and l2.ntotal == 400

    ip = afaiss.IndexFlatIP(16)
    ip.add(DATA)
    D, I = ip.search(QUERIES, 6)  # noqa: E741
    sims = QUERIES @ DATA.T
    assert (np.argsort(-sims, axis=1)[:, :6] == I).all()
    assert (
        np.allclose(D, -np.sort(-sims, axis=1)[:, :6], atol=1e-4)
        and (np.diff(D, axis=1) <= 1e-6).all()
    )


def test_faiss_pads_missing_results_and_reconstructs():
    idx = afaiss.IndexFlatL2(16)
    idx.add(DATA[:3])
    D, I = idx.search(QUERIES[:2], 5)  # noqa: E741
    assert (I[:, 3:] == -1).all() and np.isinf(D[:, 3:]).all()
    assert np.allclose(idx.reconstruct(2), DATA[2]) and idx.reconstruct_n(0, 3).shape == (3, 16)
    with pytest.raises(NotImplementedError):
        idx.remove_ids(np.array([0]))


def test_faiss_hnsw_facade_and_persistence(tmp_path):
    idx = afaiss.IndexHNSWFlat(16, 16)
    idx.add(DATA)
    idx.hnsw.efSearch = 200
    D, I = idx.search(QUERIES, 3)  # noqa: E741
    assert (I[:, 0] == brute("l2", 1)[0][:, 0]).all()
    afaiss.write_index(idx, str(tmp_path / "h"))
    back = afaiss.read_index(str(tmp_path / "h"))
    back.hnsw.efSearch = 200
    assert (back.search(QUERIES, 3)[1] == I).all() and back.ntotal == 400


def test_import_arrays_keeps_ids_metadata_and_reports_what_it_skips(tmp_path):
    with Database(tmp_path / "db") as db:
        rep = import_arrays(
            db,
            "c",
            DATA[:5],
            ids=["a", "b", "a", "d", ""],
            metadata=[{"year": 1}, {"_scope": "x"}, None, {"tags": ["t"]}, None],
            texts=["t0", None, None, None, None],
            metric="l2",
            index="flat",
        )
        assert rep.read == 5 and rep.written == 3 and len(rep.skipped) == 2
        assert rep.skipped[0] == "row 0: duplicate id 'a'; replaced by row 2"
        c = db.open_collection("c")
        assert c.get("a").text is None and c.get("a").metadata == {}  # the later row of the two
        assert "imported_scope" in c.get("b").metadata and "_scope" not in c.get("b").metadata, (
            "a foreign field must not become a reserved one"
        )
        assert any("_scope" in n for n in rep.notes)


def test_import_jsonl_and_npy_accept_other_systems_field_names(tmp_path):
    lines = [
        {"id": "x1", "embedding": DATA[0].tolist(), "payload": {"k": 1}, "document": "hello"},
        {"id": "x2", "vector": DATA[1].tolist(), "metadata": {"k": 2}},
    ]
    p = tmp_path / "in.jsonl"
    p.write_text("\n".join(json.dumps(x) for x in lines))
    np.save(tmp_path / "v.npy", DATA[:10])
    with Database(tmp_path / "db") as db:
        rep = import_jsonl(db, "j", p, metric="l2", index="flat")
        assert rep.written == 2 and db.open_collection("j").get("x1").text == "hello"
        assert db.open_collection("j").get("x2").metadata == {"k": 2}
        rep = import_npy(db, "n", tmp_path / "v.npy", metric="l2", index="flat")
        assert rep.written == 10
        res = db.open_collection("n").search(DATA[3], k=1)
        assert res.ids() == ["3"]


def test_importing_from_the_real_libraries_when_installed(tmp_path):
    faiss = pytest.importorskip("faiss")
    hnswlib = pytest.importorskip("hnswlib")
    from annex.migrate import import_faiss, import_hnswlib

    fi = faiss.IndexFlatL2(16)
    fi.add(DATA)
    faiss.write_index(fi, str(tmp_path / "f.idx"))
    hi = hnswlib.Index(space="cosine", dim=16)
    hi.init_index(max_elements=500, ef_construction=100, M=16)
    hi.add_items(DATA, np.arange(400))
    hi.save_index(str(tmp_path / "h.bin"))
    with Database(tmp_path / "db") as db:
        assert import_faiss(db, "f", tmp_path / "f.idx", index="flat").written == 400
        assert (
            import_hnswlib(
                db, "h", tmp_path / "h.bin", dim=16, space="cosine", index="flat"
            ).written
            == 400
        )
        want = brute("l2", 3)[0]
        got = [db.open_collection("f").search(q, k=3).ids() for q in QUERIES]
        assert [[int(i) for i in g] for g in got] == want.tolist()
