"""The importers for hnswlib and FAISS files, read with the real packages (skipped when they are not installed)."""

from __future__ import annotations

import subprocess
import sys
import textwrap

import numpy as np
import pytest

from annex import Database, migrate

D = np.random.default_rng(11).standard_normal((40, 8)).astype(np.float32)


@pytest.fixture
def hnswlib_file(tmp_path):
    hnswlib = pytest.importorskip("hnswlib")
    idx = hnswlib.Index(space="l2", dim=8)
    idx.init_index(max_elements=100, ef_construction=50, M=8)
    idx.add_items(D[:30], np.arange(1000, 1030))
    idx.save_index(str(tmp_path / "h.bin"))
    return tmp_path / "h.bin"


@pytest.mark.parametrize("wrong", [4, 16])
def test_an_hnswlib_file_read_with_another_dimension_is_refused(tmp_path, hnswlib_file, wrong):
    # before: the library read the file with the size it was told and 30 shifted vectors were imported without a word
    with Database(tmp_path / "db") as db:
        with pytest.raises(ValueError, match="8 numbers"):
            migrate.import_hnswlib(db, "c", hnswlib_file, dim=wrong, space="l2", index="flat")
        assert db.list_collections() == []
        rep = migrate.import_hnswlib(db, "c", hnswlib_file, dim=8, space="l2", index="flat")
        assert rep.written == 30
        assert np.array_equal(db.open_collection("c").get("1003", include_vector=True).vector, D[3])


def test_a_damaged_hnswlib_file_is_a_value_error(tmp_path, hnswlib_file):
    # before: RuntimeError from the library
    raw = hnswlib_file.read_bytes()
    cases = {
        "empty": b"",
        "short": raw[:20],
        "half": raw[: len(raw) // 2],
        "junk": bytes(range(256)) * 20,
    }
    with Database(tmp_path / "db") as db:
        for label, content in cases.items():
            bad = tmp_path / f"{label}.bin"
            bad.write_bytes(content)
            with pytest.raises(ValueError):
                migrate.import_hnswlib(db, "c", bad, dim=8, space="l2", index="flat")
        with pytest.raises(OSError):
            migrate.import_hnswlib(db, "c", tmp_path / "gone.bin", dim=8, space="l2", index="flat")
        with pytest.raises(ValueError, match="space"):
            migrate.import_hnswlib(db, "c", hnswlib_file, dim=8, space="zzz", index="flat")
        with pytest.raises(ValueError, match="dim"):
            migrate.import_hnswlib(db, "c", hnswlib_file, dim=0, space="l2", index="flat")
        assert db.list_collections() == []


def test_hnswlib_labels_marked_deleted_are_left_out(tmp_path):
    # before: "Label not found" from get_items, so one deleted element made the whole file unimportable
    hnswlib = pytest.importorskip("hnswlib")
    idx = hnswlib.Index(space="l2", dim=8)
    idx.init_index(max_elements=50)
    idx.add_items(D[:10], np.arange(10))
    idx.mark_deleted(3)
    idx.mark_deleted(7)
    idx.save_index(str(tmp_path / "d.bin"))
    with Database(tmp_path / "db") as db:
        rep = migrate.import_hnswlib(db, "c", tmp_path / "d.bin", dim=8, space="l2", index="flat")
        assert rep.written == 8 and any("2 labels marked deleted" in n for n in rep.notes)
        assert "3" not in db.open_collection("c") and "4" in db.open_collection("c")


def test_an_hnswlib_file_with_no_element_says_so(tmp_path):
    hnswlib = pytest.importorskip("hnswlib")
    idx = hnswlib.Index(space="l2", dim=8)
    idx.init_index(max_elements=10)
    idx.save_index(str(tmp_path / "e.bin"))
    with Database(tmp_path / "db") as db, pytest.raises(ValueError, match="no vectors"):
        migrate.import_hnswlib(db, "c", tmp_path / "e.bin", dim=8, space="l2", index="flat")


def test_a_damaged_faiss_file_is_a_value_error(tmp_path):
    faiss = pytest.importorskip("faiss")
    index = faiss.IndexFlatL2(8)
    index.add(D[:20])
    faiss.write_index(index, str(tmp_path / "f.idx"))
    raw = (tmp_path / "f.idx").read_bytes()
    with Database(tmp_path / "db") as db:
        for label, content in {
            "empty": b"",
            "half": raw[: len(raw) // 2],
            "junk": bytes(range(250)),
        }.items():
            bad = tmp_path / f"{label}.idx"
            bad.write_bytes(content)
            with pytest.raises(ValueError, match="FAISS"):
                migrate.import_faiss(db, "c", bad, index="flat")
        with pytest.raises(OSError):
            migrate.import_faiss(db, "c", tmp_path / "gone.idx", index="flat")
        with pytest.raises(OSError):
            migrate.import_faiss(db, "c", tmp_path, index="flat")
        assert db.list_collections() == []


@pytest.mark.parametrize("which", ["fast-scan", "deduplicated", "not reversible"])
def test_a_faiss_index_that_cannot_give_vectors_back_is_refused_not_a_process_abort(
    tmp_path, which
):
    # some index types kill the process when asked for their vectors (IVF with fast-scan codes: a segmentation
    # fault), one keeps repeated vectors out of its lists; it runs in a child process so that a regression fails this
    # test instead of killing the test run
    faiss = pytest.importorskip("faiss")
    x = np.random.default_rng(0).standard_normal((300, 8)).astype(np.float32)
    if which == "fast-scan":
        index = faiss.index_factory(8, "IVF4,PQ2x4fs")
        index.train(x)
        index.add(x)
    elif which == "deduplicated":
        index = faiss.IndexIVFFlatDedup(faiss.IndexFlatL2(8), 8, 4)
        index.train(x)
        index.add(np.vstack([x[:20], x[:5]]))
    else:
        index = faiss.index_factory(8, "ITQ4,LSH")
        index.train(x)
        index.add(x[:20])
    faiss.write_index(index, str(tmp_path / "x.idx"))
    code = textwrap.dedent(
        f"""
        import sys
        from annex import Database
        from annex.migrate import import_faiss
        with Database({str(tmp_path / "db")!r}) as db:
            try:
                import_faiss(db, "c", {str(tmp_path / "x.idx")!r}, index="flat")
            except ValueError as exc:
                if db.list_collections() == [] and "cannot give its vectors back" in str(exc):
                    print("refused:", exc)
                    sys.exit(0)
        sys.exit(3)
        """
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0 and "refused:" in done.stdout, (done.returncode, done.stderr[-500:])


def test_a_faiss_index_that_compresses_its_vectors_says_so(tmp_path):
    # before: the decoded approximations were imported as if they were the original vectors
    faiss = pytest.importorskip("faiss")
    rng = np.random.default_rng(0)
    x = rng.standard_normal((300, 8)).astype(np.float32)
    pq = faiss.IndexPQ(8, 2, 4)
    pq.train(x)
    pq.add(x)
    faiss.write_index(pq, str(tmp_path / "pq.idx"))
    flat = faiss.IndexFlatL2(8)
    flat.add(x)
    faiss.write_index(flat, str(tmp_path / "flat.idx"))
    with Database(tmp_path / "db") as db:
        lossy = migrate.import_faiss(db, "p", tmp_path / "pq.idx", index="flat")
        exact = migrate.import_faiss(db, "f", tmp_path / "flat.idx", index="flat")
        assert any("compressed" in n for n in lossy.notes)
        assert not any("compressed" in n for n in exact.notes)


@pytest.mark.parametrize("factory", ["IVF4,PQ4+2", "IVF4,RaBitQ", "IVF4,FlatPanorama"])
@pytest.mark.parametrize("direct_map", [False, True])
def test_ivf_indexes_whose_lists_can_be_read_are_imported(tmp_path, factory, direct_map):
    faiss = pytest.importorskip("faiss")
    rows = np.random.default_rng(3).normal(size=(700, 8)).astype(np.float32)
    try:
        index = faiss.index_factory(8, factory)
    except RuntimeError:
        pytest.skip(f"this FAISS has no {factory}")
    index.train(rows)
    index.add(rows)
    if direct_map:
        index.make_direct_map()
    faiss.write_index(index, str(tmp_path / "ivf.faiss"))
    db = Database(tmp_path / "db")
    report = migrate.import_faiss(db, "c", tmp_path / "ivf.faiss")
    assert report.written == 700 and len(db.open_collection("c")) == 700
    db.close()
