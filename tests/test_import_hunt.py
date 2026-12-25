"""The importers and the ``annex import`` command under damaged files, a crash and concurrent writers (limit L11).

Each test here failed on the code before the fix (see the comment on it). The tests that read files written by the
real ``faiss`` and ``hnswlib`` packages are in ``test_import_real_libs.py``.
"""

from __future__ import annotations

import json
import shutil
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest

from annex import Database, migrate
from annex.compat import faiss as afaiss
from annex.compat import hnswlib as ahnsw
from annex.db import Collection
from annex.errors import ConfigError
from annex.migrate import import_arrays, import_jsonl, import_npy

RNG = np.random.default_rng(11)
D = RNG.standard_normal((40, 8)).astype(np.float32)
V = json.dumps(D[0].tolist())


def line(doc_id="a", **kw) -> str:
    rec = {"id": doc_id, "vector": D[0].tolist()}
    rec.update(kw)
    return json.dumps(rec)


def jsonl(tmp_path, content: bytes | str, name="in.jsonl") -> Path:
    p = tmp_path / name
    p.write_bytes(content if isinstance(content, bytes) else content.encode())
    return p


def small_batches(monkeypatch, size: int) -> None:
    monkeypatch.setattr(migrate, "BATCH", size)


# --------------------------------------------------------------------------- the file as the source wrote it
def test_a_byte_order_mark_does_not_cost_the_first_record(tmp_path):
    # before: line 1 was "not valid JSON" because the BOM stayed in front of the brace, and the first record was lost
    p = jsonl(
        tmp_path, b"\xef\xbb\xbf" + line("a").encode() + b"\r\n" + line("b").encode() + b"\r\n"
    )
    with Database(tmp_path / "db") as db:
        rep = import_jsonl(db, "c", p, metric="l2", index="flat")
        assert rep.written == 2 and not rep.skipped
        assert "a" in db.open_collection("c")


def test_a_json_integer_of_hundreds_of_digits_is_one_skipped_line(tmp_path):
    # before: OverflowError out of numpy, which ended the import (and showed a traceback in the CLI)
    vec = [10**400, *D[0, 1:].tolist()]
    p = jsonl(tmp_path, line("a", vector=vec) + "\n" + line("b") + "\n")
    with Database(tmp_path / "db") as db:
        rep = import_jsonl(db, "c", p, metric="l2", index="flat")
        assert rep.written == 1 and rep.skipped[0].startswith("line 1:")
        with pytest.raises(ValueError, match="numbers"):
            import_arrays(db, "d", [[10**400, 1], [1, 2]], metric="l2", index="flat")


def test_an_id_that_is_not_a_string_or_number_is_skipped_not_stored_as_a_python_repr(tmp_path):
    p = jsonl(tmp_path, "\n".join([line({"x": 1}), line([1]), line(True), line("ok")]))
    with Database(tmp_path / "db") as db:
        rep = import_jsonl(db, "c", p, metric="l2", index="flat")
        assert rep.written == 1 and len(rep.skipped) == 3
        assert list(db.open_collection("c")._current) == ["ok"]


def test_a_text_that_is_not_a_string_is_skipped_not_stored_as_a_python_repr(tmp_path):
    p = jsonl(tmp_path, "\n".join([line("a", text=["x", "y"]), line("b", text="fine")]))
    with Database(tmp_path / "db") as db:
        rep = import_jsonl(db, "c", p, metric="l2", index="flat")
        assert rep.written == 1 and "text" in rep.skipped[0]
        assert db.open_collection("c").get("b").text == "fine"


def test_a_field_renamed_for_its_underscore_never_overwrites_a_field_the_source_has(tmp_path):
    with Database(tmp_path / "db") as db:
        import_arrays(
            db,
            "c",
            D[:1],
            ids=["a"],
            metadata=[{"_a": 1, "imported_a": 2}],
            metric="l2",
            index="flat",
        )
        assert sorted(db.open_collection("c").get("a").metadata.values()) == [1, 2]


# --------------------------------------------------------------------------- vectors the engine would refuse
def test_a_cosine_vector_too_short_or_too_long_to_normalise_costs_only_its_own_row(
    tmp_path, monkeypatch
):
    # before: the write refused the whole batch, the SchemaError ended the import, and earlier batches stayed written
    small_batches(monkeypatch, 3)
    x = np.vstack(
        [D[:4], np.full((1, 8), 1e-30, np.float32), D[4:7], np.full((1, 8), 3e38, np.float32)]
    )
    with Database(tmp_path / "db") as db:
        rep = import_arrays(db, "c", x, metric="cosine", index="flat")
        assert rep.written == 7 and len(rep.skipped) == 2, rep.skipped
        assert rep.skipped[0].startswith("row 4") and rep.skipped[1].startswith("row 8")


def test_a_source_with_no_valid_row_leaves_no_collection_behind(tmp_path):
    # before: an empty collection stayed, and its metric then refused the corrected import
    bad = np.full((3, 8), np.nan, np.float32)
    with Database(tmp_path / "db") as db:
        rep = import_arrays(db, "c", bad, metric="cosine", index="flat")
        assert rep.written == 0 and db.list_collections() == []
        assert import_arrays(db, "c", D[:3], metric="l2", index="flat").written == 3


def test_ids_metadata_and_texts_must_match_the_vectors_before_anything_is_written(
    tmp_path, monkeypatch
):
    # before: IndexError at the row where the short list ended, with the batches before it already written
    small_batches(monkeypatch, 3)
    with Database(tmp_path / "db") as db:
        with pytest.raises(ValueError, match="metadata and vectors"):
            import_arrays(db, "c", D[:10], metadata=[None] * 9, metric="l2", index="flat")
        with pytest.raises(ValueError, match="texts and vectors"):
            import_arrays(db, "c", D[:10], texts=["t"] * 4, metric="l2", index="flat")
        assert db.list_collections() == []


# --------------------------------------------------------------------------- .npy and .npz files
def crafted_npy(shape) -> bytes:
    header = f"{{'descr': '<f4', 'fortran_order': False, 'shape': {shape!r}, }}".encode()
    header += b" " * (64 - (10 + len(header) + 1) % 64) + b"\n"
    return b"\x93NUMPY\x01\x00" + len(header).to_bytes(2, "little") + header + b"\0" * 16


def damaged_files(tmp_path) -> dict[str, Path]:
    np.savez(tmp_path / "ok.npz", vectors=D[:3])
    zipped = (tmp_path / "ok.npz").read_bytes()
    np.save(tmp_path / "ok.npy", D[:3])
    return {
        "empty.npy": jsonl(tmp_path, b"", "empty.npy"),
        "truncated.npz": jsonl(tmp_path, zipped[:60], "truncated.npz"),
        "junk.npz": jsonl(tmp_path, b"PK\x03\x04" + bytes(range(200)), "junk.npz"),
        "huge.npy": jsonl(tmp_path, crafted_npy((10, 10**9)), "huge.npy"),
    }


@pytest.mark.parametrize("which", ["empty.npy", "truncated.npz", "junk.npz", "huge.npy"])
def test_a_damaged_numpy_file_is_a_value_error(tmp_path, which):
    # before: EOFError, BadZipFile and MemoryError, none of which the command line reports as an error
    path = damaged_files(tmp_path)[which]
    with Database(tmp_path / "db") as db, pytest.raises(ValueError, match="not a readable"):
        import_npy(db, "c", path, metric="l2", index="flat")
        pytest.fail("a damaged file was imported")


def test_the_ids_in_an_npz_are_one_per_vector_and_bytes_are_text(tmp_path):
    # before: a 0-d array was a TypeError, a 2-d one became ids like "[1 2]", bytes became "b'a'"
    with Database(tmp_path / "db") as db:
        np.savez(tmp_path / "a.npz", vectors=D[:3], ids=np.array(5))
        with pytest.raises(ValueError, match="1-D"):
            import_npy(db, "a", tmp_path / "a.npz", metric="l2", index="flat")
        np.savez(tmp_path / "b.npz", vectors=D[:3], ids=np.arange(6).reshape(3, 2))
        with pytest.raises(ValueError, match="1-D"):
            import_npy(db, "b", tmp_path / "b.npz", metric="l2", index="flat")
        np.savez(tmp_path / "c.npz", vectors=D[:3], ids=np.array([b"x", b"y", b"z"]))
        import_npy(db, "c", tmp_path / "c.npz", metric="l2", index="flat")
        assert sorted(db.open_collection("c")._current) == ["x", "y", "z"]


# --------------------------------------------------------------------------- a crash in the middle
def test_a_crash_in_the_middle_leaves_whole_batches_and_a_rerun_completes_it(tmp_path, monkeypatch):
    small_batches(monkeypatch, 10)
    p = jsonl(tmp_path, "\n".join(line(f"d{i}", vector=D[i % 40].tolist()) for i in range(50)))
    real = Collection.upsert_many
    calls = []

    def dying(self, records):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("killed")
        return real(self, records)

    monkeypatch.setattr(Collection, "upsert_many", dying)
    with Database(tmp_path / "db") as db, pytest.raises(RuntimeError, match="killed"):
        import_jsonl(db, "c", p, metric="l2", index="flat", atomic=False)
    monkeypatch.setattr(Collection, "upsert_many", real)
    with Database(tmp_path / "db") as db:
        c = db.open_collection("c")
        assert len(c) == 20 and sorted(c._current) == sorted(f"d{i}" for i in range(20))
        assert import_jsonl(db, "c", p, metric="l2", index="flat").written == 50
        assert len(c) == 50 and len(set(c._current)) == 50


def test_a_jsonl_file_is_written_as_it_is_read_not_after_all_of_it_is_in_memory(
    tmp_path, monkeypatch
):
    # before: every line was parsed and held before the first write, so a failure at line 45 wrote nothing,
    # and a 2 GB export needed many times that in memory
    small_batches(monkeypatch, 10)
    p = jsonl(tmp_path, "\n".join(line(f"d{i}") for i in range(60)))
    real = json.loads
    seen = []

    def flaky(text, *a, **k):
        if text.startswith('{"id"'):  # a line of the file, not the engine's own use of json
            seen.append(1)
            if len(seen) == 45:
                raise RuntimeError("the disk went away")
        return real(text, *a, **k)

    monkeypatch.setattr(migrate.json, "loads", flaky)
    with Database(tmp_path / "db") as db, pytest.raises(RuntimeError, match="disk"):
        import_jsonl(db, "c", p, metric="l2", index="flat", atomic=False)
    monkeypatch.undo()
    with Database(tmp_path / "db") as db:
        assert len(db.open_collection("c")) == 40


# --------------------------------------------------------------------------- concurrent writers
def slow_collection_open(monkeypatch, seconds: float = 0.15) -> None:
    real = Collection.__init__

    def slow(self, *a, **k):
        time.sleep(seconds)  # widens the window between "is there one?" and "now there is one"
        real(self, *a, **k)

    monkeypatch.setattr(Collection, "__init__", slow)


def run_threads(n, target):
    barrier = threading.Barrier(n)
    out, errors = [], []

    def go(i):
        try:
            barrier.wait()
            out.append(target(i))
        except BaseException as exc:  # noqa: BLE001 - reported by the test
            errors.append(repr(exc))

    threads = [threading.Thread(target=go, args=(i,)) for i in range(n)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    return out, errors


def test_threads_that_meet_a_new_collection_name_get_one_collection(tmp_path, monkeypatch):
    # before: each thread built its own Collection on the same directory
    slow_collection_open(monkeypatch)
    with Database(tmp_path / "db") as db:
        out, errors = run_threads(
            4, lambda i: db.create_collection("c", 8, metric="l2", index="flat")
        )
        assert not errors and len(out) == 4 and len({id(c) for c in out}) == 1


def test_threads_that_open_one_existing_collection_get_one_collection(tmp_path, monkeypatch):
    with Database(tmp_path / "db") as db:
        db.create_collection("c", 8, metric="l2", index="flat")
    slow_collection_open(monkeypatch)
    with Database(tmp_path / "db") as db:
        out, errors = run_threads(4, lambda i: db.open_collection("c"))
        assert not errors and len({id(c) for c in out}) == 1


def test_two_imports_into_one_new_collection_both_complete(tmp_path, monkeypatch):
    # before: the second Collection object broke the first one's files (CorruptionError: MANIFEST.json.tmp is missing)
    small_batches(monkeypatch, 100)
    slow_collection_open(monkeypatch, 0.05)
    big = RNG.standard_normal((1000, 8)).astype(np.float32)
    with Database(tmp_path / "db") as db:
        out, errors = run_threads(
            2,
            lambda i: import_arrays(
                db, "c", big, ids=[f"{i}-{j}" for j in range(1000)], metric="l2", index="flat"
            ),
        )
        assert not errors and [r.written for r in out] == [1000, 1000]
        assert len(db.open_collection("c")) == 2000
    with Database(tmp_path / "db") as db:
        assert len(db.open_collection("c")) == 2000


def test_an_import_runs_beside_a_search_and_a_writer(tmp_path, monkeypatch):
    small_batches(monkeypatch, 50)
    with Database(tmp_path / "db") as db:
        c = db.create_collection("c", 8, metric="cosine", index="hnsw")
        c.upsert_many({"id": f"b{i}", "vector": D[i % 40]} for i in range(40))
        stop = threading.Event()
        errors: list[str] = []

        def search():
            try:
                while not stop.is_set():
                    c.search(D[1], k=3, certify=True)
            except BaseException as exc:  # noqa: BLE001
                errors.append(repr(exc))

        def write():
            try:
                i = 0
                while not stop.is_set():
                    c.upsert(f"w{i}", D[i % 40])
                    i += 1
            except BaseException as exc:  # noqa: BLE001
                errors.append(repr(exc))

        bg = [threading.Thread(target=search), threading.Thread(target=write)]
        [t.start() for t in bg]
        big = RNG.standard_normal((600, 8)).astype(np.float32)
        rep = import_arrays(
            db, "c", big, ids=[f"x{i}" for i in range(600)], metric="cosine", index="hnsw"
        )
        stop.set()
        [t.join() for t in bg]
        assert not errors and rep.written == 600
        assert all(f"x{i}" in c for i in range(600))


# --------------------------------------------------------------------------- the command line
typer_testing = pytest.importorskip("typer.testing")
from annex.cli import app  # noqa: E402

runner = typer_testing.CliRunner()


def cli(*args):
    return runner.invoke(app, ["import", *map(str, args)])


def assert_clean_refusal(result):
    assert result.exit_code == 1, result.output
    assert "error:" in result.output and "Traceback" not in result.output
    assert result.exception is None or isinstance(result.exception, SystemExit), result.exception


@pytest.mark.parametrize("which", ["empty.npy", "truncated.npz", "junk.npz", "huge.npy"])
def test_the_command_reports_a_damaged_numpy_file_as_an_error(tmp_path, which):
    # before: "Aborted." (EOFError), a BadZipFile traceback, a MemoryError traceback
    path = damaged_files(tmp_path)[which]
    result = cli("c", path, "-d", tmp_path / "db", "--metric", "l2")
    assert_clean_refusal(result)
    assert not (tmp_path / "db").exists()  # and the failed command left no database behind


def test_the_command_skips_a_line_with_an_enormous_integer_and_imports_the_rest(tmp_path):
    p = jsonl(tmp_path, line("a", vector=[10**400, 1, 2, 3, 4, 5, 6, 7]) + "\n" + line("b") + "\n")
    result = cli("c", p, "-d", tmp_path / "db", "--metric", "l2")
    assert result.exit_code == 0, result.output
    assert "imported 1 of 2" in result.output


def test_the_report_may_quote_an_id_that_looks_like_markup(tmp_path):
    # before: rich raised MarkupError on the "duplicate id '[/x]'" line and the command ended in a traceback
    p = jsonl(tmp_path, "\n".join([line("[/x]"), line("[/x]"), line("[bold]y")]))
    result = cli("c", p, "-d", tmp_path / "db", "--metric", "l2", "--index", "flat")
    assert result.exit_code == 0, (result.output, result.exception)
    assert "[/x]" in result.output


@pytest.mark.parametrize(
    "args",
    [
        ["nope.npy"],  # no such file
        [".", "--format", "npy"],  # a directory
        ["ok.npy", "--format", "zzz"],
        ["ok.npy", "--format", "hnswlib"],  # no --dim
        ["empty.jsonl"],  # nothing in it
    ],
)
def test_a_refused_import_says_error_and_leaves_no_database_directory(tmp_path, monkeypatch, args):
    # before: the directory (and its lock file) was made first, and stayed
    monkeypatch.chdir(tmp_path)
    np.save(tmp_path / "ok.npy", D[:3])
    (tmp_path / "empty.jsonl").write_text("")
    result = cli("c", *args, "-d", tmp_path / "db", "--metric", "l2")
    assert_clean_refusal(result)
    assert not (tmp_path / "db").exists()


def test_a_bad_collection_name_leaves_no_database_directory(tmp_path):
    np.save(tmp_path / "ok.npy", D[:3])
    result = cli("bad name!", tmp_path / "ok.npy", "-d", tmp_path / "db")
    assert_clean_refusal(result)
    assert not (tmp_path / "db").exists()


def test_an_existing_database_is_kept_when_an_import_into_it_fails(tmp_path):
    with Database(tmp_path / "db") as db:
        import_arrays(db, "keep", D[:3], metric="l2", index="flat")
    result = cli("c", tmp_path / "missing.npy", "-d", tmp_path / "db")
    assert_clean_refusal(result)
    with Database(tmp_path / "db") as db:
        assert db.list_collections() == ["keep"]


def test_a_missing_faiss_package_is_an_error_not_a_traceback(tmp_path, monkeypatch):
    monkeypatch.setitem(
        sys.modules, "faiss", None
    )  # what an absent package looks like to `import faiss`
    f = tmp_path / "x.idx"
    f.write_bytes(b"junk")
    result = cli("c", f, "-d", tmp_path / "db")
    assert_clean_refusal(result)
    assert "faiss" in result.output
    assert not (tmp_path / "db").exists()


def test_an_explicit_cosine_for_a_faiss_file_is_honoured(tmp_path, monkeypatch):
    # before: the default "cosine" was indistinguishable from "not given", so a FAISS file was always l2 or dot
    class Src:
        metric_type, ntotal, d = 1, 3, 8

        def reconstruct(self, i):
            return D[i]

        def reconstruct_n(self, i0, n):
            return D[i0 : i0 + n]

    other = type("Other", (), {})  # the classes the importer looks for, none of which this index is
    fake = types.SimpleNamespace(
        METRIC_INNER_PRODUCT=0,
        METRIC_L2=1,
        read_index=lambda path: Src(),
        downcast_index=lambda index: index,
        IndexIDMap=other,
        IndexPreTransform=other,
        IndexIVF=other,
        __name__="faiss",
    )
    monkeypatch.setitem(sys.modules, "faiss", fake)
    f = tmp_path / "x.idx"
    f.write_bytes(b"x")
    for metric, want in ((None, "l2"), ("cosine", "cosine")):
        db_path = tmp_path / f"db-{want}"
        args = [
            "c",
            f,
            "-d",
            db_path,
            "--index",
            "flat",
            *([] if metric is None else ["--metric", metric]),
        ]
        result = cli(*args)
        assert result.exit_code == 0, (result.output, result.exception)
        with Database(db_path) as db:
            assert db.open_collection("c").metric.value == want


def test_ingest_reads_a_file_with_a_byte_order_mark(tmp_path):
    with Database(tmp_path / "db") as db:
        db.create_collection("c", 8, metric="l2", index="flat")
    p = jsonl(tmp_path, b"\xef\xbb\xbf" + line("a").encode() + b"\n")
    result = runner.invoke(app, ["ingest", "c", str(p), "-d", str(tmp_path / "db")])
    assert result.exit_code == 0, (result.output, result.exception)


def test_a_bad_metric_for_the_api_is_a_config_error_before_anything_is_read(tmp_path):
    with Database(tmp_path / "db") as db, pytest.raises(ConfigError):
        import_arrays(db, "c", np.full((2, 4), np.nan), metric="zzz", index="flat")


# --------------------------------------------------------------------------- the facades' own saved indexes
def saved_copy(tmp_path, source: Path, name: str, marker_file: str, marker=None, drop=None) -> str:
    target = tmp_path / name
    shutil.copytree(source, target, ignore=shutil.ignore_patterns("annex.lock"))
    if marker is not None:
        (target / marker_file).write_text(marker)
    if drop:
        shutil.rmtree(target / drop)
    return str(target)


@pytest.fixture
def saved_faiss(tmp_path):
    index = afaiss.IndexFlatL2(8)
    index.add(D[:20])
    afaiss.write_index(index, str(tmp_path / "f"))
    return tmp_path / "f"


@pytest.mark.parametrize(
    ("marker", "drop"),
    [
        ("zzz", None),  # was a ValueError from unpacking
        ("", None),
        ("IndexFoo 8 1 20", None),  # was a KeyError
        ("IndexFlatL2 4 1 20", None),  # was loaded as a 4-dimensional index of 8-dimensional data
        ("IndexFlatL2 8 1 99", None),  # was loaded as an index of 99 vectors that holds 20
        ("IndexFlatIP 8 0 20", None),  # was loaded as an inner-product index over an l2 collection
        (None, "index"),  # was a NotFoundError
    ],
)
def test_a_faiss_facade_directory_that_disagrees_with_its_marker_is_refused(
    tmp_path, saved_faiss, marker, drop
):
    path = saved_copy(tmp_path, saved_faiss, "bad", "FAISS-FACADE", marker, drop)
    with pytest.raises(RuntimeError):
        afaiss.read_index(path)
    assert afaiss.read_index(str(saved_faiss)).ntotal == 20


@pytest.mark.parametrize(
    ("marker", "drop"),
    [("zzz", None), ("", None), ("l2 4", None), ("ip 8", None), (None, "index")],
)
def test_an_hnswlib_facade_directory_that_disagrees_with_its_marker_is_refused(
    tmp_path, marker, drop
):
    index = ahnsw.Index("l2", 8)
    index.init_index(max_elements=50)
    index.add_items(D[:20])
    index.save_index(str(tmp_path / "h"))
    path = saved_copy(tmp_path, tmp_path / "h", "bad", "ANNEX-HNSWLIB-FACADE", marker, drop)
    other = ahnsw.Index("l2", 8)
    with pytest.raises(RuntimeError):
        other.load_index(path)
    other.load_index(str(tmp_path / "h"))
    assert other.get_current_count() == 20
