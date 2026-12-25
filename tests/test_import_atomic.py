"""Atomic import, repeated ids, a growing source, a FAISS index's own ids, and writers beside an import (limits L11,
L23, L25 to L28).

The tests that need the real ``faiss`` or ``hnswlib`` package are skipped when it is not installed.
"""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import textwrap
import threading
import time

import numpy as np
import pytest

from annex import Database, migrate
from annex.compat import faiss as afaiss
from annex.compat import hnswlib as ahnsw
from annex.db import Collection
from annex.errors import ConfigError, DatabaseLockedError, NotFoundError
from annex.migrate import import_arrays, import_jsonl, import_npy
from annex.types import IndexKind, Metric

D = np.random.default_rng(11).standard_normal((60, 8)).astype(np.float32)
STAGING = ".import-staging"


def jsonl(path, rows) -> None:
    # newline="\n": the tests count bytes, which Windows would otherwise add to
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8", newline="\n")


def rows(n: int, prefix: str = "d") -> list[dict]:
    return [{"id": f"{prefix}{i}", "vector": D[i % len(D)].tolist()} for i in range(n)]


def ids_of(db: Database, name: str = "c") -> list[str]:
    return sorted(db.open_collection(name)._current)


def nothing_staged(path) -> bool:
    return not (path / STAGING).exists()


def after_rows(monkeypatch, at: int, action) -> None:
    """Run ``action`` once, when the importer has taken ``at`` rows of its source."""
    real = migrate._Loader.add
    count = [0]

    def add(self, *args):
        real(self, *args)
        count[0] += 1
        if count[0] == at:
            action()

    monkeypatch.setattr(migrate._Loader, "add", add)


def boom() -> None:
    raise RuntimeError("the source went away")


# --------------------------------------------------------------------------- all or nothing
def test_an_import_that_fails_into_a_new_collection_leaves_nothing(tmp_path, monkeypatch):
    # before: the batches written so far stayed, under the collection's name
    monkeypatch.setattr(migrate, "BATCH", 10)
    jsonl(tmp_path / "in.jsonl", rows(50))
    after_rows(monkeypatch, 35, boom)
    with Database(tmp_path / "db") as db:
        with pytest.raises(RuntimeError, match="went away"):
            import_jsonl(db, "c", tmp_path / "in.jsonl", metric="l2")
        assert db.list_collections() == [] and nothing_staged(tmp_path / "db")
        assert not (tmp_path / "db" / "c").exists()
    with Database(tmp_path / "db") as db:
        assert db.list_collections() == []


def test_a_collection_being_imported_is_not_there_until_it_is_complete(tmp_path, monkeypatch):
    monkeypatch.setattr(migrate, "BATCH", 10)
    seen = []

    with Database(tmp_path / "db") as db:

        def look():
            seen.append(db.list_collections())
            with pytest.raises(NotFoundError):
                db.open_collection("c")

        after_rows(monkeypatch, 35, look)
        rep = import_arrays(db, "c", D[:50], metric="l2", index="hnsw")
        assert seen == [[]] and rep.written == 50
        assert db.list_collections() == ["c"] and nothing_staged(tmp_path / "db")


def test_an_imported_collection_is_an_ordinary_one_in_its_own_directory(tmp_path, monkeypatch):
    # the collection is built in another directory and renamed: everything that writes must follow it
    monkeypatch.setattr(migrate, "BATCH", 10)
    with Database(tmp_path / "db") as db:
        import_arrays(db, "c", D[:50], metric="cosine", index="hnsw")
        c = db.open_collection("c")
        assert c.dir == tmp_path / "db" / "c"
        c.upsert("extra", D[55], {"k": 1})
        c.flush()
        assert c.erase("7").verified
        c.upsert_many([{"id": "more", "vector": D[56]}])
        before = c.search(D[3], k=5)
    with Database(tmp_path / "db") as db:
        c = db.open_collection("c")
        assert len(c) == 51 and "7" not in c and c.get("extra").metadata == {"k": 1}
        assert [(h.id, h.score) for h in c.search(D[3], k=5)] == [(h.id, h.score) for h in before]
    assert sorted(p.name for p in (tmp_path / "db").iterdir()) == ["annex.lock", "c"]


def test_an_atomic_import_into_an_existing_collection_changes_all_of_it_or_nothing(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(migrate, "BATCH", 10)
    jsonl(tmp_path / "in.jsonl", rows(50))
    with Database(tmp_path / "db") as db:
        db.create_collection("c", 8, metric="l2", index="flat").upsert("d3", D[59], {"old": True})
        with monkeypatch.context() as m:
            after_rows(m, 35, boom)
            with pytest.raises(RuntimeError):
                import_jsonl(db, "c", tmp_path / "in.jsonl", metric="l2", atomic=True)
        assert ids_of(db) == ["d3"] and db.open_collection("c").get("d3").metadata == {"old": True}
        rep = import_jsonl(db, "c", tmp_path / "in.jsonl", metric="l2", atomic=True)
        assert rep.written == 50 and len(ids_of(db)) == 50


def test_without_atomic_a_new_collection_keeps_the_whole_batches_written(tmp_path, monkeypatch):
    monkeypatch.setattr(migrate, "BATCH", 10)
    after_rows(monkeypatch, 35, boom)
    with Database(tmp_path / "db") as db:
        with pytest.raises(RuntimeError):
            import_arrays(db, "c", D[:50], metric="l2", index="flat", atomic=False)
        assert len(db.open_collection("c")) == 30


def test_a_collection_made_during_the_import_gets_the_rows_in_one_write(tmp_path, monkeypatch):
    monkeypatch.setattr(migrate, "BATCH", 10)
    with Database(tmp_path / "db") as db:
        after_rows(
            monkeypatch,
            35,
            lambda: db.create_collection("c", 8, metric="l2", index="flat").upsert("w", D[59]),
        )
        rep = import_arrays(db, "c", D[:50], metric="l2", index="flat")
        assert rep.written == 50 and len(db.open_collection("c")) == 51
        assert any("created by someone else" in n for n in rep.notes)
        assert nothing_staged(tmp_path / "db")
    with Database(tmp_path / "db") as db:
        assert len(db.open_collection("c")) == 51


@pytest.mark.parametrize(("dim", "metric"), [(4, "l2"), (8, "dot")])
def test_an_incompatible_collection_made_during_the_import_is_left_as_it_is(
    tmp_path, monkeypatch, dim, metric
):
    with Database(tmp_path / "db") as db:
        monkeypatch.setattr(migrate, "BATCH", 10)
        after_rows(
            monkeypatch, 35, lambda: db.create_collection("c", dim, metric=metric, index="flat")
        )
        with pytest.raises(ValueError, match="dimension|metric"):
            import_arrays(db, "c", D[:50], metric="l2", index="flat")
        assert len(db.open_collection("c")) == 0 and nothing_staged(tmp_path / "db")


def test_closing_the_database_during_an_import_publishes_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(migrate, "BATCH", 10)
    db = Database(tmp_path / "db")
    after_rows(monkeypatch, 35, db.close)
    with pytest.raises(DatabaseLockedError):
        import_arrays(db, "c", D[:50], metric="l2", index="flat")
    with Database(tmp_path / "db") as other:
        assert other.list_collections() == [] and nothing_staged(tmp_path / "db")


def test_what_a_dead_process_left_is_removed_at_open_without_following_links(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep").write_bytes(b"precious")
    left = tmp_path / "db" / STAGING / "abc" / "data"
    left.mkdir(parents=True)
    (left / "wal.log").write_bytes(b"rows of an import that died")
    with contextlib.suppress(OSError):  # Windows lets only some accounts make links
        os.symlink(outside, left / "link")
    with Database(tmp_path / "db"):
        assert nothing_staged(tmp_path / "db")
    assert (outside / "keep").read_bytes() == b"precious"


def test_a_directory_left_without_a_config_is_replaced_only_if_it_holds_nothing(tmp_path):
    (tmp_path / "db" / "c" / "data").mkdir(parents=True)
    (tmp_path / "db" / "c" / "data" / "wal.log").write_bytes(b"")
    (tmp_path / "db" / "e").mkdir()
    (tmp_path / "db" / "e" / "notes.txt").write_text("mine")
    with Database(tmp_path / "db") as db:
        assert import_arrays(db, "c", D[:5], metric="l2", index="flat").written == 5
        with pytest.raises(ConfigError, match="refusing to replace"):
            import_arrays(db, "e", D[:5], metric="l2", index="flat")
        assert (tmp_path / "db" / "e" / "notes.txt").read_text() == "mine"
        assert nothing_staged(tmp_path / "db")


def test_a_name_that_differs_only_in_case_is_refused(tmp_path):
    with Database(tmp_path / "db") as db:
        db.create_collection("m", 8, metric="l2", index="flat")
        with pytest.raises(ConfigError, match="only in case"):
            import_arrays(db, "M", D[:5], metric="l2", index="flat")
        assert db.list_collections() == ["m"] and nothing_staged(tmp_path / "db")


# --------------------------------------------------------------------------- a killed process
CHILD = textwrap.dedent(
    """
    import os, sys
    import numpy as np
    from annex import Database, migrate
    from annex.storage import wal
    from annex.storage.codec import encode_frame

    path, source, kind, die_at, atomic = sys.argv[1:6]
    migrate.BATCH = 10
    calls = [0]

    def counted(real):
        def run(*args, **kwargs):
            calls[0] += 1
            if str(calls[0]) == die_at:
                os._exit(9)  # as a kill: no handler, no finally block, no close
            return real(*args, **kwargs)
        return run

    batches = [0]

    def torn(self, frames, *, fsync=False):
        calls[0] += 1
        batches[0] += len(frames) > 1
        # die with all of an append written but its last frame, the commit marker
        if str(calls[0]) == die_at or (die_at == "second-batch" and batches[0] == 2):
            self._fh.write(b"".join(encode_frame(f) for f in frames[:-1]))
            os._exit(9)
        return append(self, frames, fsync=fsync)

    db = Database(path)
    append, wal.WriteAheadLog.append_many = wal.WriteAheadLog.append_many, torn
    for name in ("fsync", "replace", "rename"):
        setattr(os, name, counted(getattr(os, name)))
    chosen = {} if atomic == "default" else {"atomic": atomic == "yes"}
    how = dict(metric="l2", **chosen)
    if kind == "jsonl":
        migrate.import_jsonl(db, "c", source, **how)
    elif kind == "npy":
        migrate.import_npy(db, "c", source, **how)
    elif kind == "arrays":
        migrate.import_arrays(db, "c", np.load(source), **how)
    elif kind == "faiss":
        migrate.import_faiss(db, "c", source, **how)
    else:
        migrate.import_hnswlib(db, "c", source, dim=8, space="l2", **chosen)
    db.close()
    """
)


def run_child(*args) -> int:
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    done = subprocess.run(
        [sys.executable, "-c", CHILD, *map(str, args)],
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
    )
    assert done.returncode in (0, 9), done.stderr[-2000:]
    return done.returncode


def source_of(tmp_path, kind: str, n: int = 25):
    """A file of ``n`` rows for one importer, and the ids it gives them."""
    if kind == "jsonl":
        jsonl(tmp_path / "s.jsonl", rows(n))
        return tmp_path / "s.jsonl", [f"d{i}" for i in range(n)]
    if kind in ("npy", "arrays"):
        np.save(tmp_path / "s.npy", D[:n])
        return tmp_path / "s.npy", [str(i) for i in range(n)]
    if kind == "faiss":
        faiss = pytest.importorskip("faiss")
        index = faiss.IndexIDMap(faiss.IndexFlatL2(8))
        index.add_with_ids(D[:n], np.arange(500, 500 + n))
        faiss.write_index(index, str(tmp_path / "s.idx"))
        return tmp_path / "s.idx", [str(i) for i in range(500, 500 + n)]
    hnswlib = pytest.importorskip("hnswlib")
    index = hnswlib.Index(space="l2", dim=8)
    index.init_index(max_elements=n)
    index.add_items(D[:n], np.arange(500, 500 + n))
    index.save_index(str(tmp_path / "s.bin"))
    return tmp_path / "s.bin", [str(i) for i in range(500, 500 + n)]


KINDS = ["jsonl", "npy", "arrays", "faiss", "hnswlib"]


def test_killed_at_any_step_an_import_into_a_new_collection_is_absent_or_complete(tmp_path):
    source, want = source_of(tmp_path, "jsonl")
    seen = set()
    for die_at in range(1, 200):
        path = tmp_path / f"db{die_at}"
        code = run_child(path, source, "jsonl", die_at, "default")
        with Database(path) as db:
            assert nothing_staged(path)
            if db.list_collections() == []:
                seen.add("absent")
                # and the same import then goes through
                assert import_jsonl(db, "c", source, metric="l2").written == len(want)
            else:
                seen.add("complete")
            assert ids_of(db) == sorted(want)
            hit = db.open_collection("c").get("d7", include_vector=True)
            assert np.array_equal(hit.vector, D[7])
        if code == 0:
            break
    assert code == 0 and die_at > 5 and seen == {"absent", "complete"}


def test_killed_at_any_step_an_atomic_import_into_a_collection_is_all_or_nothing(tmp_path):
    source, want = source_of(tmp_path, "jsonl")
    seen = set()
    for die_at in range(1, 200):
        path = tmp_path / f"db{die_at}"
        with Database(path) as db:
            db.create_collection("c", 8, metric="l2").upsert("base", D[59])
        code = run_child(path, source, "jsonl", die_at, "yes")
        with Database(path) as db:
            got = ids_of(db)
            assert got in (["base"], sorted([*want, "base"])), got
            seen.add(len(got))
            # nothing of an unfinished write may come back with the next one
            db.open_collection("c").upsert_many([{"id": "next", "vector": D[58]}])
        with Database(path) as db:
            assert ids_of(db) == sorted([*got, "next"])
        if code == 0:
            break
    assert code == 0 and seen == {1, len(want) + 1}


@pytest.mark.parametrize("kind", KINDS)
def test_every_importer_killed_in_the_middle(tmp_path, kind):
    # killed with the second batch of ten half written
    source, want = source_of(tmp_path, kind)

    assert run_child(tmp_path / "new", source, kind, "second-batch", "default") == 9
    with Database(tmp_path / "new") as db:
        assert db.list_collections() == [] and nothing_staged(tmp_path / "new")

    assert run_child(tmp_path / "batched", source, kind, "second-batch", "no") == 9
    with Database(tmp_path / "batched") as db:
        first = ids_of(db)
        assert len(first) == 10 and set(first) <= set(want)

    # and running the same import again completes it, for good
    assert run_child(tmp_path / "batched", source, kind, "never", "no") == 0
    with Database(tmp_path / "batched") as db:
        assert ids_of(db) == sorted(want)


# --------------------------------------------------------------------------- an id the source gives twice
def twice() -> list[dict]:
    """``a`` in row 1 and row 3, ``b`` three times, across batches of two."""
    out = []
    for n, key in enumerate(["a", "b", "a", "c", "b", "b"]):
        out.append({"id": key, "vector": D[n].tolist(), "metadata": {"row": n + 1}})
    return out


def stored(db: Database) -> dict[str, int]:
    c = db.open_collection("c")
    return {i: c.get(i).metadata["row"] for i in c._current}


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize(
    ("policy", "want"), [("last", {"a": 3, "b": 6, "c": 4}), ("first", {"a": 1, "b": 2, "c": 4})]
)
def test_a_repeated_id_follows_the_policy(tmp_path, monkeypatch, existing, policy, want):
    monkeypatch.setattr(migrate, "BATCH", 2)
    jsonl(tmp_path / "in.jsonl", twice())
    with Database(tmp_path / "db") as db:
        if existing:
            db.create_collection("c", 8, metric="l2", index="flat")
        rep = import_jsonl(db, "c", tmp_path / "in.jsonl", metric="l2", on_duplicate=policy)
        assert stored(db) == want
        assert (rep.read, rep.written, len(rep.skipped)) == (6, 3, 3)
        assert all("duplicate id" in s for s in rep.skipped)
        assert np.array_equal(
            db.open_collection("c").get("b", include_vector=True).vector, D[want["b"] - 1]
        )


def test_the_default_for_a_repeated_id_is_the_last_row_as_with_upsert(tmp_path):
    # before: the first row was kept, where two upserts of the same rows keep the last
    with Database(tmp_path / "db") as db:
        import_arrays(db, "c", D[:3], ids=["x", "y", "x"], metric="l2", index="flat")
        assert np.array_equal(db.open_collection("c").get("x", include_vector=True).vector, D[2])


def test_a_later_row_that_cannot_be_stored_does_not_remove_the_earlier_one(tmp_path):
    bad = D[:2].copy()
    bad[1] = np.nan
    with Database(tmp_path / "db") as db:
        rep = import_arrays(db, "c", bad, ids=["x", "x"], metric="l2", index="flat")
        assert rep.written == 1 and "NaN" in rep.skipped[0]


@pytest.mark.parametrize("existing", [False, True])
def test_a_repeated_id_can_refuse_the_whole_source(tmp_path, monkeypatch, existing):
    monkeypatch.setattr(migrate, "BATCH", 2)
    jsonl(tmp_path / "in.jsonl", [*rows(10), {"id": "d1", "vector": D[0].tolist()}])
    with Database(tmp_path / "db") as db:
        if existing:
            db.create_collection("c", 8, metric="l2", index="flat").upsert("base", D[59])
        with pytest.raises(ValueError, match="line 11: duplicate id 'd1', already given by line 2"):
            import_jsonl(db, "c", tmp_path / "in.jsonl", metric="l2", on_duplicate="error")
        assert (ids_of(db) == ["base"]) if existing else (db.list_collections() == [])
        with pytest.raises(ConfigError, match="on_duplicate"):
            import_jsonl(db, "c", tmp_path / "in.jsonl", metric="l2", on_duplicate="newest")


# --------------------------------------------------------------------------- a source that changes while it is read
def append(path, text: str) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def test_a_file_that_grows_is_read_to_the_size_it_had_at_the_start(tmp_path, monkeypatch):
    # before: the reader followed the file for as long as the writer kept ahead of it
    path = tmp_path / "in.jsonl"
    jsonl(path, rows(20))
    late = "".join(json.dumps(r) + "\n" for r in rows(5, "late"))
    after_rows(monkeypatch, 3, lambda: append(path, late))
    with Database(tmp_path / "db") as db:
        rep = import_jsonl(db, "c", path, metric="l2", index="flat")
        assert (rep.read, rep.written) == (20, 20) and not rep.skipped
        assert rep.notes[0].startswith("the file grew") and str(len(late)) in rep.notes[0]


def test_a_line_still_being_written_at_the_start_is_left_and_said_so(tmp_path, monkeypatch):
    path = tmp_path / "in.jsonl"
    jsonl(path, rows(3))
    last = json.dumps({"id": "late", "vector": D[9].tolist()})
    append(path, last[:30])
    after_rows(monkeypatch, 2, lambda: append(path, last[30:] + "\n"))
    with Database(tmp_path / "db") as db:
        rep = import_jsonl(db, "c", path, metric="l2", index="flat")
        assert rep.written == 3 and "still being written" in rep.skipped[0]


def test_a_complete_last_line_without_a_newline_is_imported(tmp_path):
    path = tmp_path / "in.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows(3)), encoding="utf-8")
    with Database(tmp_path / "db") as db:
        assert import_jsonl(db, "c", path, metric="l2", index="flat").written == 3


def test_a_line_too_long_is_skipped_whole(tmp_path, monkeypatch):
    monkeypatch.setattr(migrate, "MAX_LINE", 400)
    good = rows(2)
    big = {"id": "big", "vector": D[0].tolist(), "text": "x" * 2000}
    jsonl(tmp_path / "in.jsonl", [good[0], big, good[1]])
    with Database(tmp_path / "db") as db:
        rep = import_jsonl(db, "c", tmp_path / "in.jsonl", metric="l2", index="flat")
        assert (rep.read, rep.written) == (3, 2) and "line 2: too long" in rep.skipped[0]


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no named pipes")
def test_a_pipe_has_no_size_and_is_read_to_its_end(tmp_path):
    pipe = tmp_path / "pipe"
    os.mkfifo(pipe)
    writer = threading.Thread(target=jsonl, args=(pipe, rows(30)))
    writer.start()
    with Database(tmp_path / "db") as db:
        rep = import_jsonl(db, "c", pipe, metric="l2", index="flat")
    writer.join()
    assert rep.written == 30 and not rep.notes


# --------------------------------------------------------------------------- writers beside every importer
@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("kind", KINDS)
def test_every_importer_beside_a_writer_and_a_reader(tmp_path, monkeypatch, kind, atomic):
    monkeypatch.setattr(migrate, "BATCH", 10)
    source, want = source_of(tmp_path, kind, 60)
    how = {"metric": "l2", "atomic": atomic}
    with Database(tmp_path / "db") as db:
        c = db.create_collection("c", 8, metric="l2", index="hnsw")
        c.upsert("base", D[59])
        stop, started = threading.Event(), threading.Event()
        errors: list[str] = []
        written: list[str] = []
        sizes: set[int] = set()

        def work():
            try:
                while not stop.is_set() and len(written) < 2000:
                    c.upsert(f"w{len(written)}", D[len(written) % 60])
                    written.append(f"w{len(written)}")
                    ids = [h.id for h in c.search(D[1], k=3000, ef=3000)]
                    sizes.add(sum(1 for i in ids if not i.startswith(("w", "base"))))
                    started.set()
            except BaseException as exc:  # noqa: BLE001 - reported by the test
                errors.append(repr(exc))
                started.set()

        thread = threading.Thread(target=work)
        thread.start()
        started.wait()
        after_rows(monkeypatch, 25, lambda: time.sleep(0.05))  # let the writer in, mid-import
        try:
            if kind == "arrays":
                rep = import_arrays(db, "c", np.load(source), **how)
            elif kind == "jsonl":
                rep = import_jsonl(db, "c", source, **how)
            elif kind == "npy":
                rep = import_npy(db, "c", source, **how)
            elif kind == "faiss":
                rep = migrate.import_faiss(db, "c", source, **how)
            else:
                rep = migrate.import_hnswlib(db, "c", source, dim=8, space="l2", atomic=atomic)
        finally:
            stop.set()
            thread.join()
        assert not errors and rep.written == 60
        assert ids_of(db) == sorted([*want, *written, "base"])
        if atomic:  # a reader never saw part of it
            assert sizes <= {0, 60}, sizes


# --------------------------------------------------------------------------- the command line
def test_the_command_takes_the_import_policies(tmp_path):
    pytest.importorskip("typer.testing")
    from typer.testing import CliRunner

    from annex.cli import app

    def cli(*args):
        return CliRunner().invoke(app, ["import", *map(str, args)])

    jsonl(tmp_path / "in.jsonl", [*rows(3), {"id": "d0", "vector": D[5].tolist()}])
    base = ("c", tmp_path / "in.jsonl", "--metric", "l2", "--index", "flat")
    refused = cli(*base, "-d", tmp_path / "db1", "--on-duplicate", "error")
    assert refused.exit_code == 1 and "duplicate id 'd0'" in refused.output
    assert not (tmp_path / "db1").exists()
    wrong = cli(*base, "-d", tmp_path / "db2", "--on-duplicate", "newest")
    assert wrong.exit_code == 1 and "--on-duplicate must be one of" in wrong.output
    for flag in ("--atomic", "--no-atomic"):
        ok = cli(*base, "-d", tmp_path / f"ok{flag}", flag, "--on-duplicate", "first")
        assert ok.exit_code == 0, (ok.output, ok.exception)
        with Database(tmp_path / f"ok{flag}") as db:
            hit = db.open_collection("c").get("d0", include_vector=True)
            assert np.array_equal(hit.vector, D[0])


# --------------------------------------------------------------------------- a FAISS index's own ids
def faiss_import(tmp_path, index, **how):
    faiss = pytest.importorskip("faiss")
    faiss.write_index(index, str(tmp_path / "f.idx"))
    db = Database(tmp_path / "db")
    rep = migrate.import_faiss(db, "c", tmp_path / "f.idx", index="flat", **how)
    return db, rep


def vector(db: Database, doc_id) -> np.ndarray:
    return db.open_collection("c").get(str(doc_id), include_vector=True).vector


LABELS = np.array([907, 11, 500000000000, -4, 12, 3, 77, 1000, 901, 2] + list(range(2000, 2040)))


@pytest.mark.parametrize(
    "spec",
    [
        "IDMap,Flat",
        "IDMap2,Flat",
        "IDMap,HNSW8",
        "IDMap,IVF4,Flat",
        "IVF4,Flat",
        "IVF4_HNSW8,Flat",
    ],
)
def test_a_faiss_index_with_its_own_ids_keeps_them(tmp_path, spec):
    # before: an IDMap was refused, and so was every IVF index
    faiss = pytest.importorskip("faiss")
    index = faiss.index_factory(8, spec)
    index.train(D)
    index.add_with_ids(D[:50], LABELS)
    db, rep = faiss_import(tmp_path, index)
    with db:
        assert rep.written == 50 and ids_of(db) == sorted(map(str, LABELS))
        for n, label in enumerate(LABELS):
            assert np.array_equal(vector(db, label), D[n]), label
        assert any("own ids" in n for n in rep.notes)
        assert not any("compressed" in n for n in rep.notes)


def test_a_plain_ivf_index_numbers_its_rows_by_position(tmp_path):
    faiss = pytest.importorskip("faiss")
    index = faiss.index_factory(8, "IVF4,Flat")
    index.train(D)
    index.add(D[:50])
    db, rep = faiss_import(tmp_path, index)
    with db:
        assert all(np.array_equal(vector(db, n), D[n]) for n in range(50))
        assert any("positions" in n for n in rep.notes)


def test_an_ivf_index_after_removals_keeps_the_ids_that_are_left(tmp_path):
    faiss = pytest.importorskip("faiss")
    index = faiss.index_factory(8, "IVF4,Flat")
    index.train(D)
    index.add(D[:20])
    index.remove_ids(np.array([0, 7], dtype=np.int64))
    db, rep = faiss_import(tmp_path, index)
    with db:
        assert rep.written == 18 and "7" not in db.open_collection("c")
        assert np.array_equal(vector(db, 19), D[19])


@pytest.mark.parametrize(
    "spec", ["IVF4,SQ8", "IVF4,PQ2x4", "IVF4,RQ2x4", "IDMap,PQ2x4", "IDMap,PCA4,Flat"]
)
def test_a_compressed_or_transformed_faiss_index_keeps_ids_and_says_what_it_lost(tmp_path, spec):
    faiss = pytest.importorskip("faiss")
    x = np.random.default_rng(0).standard_normal((700, 8)).astype(np.float32)
    index = faiss.index_factory(8, spec)
    index.train(x)
    labels = np.arange(700) * 3 + 1
    index.add_with_ids(x, labels)
    db, rep = faiss_import(tmp_path, index)
    with db:
        assert ids_of(db) == sorted(map(str, labels))
        assert any("not the original vectors" in n for n in rep.notes)
        # each id got the decoding of its own vector, not of another one
        got = np.stack([vector(db, label) for label in labels])
        assert (
            np.mean(np.sum((got - x) ** 2, axis=1))
            < np.mean(np.sum((got[::-1] - x) ** 2, axis=1)) / 2
        )


def test_an_id_a_faiss_index_holds_twice_follows_the_policy(tmp_path):
    faiss = pytest.importorskip("faiss")
    index = faiss.IndexIDMap(faiss.IndexFlatL2(8))
    index.add_with_ids(D[:3], np.array([5, 6, 5]))
    db, rep = faiss_import(tmp_path, index)
    with db:
        assert rep.written == 2 and np.array_equal(vector(db, 5), D[2]) and len(rep.skipped) == 1
    faiss.write_index(index, str(tmp_path / "g.idx"))
    with Database(tmp_path / "db2") as db:
        migrate.import_faiss(db, "c", tmp_path / "g.idx", on_duplicate="first", index="flat")
        assert np.array_equal(vector(db, 5), D[0])


def test_a_faiss_metric_annex_does_not_have_is_not_read_as_another(tmp_path):
    # before: anything that was not the inner product was imported as l2
    faiss = pytest.importorskip("faiss")
    index = faiss.IndexFlat(8, faiss.METRIC_L1)
    index.add(D[:5])
    with pytest.raises(ValueError, match="metric type"):
        faiss_import(tmp_path, index)
    with Database(tmp_path / "db2") as db:
        rep = migrate.import_faiss(db, "c", tmp_path / "f.idx", metric="l2", index="flat")
        assert rep.written == 5


# --------------------------------------------------------------------------- the facades beside writers
def facade(n: int = 10) -> ahnsw.Index:
    index = ahnsw.Index("l2", 8)
    index.init_index(max_elements=1000)
    index.add_items(D[:n])
    return index


@pytest.mark.parametrize(
    "call",
    [
        lambda i: i.get_ids_list(),
        lambda i: i.get_items(),
        lambda i: i.get_current_count(),
        lambda i: i.knn_query(D[0], k=1, filter=lambda label: True),
    ],
    ids=["get_ids_list", "get_items", "get_current_count", "filtered knn_query"],
)
def test_the_hnswlib_facade_lists_its_labels_under_the_collection_lock(call):
    # before: the table of live ids was walked while a writer could be resizing it
    index = facade()
    done = threading.Event()
    thread = threading.Thread(target=lambda: (call(index), done.set()))
    with index.collection.write_lock:  # a writer in the middle of its write
        thread.start()
        assert not done.wait(0.3), "it did not wait for the writer"
    thread.join(10)
    assert done.is_set()


def test_the_filter_of_a_facade_query_runs_without_the_lock():
    index = facade()
    free = []

    def allow(label: int) -> bool:
        def probe():
            got = index.collection.write_lock.acquire(timeout=1)
            free.append(got)
            if got:
                index.collection.write_lock.release()

        if not free:
            thread = threading.Thread(target=probe)
            thread.start()
            thread.join()
        return True

    index.knn_query(D[0], k=1, filter=allow)
    assert free == [True]


def slow_writes(monkeypatch) -> None:
    real = Collection.upsert_many

    def slow(self, records):
        time.sleep(0.05)  # widens the window between choosing the numbers and writing under them
        return real(self, records)

    monkeypatch.setattr(Collection, "upsert_many", slow)


def together(n: int, target) -> None:
    barrier = threading.Barrier(n)

    def go(i):
        barrier.wait()
        target(i)

    threads = [threading.Thread(target=go, args=(i,)) for i in range(n)]
    [t.start() for t in threads]
    [t.join() for t in threads]


def test_hnswlib_adds_without_ids_from_several_threads_lose_nothing(monkeypatch):
    # before: each thread numbered its rows from the same count and wrote over the others
    index = facade()
    slow_writes(monkeypatch)
    together(4, lambda i: index.add_items(D[10 + 5 * i : 15 + 5 * i]))
    assert index.get_ids_list() == list(range(30))
    assert sorted(map(tuple, index.get_items().tolist())) == sorted(map(tuple, D[:30].tolist()))


def test_faiss_adds_from_several_threads_lose_nothing(monkeypatch):
    index = afaiss.IndexFlatL2(8)
    slow_writes(monkeypatch)
    together(4, lambda i: index.add(D[5 * i : 5 * i + 5]))
    assert index.ntotal == 20 and len(index.collection) == 20
    got = index.reconstruct_n(0, 20)
    assert sorted(map(tuple, got.tolist())) == sorted(map(tuple, D[:20].tolist()))


def test_a_name_taken_by_someone_s_files_is_refused_before_the_source_is_read(
    tmp_path, monkeypatch
):
    db = Database(tmp_path / "db")
    (tmp_path / "db" / "c").mkdir()
    (tmp_path / "db" / "c" / "notes.txt").write_text("mine")
    with pytest.raises(ConfigError, match="notes.txt"):
        db._stage_collection("c", 4, metric=Metric.L2, index=IndexKind.FLAT)
    assert (tmp_path / "db" / "c" / "notes.txt").read_text() == "mine"
    assert not (tmp_path / "db" / ".import-staging").exists()
    db.close()
