"""A second review of the tampered-directory work: what a prepared database could still destroy, hang or fill."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from annex import Database
from annex.activation import LOG_FILE, log_for
from annex.compat import faiss as facade_faiss
from annex.errors import AnnexError, ConfigError, CorruptionError
from annex.storage.codec import Frame, FrameType, encode_frame
from annex.storage.lsm import JOURNAL, LSMStore
from annex.storage.sealed import read_sealed, write_sealed
from annex.storage.segment import SegmentWriter
from annex.storage.shred import zero_fill

V = np.arange(1, 5, dtype=np.float32)


class Killed(BaseException):
    pass


def make(root: Path, *ids: str, flush: bool = False) -> None:
    with Database(root) as db:
        c = db.create_collection("c", 4, metric="l2", index="flat")
        for i in ids or ("d0", "d1", "d2"):
            c.upsert(i, V)
        if flush:
            c.flush()


def hard_link(source: Path, name: Path) -> None:
    name.unlink(missing_ok=True)
    try:
        os.link(source, name)
    except OSError:
        pytest.skip("this filesystem has no hard links")


def link_directory(target: Path, link: Path) -> None:
    if (
        os.name == "nt"
    ):  # a junction needs no privilege, and is not a symbolic link to Path.is_symlink
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True
        )
    else:
        os.symlink(target, link, target_is_directory=True)


@pytest.mark.parametrize("level", ["c", "c/data", "c/data/more", ".import-staging"])
def test_dropping_never_destroys_what_a_link_or_junction_points_at(
    tmp_path: Path, level: str
) -> None:
    make(tmp_path / "db")
    precious = tmp_path / "documents"
    (precious / "sub").mkdir(parents=True)
    (precious / "thesis.txt").write_bytes(b"years of work")
    (precious / "sub" / "b.txt").write_bytes(b"more")
    inside = tmp_path / "db" / level
    if inside.exists():
        inside.rename(tmp_path / "moved")
    link_directory(precious, inside)
    try:
        with Database(tmp_path / "db") as db:
            db.drop_collection("c")
    except (AnnexError, OSError):
        pass
    assert (precious / "thesis.txt").read_bytes() == b"years of work"
    assert (precious / "sub" / "b.txt").read_bytes() == b"more"
    assert sorted(p.name for p in precious.iterdir()) == ["sub", "thesis.txt"]


@pytest.mark.parametrize("name", [JOURNAL, LOG_FILE])
def test_cutting_a_torn_line_never_reaches_through_a_hard_link(tmp_path: Path, name: str) -> None:
    make(tmp_path / "db")
    victim = tmp_path / "victim.txt"
    victim.write_bytes(b"one line with no newline at its end")
    before = victim.read_bytes()
    if name == JOURNAL:
        with LSMStore(tmp_path / "s" / "data", 4) as store:
            hard_link(victim, store.dir / JOURNAL)
            store._journal_append({"ab" * 32: 1})
    else:
        hard_link(victim, tmp_path / "db" / "c" / LOG_FILE)
        with Database(tmp_path / "db") as db:
            log_for(db.open_collection("c")).mark("tester", ["d1"], "session-1")
    assert victim.read_bytes() == before


def test_a_log_that_cannot_be_copied_is_not_cut_in_place_through_a_hard_link(
    tmp_path: Path,
) -> None:
    if os.name == "nt" or os.geteuid() == 0:
        pytest.skip("needs a directory this account cannot write to")
    make(tmp_path / "db")
    victim = tmp_path / "victim.bin"
    victim.write_bytes(b"\x00not a frame\x00" * 9)
    data = tmp_path / "db" / "c" / "data"
    hard_link(victim, data / "wal.log")
    before = victim.read_bytes()
    data.chmod(0o555)
    try:
        with Database(tmp_path / "db") as db, pytest.raises((CorruptionError, OSError)):
            db.open_collection("c")
    finally:
        data.chmod(0o755)
    assert victim.read_bytes() == before


@pytest.mark.parametrize("flushed", [False, True])
def test_recovery_finishing_an_erasure_does_not_zero_files_shared_with_another_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flushed: bool
) -> None:
    make(tmp_path / "db", flush=flushed)
    db = Database(tmp_path / "db")
    c = db.open_collection("c")

    def killed(*args, **kwargs):
        raise Killed

    with monkeypatch.context() as m:
        m.setattr(LSMStore, "finish_erase", killed)
        with pytest.raises(Killed):
            c.erase("d1")
    c._store.wal._fh.close()
    db._release_lock()
    data = tmp_path / "db" / "c" / "data"
    elsewhere = (
        tmp_path / "elsewhere"
    )  # someone else's files, reached through hard links planted here
    elsewhere.mkdir()
    for p in [*data.glob("seg-*.aseg"), data / "wal.log"]:
        hard_link(p, elsewhere / p.name)
    before = {p.name: p.read_bytes() for p in elsewhere.iterdir()}
    with Database(tmp_path / "db") as db:
        assert "d1" not in db.open_collection("c")._current
    assert {p.name: p.read_bytes() for p in elsewhere.iterdir()} == before


@pytest.mark.parametrize("facade", ["faiss", "hnswlib"])
def test_a_named_pipe_as_the_marker_is_refused_instead_of_waited_on(
    tmp_path: Path, facade: str
) -> None:
    if not hasattr(os, "mkfifo"):
        pytest.skip("no named pipes here")
    saved = tmp_path / "saved"
    saved.mkdir()
    os.mkfifo(
        saved
        / (
            "FAISS-FACADE"
            if facade == "faiss"
            else __import__("annex.compat.hnswlib").compat.hnswlib.MARKER
        )
    )
    script = (
        "import sys\nfrom annex.compat import faiss, hnswlib\ntry:\n"
        "    if sys.argv[2] == 'faiss': faiss.read_index(sys.argv[1])\n"
        "    else: hnswlib.Index(space='l2', dim=4).load_index(sys.argv[1])\n"
        "except RuntimeError as exc:\n    print(exc)\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", script, str(saved), facade],
        timeout=60,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0 and "not a regular file" in done.stdout, done.stderr[-2000:]


def test_zeroing_a_sparse_file_writes_only_where_there_is_data(tmp_path: Path) -> None:
    path = tmp_path / "sparse"
    size = 64 << 20
    with open(path, "wb") as fh:
        fh.write(b"A" * 4096)
        fh.seek(size - 4096)
        fh.write(b"B" * 4096)
    if not hasattr(os, "SEEK_HOLE") or path.stat().st_blocks * 512 > size // 2:
        pytest.skip("no sparse files here")
    with open(path, "r+b") as fh:
        zero_fill(fh, size)
    assert path.stat().st_blocks * 512 < 1 << 20
    assert path.read_bytes() == bytes(size)


def test_a_log_of_damaged_frames_is_refused_without_checksumming_it_quadratically(
    tmp_path: Path,
) -> None:
    store = tmp_path / "data"
    LSMStore(store, 4).close()
    head = bytearray(encode_frame(Frame(FrameType.PUT, 1, b"x" * 8)))
    unit = head[:-8]  # a header alone
    total = 2 << 20
    n = total // len(unit)
    blob = bytearray()
    for i in range(n):
        frame = bytearray(unit)
        frame[-8:-4] = (len(unit) * (n - i) - len(unit)).to_bytes(
            4, "little"
        )  # it claims the rest of the file
        blob += frame
    (store / "wal.log").write_bytes(bytes(blob))
    start = time.perf_counter()
    with pytest.raises(CorruptionError):
        LSMStore(store, 4)
    assert time.perf_counter() - start < 20
    assert (store / "wal.log").read_bytes() == bytes(blob)


def test_a_collection_of_read_only_files_can_still_be_dropped(tmp_path: Path) -> None:
    make(tmp_path / "db", flush=True)
    for p in (tmp_path / "db" / "c").rglob("*"):
        if p.is_file():
            p.chmod(0o444)
    with Database(tmp_path / "db") as db:
        db.drop_collection("c")
        assert db.list_collections() == []


def test_compacting_the_use_log_leaves_a_hard_link_backup_as_it_was(tmp_path: Path) -> None:
    make(tmp_path / "db")
    with Database(tmp_path / "db") as db:
        log = log_for(db.open_collection("c"))
        log.mark("tester", ["d1"], "session-first")
        kept = tmp_path / "backup.log"
        hard_link(tmp_path / "db" / "c" / LOG_FILE, kept)
        shared = os.stat(kept).st_ino
        for i in range(3000):
            log.mark("tester", ["d1"], f"session-{i}")
            if os.stat(tmp_path / "db" / "c" / LOG_FILE).st_ino != shared:
                break
        assert os.stat(tmp_path / "db" / "c" / LOG_FILE).st_ino != shared, (
            "the log was never compacted"
        )
    assert kept.read_bytes().strip(b"\0")


def test_dropping_a_linked_collection_is_refused_before_anything_is_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    make(tmp_path / "db")
    (tmp_path / "db" / "c").rename(tmp_path / "moved")
    link_directory(tmp_path / "moved", tmp_path / "db" / "c")
    monkeypatch.setenv("ANNEX_ALLOW_LINKED_COLLECTIONS", "1")
    with Database(tmp_path / "db") as db:
        c = db.open_collection("c")
        with pytest.raises(ConfigError, match="link"):
            db.drop_collection("c")
        c.upsert("still-open", V)
    assert facade_faiss is not None


@pytest.mark.parametrize("seq", [2**63, 2**62, -1, 1.5, "7"])
@pytest.mark.parametrize("index", ["flat", "hnsw"])
def test_a_segment_with_an_impossible_sequence_number_is_refused(
    tmp_path: Path, index: str, seq: object
) -> None:
    with Database(tmp_path / "db") as db:
        c = db.create_collection("c", 4, metric="l2", index=index)
        c.upsert("d0", V)
        c.flush()
    (segment,) = (tmp_path / "db" / "c" / "data").glob("*.aseg")
    writer = SegmentWriter(segment, 4)
    writer.add("d0", 1, V, {}, None, False)
    writer._entries[0]["seq"] = seq
    writer.finish()
    with (
        pytest.raises(CorruptionError, match="not a sequence number"),
        Database(tmp_path / "db") as db,
    ):
        db["c"]


@pytest.mark.parametrize("seq", [2**64 - 1, 2**62])
def test_a_log_frame_with_an_impossible_sequence_number_is_refused(
    tmp_path: Path, seq: int
) -> None:
    LSMStore(tmp_path / "s", 4)  # not closed: the log is not sealed
    with open(tmp_path / "s" / "wal.log", "ab") as fh:
        fh.write(encode_frame(Frame(FrameType.CHECKPOINT, seq, b"")))
    with pytest.raises(CorruptionError, match="not a sequence number"):
        LSMStore(tmp_path / "s", 4)


def test_an_impossible_erasure_number_is_refused_before_it_is_written_down(tmp_path: Path) -> None:
    make(tmp_path / "db")
    with Database(tmp_path / "db") as db:
        with pytest.raises(CorruptionError, match="not a sequence number"):
            db.open_collection("c", erasures={"00" * 32: 2**63})
        assert len(db["c"]) == 3


def test_a_manifest_with_an_impossible_sequence_number_is_refused(tmp_path: Path) -> None:
    LSMStore(tmp_path / "s", 4).close()
    path = tmp_path / "s" / "MANIFEST.json"
    manifest, _ = read_sealed(path)
    write_sealed(path, {**manifest, "seq": 2**63})
    with pytest.raises(CorruptionError, match="not a sequence number"):
        LSMStore(tmp_path / "s", 4)
