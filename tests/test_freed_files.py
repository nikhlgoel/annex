"""What happens to the bytes of files the engine gives up.

Compaction, flush and dropping a collection zero-fill what they free, so the blocks the filesystem gets back hold no
records. A file that still has another name (a ``cp -al`` backup, a hard-linked snapshot) is not being freed: zeroing
it destroyed the backup. Erasure is the exception, on purpose: it destroys the erased bytes under every name."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from annex import Database
from annex.config import StorageConfig
from annex.storage.codec import Frame, FrameType
from annex.storage.wal import WriteAheadLog

SECRET = "the-quick-brown-fox-jumps-over-the-lazy-dog-0123456789"


def _vector(i: int) -> np.ndarray:
    return np.array([1.0, i, i * i, 1.0], dtype=np.float32)


def _hard_link_copy(source: Path, target: Path) -> None:
    try:
        shutil.copytree(source, target, copy_function=os.link)
    except OSError:
        pytest.skip("this filesystem has no hard links")


def _filled(root: Path) -> None:
    db = Database(root)
    col = db.create_collection("c", dim=4)
    for i in range(3):
        col.upsert(f"d{i}", _vector(i), text=SECRET)
    col._store.flush()
    col.upsert("d3", _vector(3), text=SECRET)
    db.close()


def _contents(directory: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(directory)): p.read_bytes()
        for p in directory.rglob("*")
        if p.is_file() and p.name != "annex.lock"  # Windows refuses to read a locked file
    }


def test_flush_and_compaction_leave_a_hard_link_backup_whole(tmp_path: Path) -> None:
    _filled(tmp_path / "live")
    _hard_link_copy(tmp_path / "live", tmp_path / "backup")
    db = Database(tmp_path / "live")
    col = db.open_collection("c")
    # what the backup holds now, apart from the files the live store rewrites in place or appends to
    before = {n: b for n, b in _contents(tmp_path / "backup").items() if n.endswith(".aseg")}
    col.upsert("d4", _vector(4))
    col._store.flush()
    col._store.compact()
    db.close()
    after = _contents(tmp_path / "backup")
    assert before and all(after[n] == b for n, b in before.items())
    restored = Database(tmp_path / "backup")
    assert len(restored.open_collection("c")) >= 3
    restored.close()


def test_erasure_still_destroys_the_bytes_under_every_name(tmp_path: Path) -> None:
    _filled(tmp_path / "live")
    _hard_link_copy(tmp_path / "live", tmp_path / "backup")
    db = Database(tmp_path / "live")
    col = db.open_collection("c")
    col.erase_many(["d0", "d1", "d2", "d3"])
    db.close()
    assert not any(SECRET.encode() in b for b in _contents(tmp_path / "backup").values())


@pytest.mark.parametrize("shred_freed", [True, False])
def test_dropping_a_collection_zeroes_its_files(tmp_path: Path, shred_freed: bool) -> None:
    if os.name == "nt":
        pytest.skip("reads the freed files through handles Windows would not let be replaced")
    db = Database(tmp_path)
    col = db.create_collection("c", dim=4, storage=StorageConfig(shred_freed=shred_freed))
    col.upsert("d0", _vector(0), text=SECRET)
    col._store.flush()
    col.upsert("d1", _vector(1), text=SECRET)
    held = [open(p, "rb") for p in (tmp_path / "c" / "data").iterdir()]  # noqa: SIM115 - read after the drop
    try:
        db.drop_collection("c")
        left = b"".join(fh.read() for fh in held)
    finally:
        for fh in held:
            fh.close()
        db.close()
    assert not (tmp_path / "c").exists()
    assert (SECRET.encode() in left) is (not shred_freed)


def test_dropping_a_collection_leaves_a_hard_link_backup_whole(tmp_path: Path) -> None:
    _filled(tmp_path / "live")
    _hard_link_copy(tmp_path / "live", tmp_path / "backup")
    before = {n: b for n, b in _contents(tmp_path / "backup").items() if n.startswith("c")}
    db = Database(tmp_path / "live")
    db.drop_collection("c")
    db.close()
    after = _contents(tmp_path / "backup")
    assert all(after[n] == b for n, b in before.items())


def _frame(seq: int, text: str) -> Frame:
    return Frame(FrameType.PUT, seq, text.encode(), 0)


@pytest.mark.parametrize("how", ["withdrawn", "torn"])
def test_a_cut_log_tail_is_zeroed(tmp_path: Path, how: str) -> None:
    path = tmp_path / "wal.log"
    log = WriteAheadLog(path)
    log.append_many([_frame(1, "kept")])
    keep = log.size_bytes
    if how == "withdrawn":
        log.append_many([_frame(2, SECRET)])
    else:
        with open(path, "ab") as fh:
            fh.write(b"\x99" * 7 + SECRET.encode())  # a write that a crash cut short
    held = open(path, "rb")  # noqa: SIM115 - the old file, read after the cut
    try:
        if how == "withdrawn":
            log.withdraw(keep)
        else:
            list(log.replay())
        assert path.stat().st_size == keep
        assert SECRET.encode() not in held.read()
    finally:
        held.close()
    assert [f.seq for f in log.replay()] == [1]
    log.append_many([_frame(3, "after")])
    assert [f.seq for f in log.replay()] == [1, 3]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["wal.log"]
    log.close()


def test_a_crash_while_cutting_the_log_loses_nothing(tmp_path: Path) -> None:
    """The old log is given a second name before the cut copy takes its place: cleanup on the next open must drop
    that name without zeroing the log it still names."""
    _filled(tmp_path)
    data = tmp_path / "c" / "data"
    try:
        os.link(data / "wal.log", data / "wal.log.shred.tmp")
    except OSError:
        pytest.skip("this filesystem has no hard links")
    (data / "wal.log.tmp").write_bytes(b"half a copy")
    db = Database(tmp_path)
    assert len(db.open_collection("c")) == 4
    db.close()
    db = Database(tmp_path)
    assert len(db.open_collection("c")) == 4
    db.close()
    assert not list(data.glob("*.tmp"))
