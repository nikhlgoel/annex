"""On macOS ``fsync`` hands data to the drive but leaves it in the drive's cache: only ``F_FULLFSYNC`` makes it
survive a power cut. Every point the engine calls durable has to reach that.

The macOS call is replaced by a recorder, so these run on every platform that has ``fcntl``.
"""

from __future__ import annotations

import errno
import os
import re
import sys
from pathlib import Path

import numpy as np
import pytest

import annex
from annex import Database
from annex.config import StorageConfig

fcntl = pytest.importorskip("fcntl")
from annex.storage import durable  # noqa: E402

PRETEND = 0x1234


@pytest.fixture
def flushes(monkeypatch):
    """``(synced, flushed)``: the inodes given to ``fsync`` and to the full flush."""
    synced, flushed = [], []
    real_fsync, real_fcntl = os.fsync, fcntl.fcntl

    def fsync(fd):
        synced.append(os.fstat(fd).st_ino)
        real_fsync(fd)

    def control(fd, op, *args):
        if op != PRETEND:
            return real_fcntl(fd, op, *args)
        flushed.append(os.fstat(fd).st_ino)
        return 0

    monkeypatch.setattr(durable, "F_FULLFSYNC", PRETEND)
    monkeypatch.setattr(os, "fsync", fsync)
    monkeypatch.setattr(fcntl, "fcntl", control)
    return synced, flushed


def test_every_sync_the_engine_makes_reaches_the_drive_platter(tmp_path, flushes):
    synced, flushed = flushes
    with Database(tmp_path) as db:
        coll = db.create_collection(
            "c", dim=4, index="flat", storage=StorageConfig(wal_sync=True, compaction_trigger=2)
        )
        vec = np.ones(4, dtype=np.float32)
        coll.upsert("a", vec)
        log = (tmp_path / "c" / "data" / "wal.log").stat().st_ino
        assert log in flushed
        coll.flush()
        with coll.transaction() as tx:
            tx.upsert("b", vec)
        coll.flush()  # a second segment: compaction
        coll.delete("a")
        coll.erase("b")
    assert flushed == synced


def _raising(code):
    def control(fd, op, *args):
        raise OSError(code, os.strerror(code))

    return control


@pytest.mark.parametrize("code", [errno.ENOTSUP, errno.EINVAL, errno.ENOTTY])
def test_a_filesystem_without_the_full_flush_still_gets_fsync(tmp_path, monkeypatch, code):
    monkeypatch.setattr(durable, "F_FULLFSYNC", PRETEND)
    monkeypatch.setattr(fcntl, "fcntl", _raising(code))
    with open(tmp_path / "f", "wb") as fh:
        durable.fsync(fh.fileno())


def test_a_failed_full_flush_fails_the_write_and_leaves_nothing_behind(tmp_path, monkeypatch):
    with Database(tmp_path) as db:
        coll = db.create_collection("c", dim=4, index="flat", storage=StorageConfig(wal_sync=True))
        vec = np.ones(4, dtype=np.float32)
        coll.upsert("kept", vec)
        with monkeypatch.context() as m:
            m.setattr(durable, "F_FULLFSYNC", PRETEND)
            m.setattr(fcntl, "fcntl", _raising(errno.EIO))
            with pytest.raises(OSError, match=os.strerror(errno.EIO)):
                coll.upsert("lost", vec)
    with Database(tmp_path) as db:
        coll = db.open_collection("c")
        assert coll.get("kept") is not None
        assert coll.get("lost") is None


@pytest.mark.skipif(sys.platform != "darwin", reason="the real call exists only on macOS")
def test_on_macos_the_real_call_is_in_use(tmp_path):
    assert durable.F_FULLFSYNC == fcntl.F_FULLFSYNC
    with open(tmp_path / "f", "wb") as fh:
        fh.write(b"x")
        fh.flush()
        durable.fsync(fh.fileno())
    fd = os.open(tmp_path, os.O_RDONLY)
    try:
        durable.fsync(fd)
    finally:
        os.close(fd)


def test_nothing_in_the_engine_calls_os_fsync_itself():
    package = Path(annex.__file__).resolve().parent
    offenders = [
        str(path.relative_to(package))
        for path in package.rglob("*.py")
        if path.name != "durable.py" and re.search(r"\bos\.fsync\(", path.read_text("utf-8"))
    ]
    assert offenders == []
