"""L36 (second half): files the engine creates are owner-only, and opening a database whose directory is open to group
or others says so. The directories were already 0700 (T099); a file inside one is unreachable to other accounts only
as long as nobody loosens the directory, copies the tree, or restores it from an archive that drops the modes.
"""

from __future__ import annotations

import logging
import os
import stat
import sys

import numpy as np
import pytest

from annex import Database

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="Windows has no POSIX modes")

DIM = 4


@pytest.fixture
def open_umask():
    old = os.umask(0)  # the most permissive process: nothing is taken away from a requested mode
    yield
    os.umask(old)


def vec(i):
    return np.arange(DIM, dtype=np.float32) + i


def loose_files(root):
    found = []
    for dirpath, _dirs, files in os.walk(root):
        for name in files:
            p = os.path.join(dirpath, name)
            mode = stat.S_IMODE(os.lstat(p).st_mode)
            if mode & 0o077:
                found.append((p, oct(mode)))
    return found


def test_every_file_the_engine_writes_is_owner_only_even_with_an_open_umask(tmp_path, open_umask):
    db = Database(tmp_path / "db")
    c = db.create_collection("c", DIM, index="flat", metric="l2")
    for i in range(60):
        c.upsert(f"d{i}", vec(i), {"g": i % 3}, text=f"doc {i}")
    c.flush()  # segment, manifest
    c.delete("d1")
    c.vacuum()
    c.erase("d2")  # rewrites files, journal
    c.flush()
    db.close()
    assert loose_files(tmp_path / "db") == []


def test_the_log_and_the_use_history_are_owner_only(tmp_path, open_umask):
    db = Database(tmp_path / "db")
    c = db.create_collection("c", DIM, index="flat", metric="l2")
    c.upsert("a", vec(1))  # the write-ahead log, before any flush
    assert loose_files(tmp_path / "db") == []
    db.close()


def test_opening_a_database_open_to_others_warns_and_leaves_the_mode_alone(tmp_path, caplog):
    root = tmp_path / "db"
    Database(root).close()
    os.chmod(root, 0o755)
    with caplog.at_level(logging.WARNING, logger="annex"):
        Database(root).close()
    messages = " ".join(r.getMessage() for r in caplog.records)
    assert "chmod 700" in messages and str(root) in messages
    assert (
        stat.S_IMODE(os.stat(root).st_mode) == 0o755
    )  # a warning, never a silent change of someone's directory


def test_a_database_made_by_this_version_does_not_warn(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="annex"):
        Database(tmp_path / "fresh").close()
        Database(tmp_path / "fresh").close()
    assert not [r for r in caplog.records if "chmod" in r.getMessage()]
