"""New data directories are owner-only; an existing directory keeps its mode (L36, T099).

Before: every directory was made with the process umask (0o755 by default), so any other account on the machine could
list and read the plaintext records.  POSIX only: Windows has no mode bits.
"""

from __future__ import annotations

import os
import stat
import sys

import numpy as np
import pytest

from annex import Database

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="Windows has no POSIX modes")


def mode(path) -> int:
    return stat.S_IMODE(os.stat(path).st_mode)


def test_a_new_database_collection_and_data_directory_are_owner_only(tmp_path):
    old = os.umask(0o022)  # the common default, which used to produce 0o755
    try:
        db = Database(tmp_path / "db")
        c = db.create_collection("c", dim=4, metric="l2", index="flat")
        c.upsert("a", np.array([1, 0, 0, 0], dtype=np.float32), {"k": "v"})
        db.close()
    finally:
        os.umask(old)
    root = tmp_path / "db"
    dirs = [root, *[p for p in root.rglob("*") if p.is_dir()]]
    assert len(dirs) >= 3  # the database, the collection and its data directory at least
    for d in dirs:
        assert mode(d) & 0o077 == 0, f"{d} is {oct(mode(d))}"


def test_an_existing_directory_keeps_its_mode(tmp_path):
    root = tmp_path / "db"
    root.mkdir(mode=0o755)
    os.chmod(root, 0o755)
    db = Database(root)
    db.close()
    assert mode(root) == 0o755  # never chmod a directory the owner made
