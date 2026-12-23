"""One Database object per directory: the OS lock on ``<path>/annex.lock``."""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import pytest

import annex
from annex import ConflictError, Database, DatabaseLockedError
from annex.db import LOCK_FILE

SRC = Path(annex.__file__).resolve().parent.parent

HOLDER = """
import sys, time
from annex import Database
db = Database(sys.argv[1])
print("ready", flush=True)
if sys.argv[2] == "sleep":
    time.sleep(120)
# "exit": fall off the end with the database still open
"""


def _child_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(SRC), env.get("PYTHONPATH")]))
    return env


def _start_holder(path: Path, mode: str) -> subprocess.Popen:
    child = subprocess.Popen(
        [sys.executable, "-c", HOLDER, str(path), mode],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=_child_env(),
    )
    assert child.stdout is not None
    line = child.stdout.readline()
    if line.strip() != "ready":
        child.kill()
        raise AssertionError(f"holder did not open the database: {child.stderr.read()}")
    return child


def test_second_open_in_same_process_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "db"
    first = Database(path)
    with pytest.raises(DatabaseLockedError, match="already open") as info:
        Database(path)
    assert isinstance(info.value, ConflictError)
    assert str(path) in str(info.value)
    # a refused open does not disturb the holder
    with pytest.raises(DatabaseLockedError):
        Database(path)
    first.close()
    Database(path).close()  # opens once released


def test_close_twice_is_safe_and_releases(tmp_path: Path) -> None:
    path = tmp_path / "db"
    db = Database(path)
    db.close()
    db.close()
    Database(path).close()


def test_context_manager_releases_on_exit(tmp_path: Path) -> None:
    path = tmp_path / "db"
    with Database(path) as db:
        db.create_collection("c", dim=2)
        with pytest.raises(DatabaseLockedError):
            Database(path)
    Database(path).close()


def test_context_manager_releases_on_exception(tmp_path: Path) -> None:
    path = tmp_path / "db"
    with pytest.raises(RuntimeError), Database(path):
        raise RuntimeError("boom")
    Database(path).close()


def test_closed_object_cannot_write_while_another_holds_the_directory(tmp_path: Path) -> None:
    path = tmp_path / "db"
    db = Database(path)
    db.create_collection("c", dim=2)
    db.close()
    other = Database(path)
    try:
        # reopening a closed object re-takes the lock rather than writing unlocked
        with pytest.raises(DatabaseLockedError):
            db.create_collection("c", dim=2)
        with pytest.raises(DatabaseLockedError):
            db.open_collection("c")
    finally:
        other.close()


def test_lock_is_released_when_the_object_is_garbage_collected(tmp_path: Path) -> None:
    path = tmp_path / "db"
    db = Database(path)
    del db  # no close(): CPython frees the object, and the finalizer releases the lock
    Database(path).close()


def test_other_process_holds_the_lock_until_it_exits(tmp_path: Path) -> None:
    path = tmp_path / "db"
    path.mkdir()
    child = _start_holder(path, "exit")
    try:
        assert child.wait(timeout=60) == 0
    finally:
        if child.poll() is None:
            child.kill()
    Database(path).close()


def test_other_process_holding_the_lock_refuses_this_process(tmp_path: Path) -> None:
    path = tmp_path / "db"
    path.mkdir()
    child = _start_holder(path, "sleep")
    try:
        with pytest.raises(DatabaseLockedError):
            Database(path)
    finally:
        child.kill()
        child.wait(timeout=30)


def test_sigkilled_holder_releases_the_lock(tmp_path: Path) -> None:
    path = tmp_path / "db"
    path.mkdir()
    child = _start_holder(path, "sleep")
    try:
        with pytest.raises(DatabaseLockedError):
            Database(path)
        child.kill()  # SIGKILL on POSIX: no cleanup code runs in the child
        child.wait(timeout=30)
    finally:
        if child.poll() is None:
            child.kill()
    Database(path).close()


def test_failure_inside_init_after_the_lock_releases_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "db"

    def boom() -> str:
        raise RuntimeError("hostname lookup failed")

    # the holder record is written after the lock is taken, inside Database.__init__
    monkeypatch.setattr(socket, "gethostname", boom)
    with pytest.raises(RuntimeError, match="hostname") as failed:
        Database(path)
    monkeypatch.undo()
    # the failed object is still alive here (its traceback references it), yet the lock is free
    assert failed.value is not None
    Database(path).close()


def test_lock_file_is_root_level_and_not_a_collection(tmp_path: Path) -> None:
    path = tmp_path / "db"
    with Database(path) as db:
        coll = db.create_collection("c", dim=2)
        coll.upsert("a", [1.0, 0.0], {"k": 1})
        assert (path / LOCK_FILE).is_file()
        assert not (path / "c" / LOCK_FILE).exists()
        assert db.list_collections() == ["c"]
        assert list(db) == ["c"]


def test_erasure_scan_and_verification_ignore_the_lock_file(tmp_path: Path) -> None:
    path = tmp_path / "db"
    with Database(path) as db:
        coll = db.create_collection("c", dim=2)
        coll.upsert("secret-doc", [0.5, 0.5], {"k": 1}, text="secret words")
        coll.flush()
        receipt = coll.erase("secret-doc")
        assert receipt.verified
        assert not (path / "c" / LOCK_FILE).exists()
        assert (path / LOCK_FILE).is_file()


@pytest.mark.skipif(
    sys.platform == "win32", reason="a locked file cannot be read by another handle on Windows"
)
def test_backup_copy_including_the_lock_file_opens_independently(tmp_path: Path) -> None:
    src = tmp_path / "live"
    with Database(src) as db:
        db.create_collection("c", dim=2).upsert("a", [1.0, 0.0], {"k": 1})
        # copy while the live database is open: the copy carries a stale lock file
        backup = tmp_path / "backup"
        shutil.copytree(src, backup)
    with Database(backup) as copy:
        assert copy["c"].get("a") is not None
    Database(src).close()  # the live directory is free again once its owner closed it


@pytest.mark.skipif(not hasattr(os, "fork"), reason="POSIX fork only")
def test_a_forked_child_that_exits_does_not_release_the_parents_lock(tmp_path):
    """flock belongs to the open file description, which fork shares. A child that exits normally
    runs its exit-time finalizers; if those unlocked the inherited descriptor, the parent would lose
    its lock while still writing, and a second process could open the same directory."""
    path = tmp_path / "db"
    script = f"""
import os, subprocess, sys
from annex import Database
db = Database({str(path)!r})
pid = os.fork()
if pid == 0:
    sys.exit(0)  # normal interpreter exit: atexit and weakref finalizers run in the child
os.waitpid(pid, 0)
probe = "from annex import Database\\nDatabase({str(path)!r})"
r = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
print("second-open-refused" if "DatabaseLockedError" in r.stderr else "second-open-ALLOWED")
db.close()
"""
    out = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=120
    )
    assert "second-open-refused" in out.stdout, (out.stdout, out.stderr)
