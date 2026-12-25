"""A database directory received from someone else (a backup, a copy, an archive) is data, not authority: opening it,
writing to it and erasing from it must never change a file outside it.

Before the fix, a symbolic link named ``leftover.tmp`` made a plain open zero-fill whatever it pointed at, a linked
``annex.lock`` was truncated, and a manifest naming ``../../x`` made compaction shred ``x``."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from annex import Database
from annex.activation import LOG_FILE, log_for
from annex.errors import AnnexError, CorruptionError
from annex.storage.lsm import JOURNAL, MANIFEST
from annex.storage.sealed import read_sealed, write_sealed

VICTIM = b"keep me: I belong to no database\n" * 8

#: every file the engine writes, truncates, renames over or shreds, and names it only cleans up
PLANTED = [
    "annex.lock",
    "c/data/wal.log",
    "c/data/wal.log.shred.tmp",
    f"c/data/{JOURNAL}",
    f"c/data/{MANIFEST}.tmp",
    "c/data/leftover.tmp",
    "c/data/leftover.aseg",
    "c/data/seg-999999-1-ffffff.aseg",
    "c/data/seg-999999-1-ffffff.aseg.tmp",
    f"c/{LOG_FILE}",
    f"c/{LOG_FILE}.tmp",
    f"c/{LOG_FILE}.old",
    "c/scope_versions.json.tmp",
    "c/collection.json.tmp",
]


def _symlink(target: Path, link: Path) -> None:
    try:
        os.symlink(target, link)
    except (OSError, NotImplementedError):  # Windows without the privilege
        pytest.skip("this account cannot create symbolic links")


def _vector(i: int) -> np.ndarray:
    return np.array([1.0, i, i * i, 1.0], dtype=np.float32)


def _make(root: Path) -> None:
    db = Database(root)
    col = db.create_collection("c", dim=4)
    for i in range(3):
        col.upsert(f"d{i}", _vector(i))
    col._store.flush()
    col.upsert("d3", _vector(3))
    db.close()


def _use(root: Path) -> None:
    """Every path that writes: recovery, append, flush, compaction, use log, erasure and reopen."""
    db = Database(root)
    col = db.open_collection("c")
    col.upsert("e0", _vector(5))
    col._store.flush()
    col.upsert("e1", _vector(6))
    col.delete("d0")
    log_for(col).mark("tester", ["d1"], "session-1")
    col._store.flush()
    col._store.compact()
    col.erase_many(["d1", "e0"])
    db.close()
    db = Database(root)
    db.open_collection("c")
    db.close()


@pytest.mark.parametrize("planted", PLANTED)
def test_a_planted_link_never_reaches_outside(tmp_path: Path, planted: str) -> None:
    root = tmp_path / "db"
    _make(root)
    victim = tmp_path / "victim.txt"
    victim.write_bytes(VICTIM)
    link = root / planted
    link.unlink(missing_ok=True)
    _symlink(victim, link)
    try:
        _use(root)
    except AnnexError:
        pass  # refusing the directory is an answer; destroying the file is not
    finally:
        assert victim.read_bytes() == VICTIM


@pytest.mark.parametrize("name", ["../../../outside.aseg", "ABSOLUTE", "link.aseg", ".."])
def test_a_manifest_cannot_name_a_segment_outside_the_store(tmp_path: Path, name: str) -> None:
    root = tmp_path / "db"
    _make(root)
    data = root / "c" / "data"
    outside = tmp_path / "outside.aseg"
    outside.write_bytes(next(data.glob("*.aseg")).read_bytes())  # a segment the engine can parse
    before = outside.read_bytes()
    if name == "ABSOLUTE":
        name = str(outside)
    elif name == "link.aseg":
        _symlink(outside, data / name)
    payload, _ = read_sealed(data / MANIFEST)
    payload["segments"] = [*payload["segments"], name]
    write_sealed(data / MANIFEST, payload)
    with pytest.raises(CorruptionError):
        _use(root)
    assert outside.read_bytes() == before


def test_cleanup_removes_only_what_the_engine_writes(tmp_path: Path) -> None:
    root = tmp_path / "db"
    _make(root)
    data = root / "c" / "data"
    leftover = data / "seg-000042-1-abcdef.aseg"  # an interrupted rewrite
    half = data / "seg-000043-1-abcdef.aseg.tmp"
    old_manifest = data / "MANIFEST.tmp"  # what versions before 132a77c left after a crash
    foreign = [data / "notes.tmp", data / "export.aseg"]
    for path in [leftover, half, old_manifest, *foreign]:
        path.write_bytes(VICTIM)
    db = Database(root)
    db.open_collection("c")
    db.close()
    assert not leftover.exists() and not half.exists() and not old_manifest.exists()
    assert all(path.read_bytes() == VICTIM for path in foreign)


@pytest.mark.parametrize("planted", PLANTED)
def test_a_planted_hard_link_never_reaches_outside(tmp_path: Path, planted: str) -> None:
    root = tmp_path / "db"
    _make(root)
    victim = tmp_path / "victim.txt"
    victim.write_bytes(VICTIM)
    link = root / planted
    link.unlink(missing_ok=True)
    try:
        os.link(victim, link)
    except OSError:
        pytest.skip("this filesystem has no hard links")
    try:
        _use(root)
    except AnnexError:
        pass
    finally:
        assert victim.read_bytes() == VICTIM


@pytest.mark.parametrize(
    "planted",
    [
        "c/collection.json",
        f"c/data/{MANIFEST}",
        "c/data/wal.log",
        f"c/data/{JOURNAL}",
        f"c/{LOG_FILE}",
        "annex.lock",
        f"c/data/{MANIFEST}.tmp",
        f"c/{LOG_FILE}.tmp",
        f"c/{LOG_FILE}.old",
    ],
)
def test_a_named_pipe_is_refused_instead_of_waited_on(tmp_path: Path, planted: str) -> None:
    if not hasattr(os, "mkfifo"):
        pytest.skip("no named pipes here")
    root = tmp_path / "db"
    _make(root)
    (root / planted).unlink(missing_ok=True)
    os.mkfifo(root / planted)
    script = (
        "import sys\nfrom pathlib import Path\nsys.path.insert(0, sys.argv[2])\n"
        "from test_tampered_store import _use\nfrom annex.errors import AnnexError\n"
        "try:\n    _use(Path(sys.argv[1]))\nexcept AnnexError:\n    pass\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", script, str(root), str(Path(__file__).parent)],
        timeout=60,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr[-2000:]


@pytest.mark.parametrize("level", ["c", "c/data"])
def test_a_linked_directory_is_refused_unless_the_caller_allows_it(
    tmp_path: Path, level: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make(tmp_path / "other")  # someone's live database
    _make(tmp_path / "db")
    inside = tmp_path / "db" / level
    inside.rename(tmp_path / "moved")
    _symlink(tmp_path / "other" / level, inside)
    before = {p: p.read_bytes() for p in (tmp_path / "other" / "c").rglob("*") if p.is_file()}
    with pytest.raises(CorruptionError, match="ANNEX_ALLOW_LINKED_COLLECTIONS"):
        _use(tmp_path / "db")
    assert {
        p: p.read_bytes() for p in (tmp_path / "other" / "c").rglob("*") if p.is_file()
    } == before
    monkeypatch.setenv("ANNEX_ALLOW_LINKED_COLLECTIONS", "1")
    _use(tmp_path / "db")


@pytest.mark.parametrize("name", ["wal.log", "MANIFEST.json"])
def test_a_linked_data_directory_cannot_rewrite_another_program_s_files(
    tmp_path: Path, name: str
) -> None:
    root = tmp_path / "db"
    _make(root)
    project = tmp_path / "project"
    project.mkdir()
    (project / name).write_bytes(b'{"name": "my app", "icons": []}')
    (root / "c" / "data").rename(tmp_path / "moved")
    _symlink(project, root / "c" / "data")
    with pytest.raises(CorruptionError):
        _use(root)
    assert (project / name).read_bytes() == b'{"name": "my app", "icons": []}'
    assert sorted(p.name for p in project.iterdir()) == [name]


def test_a_dangling_link_cannot_stop_the_use_log_being_zeroed(tmp_path: Path) -> None:
    if os.name == "nt":
        pytest.skip("holds the log open across its replacement, which Windows refuses")
    root = tmp_path / "db"
    _make(root)
    db = Database(root)
    col = db.open_collection("c")
    log_for(col).mark("tester", ["d1", "d2"], "session-1")
    old = root / "c" / f"{LOG_FILE}.old"
    _symlink(tmp_path / "nowhere", old)
    held = open(root / "c" / LOG_FILE, "rb")  # noqa: SIM115 - the old log, read after the rewrite
    try:
        col.erase_many(["d1"])
        assert b"d1" not in held.read()
    finally:
        held.close()
        db.close()
