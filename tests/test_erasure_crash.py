"""Erasure must survive a crash at every durable step (round 8).

A child process erases a document and dies (os._exit, no cleanup) at the N-th fsync inside the
erase, for every N; the parent reopens the store and checks that the erased document is never
served again, that the journal names it (so a backup restored later replays it), that the other
documents survive and that, once recovery has finished, no file holds the erased bytes.

The first version of the recovery path failed this at N = 1: the ERASE frame was durable but the
records it erased had been replayed before it, so they were served again.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap

import numpy as np
import pytest

from annex import Database

CHILD = textwrap.dedent(
    """
    import os, sys
    import numpy as np
    from annex import Database
    root, crash_at = sys.argv[1], int(sys.argv[2])
    db = Database(root)
    coll = db.open_collection("c")
    real, calls = os.fsync, [0]
    def fsync(fd):
        real(fd)
        calls[0] += 1
        if calls[0] == crash_at:
            os._exit(17)
    os.fsync = fsync
    coll.erase("victim")
    print(calls[0], flush=True)
    os._exit(0)
    """
)

MARKER = np.full(8, 1234.5678, dtype=np.float32)


def _seed(root):
    db = Database(root)
    coll = db.create_collection("c", dim=8, index="flat", metric="l2")
    rng = np.random.default_rng(3)
    for i in range(30):
        coll.upsert(f"doc-{i}", rng.standard_normal(8).astype(np.float32), {"i": i})
        if i == 9:
            coll.upsert("victim", MARKER, {"secret": "victim-payload-xyz"})
        if i == 19:
            coll.flush()  # the victim lives in a segment, other documents in the WAL too
    db.close()


def _run(root, crash_at):
    out = subprocess.run(
        [sys.executable, "-c", CHILD, str(root), str(crash_at)], capture_output=True, text=True
    )
    assert out.returncode in (0, 17), out.stderr
    return out


def test_count_fsyncs_in_an_erase(tmp_path):
    _seed(tmp_path / "db")
    out = _run(tmp_path / "db", 10**9)
    assert out.returncode == 0 and int(out.stdout) >= 3


@pytest.mark.parametrize("crash_at", range(1, 16))  # an erase here makes 14 fsyncs
def test_erasure_survives_a_crash_at_every_fsync(tmp_path, crash_at):
    root = tmp_path / "db"
    _seed(root)
    _run(root, crash_at)
    db = Database(root)
    coll = db.open_collection("c")
    assert coll.get("victim") is None
    hits = coll.search(MARKER, k=31).hits
    assert "victim" not in {h.id for h in hits}
    assert all(coll.get(f"doc-{i}") is not None for i in range(30))
    # the ERASE frame is durable from the first fsync: the journal must name the victim, or a
    # backup restored later would serve it again
    digest = coll._store.digest("victim").hex()  # noqa: SLF001
    assert digest in coll.erasure_journal()
    db.close()
    for f in root.rglob("*"):
        if f.is_file():
            blob = f.read_bytes()
            assert b"victim-payload-xyz" not in blob, f
            assert MARKER.tobytes() not in blob, f
