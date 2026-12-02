"""Every file-changing operation must survive a crash at each of its fsyncs (round 8).

A child process runs one operation on a seeded store and dies (os._exit) at its N-th fsync, for
every N the operation makes; the parent reopens the store and checks the operation's contract:

- flush, compaction (through flush), vacuum: nothing acknowledged before them is lost or changed;
- a transaction and a batch upsert: all of their writes or none, and nothing else touched;
- a delete: the document is either gone or intact, and nothing else touched.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap

import numpy as np
import pytest

from annex import Database
from annex.config import StorageConfig

OPS = {
    "flush": "coll.flush()",
    "compact": "coll.flush()",  # the store is seeded one flush short of its compaction trigger
    "vacuum": "coll.vacuum()",
    "transaction": textwrap.dedent(
        """
        with coll.transaction() as tx:
            for i in range(5):
                tx.upsert(f"new-{i}", np.full(8, 0.5 + i, dtype=np.float32), {"batch": "t"})
            tx.delete("doc-3")
        """
    ),
    "upsert_many": textwrap.dedent(
        """
        coll.upsert_many(
            {"id": f"new-{i}", "vector": np.full(8, 0.5 + i, dtype=np.float32), "metadata": {"batch": "m"}}
            for i in range(5)
        )
        """
    ),
    "delete": "coll.delete('doc-3')",
}

CHILD = textwrap.dedent(
    """
    import os, sys
    import numpy as np
    from annex import Database
    root, crash_at = sys.argv[1], int(sys.argv[2])
    coll = Database(root).open_collection("c")
    real, calls = os.fsync, [0]
    def fsync(fd):
        real(fd)
        calls[0] += 1
        if calls[0] == crash_at:
            os._exit(17)
    os.fsync = fsync
    exec(sys.argv[3])
    print(calls[0], flush=True)
    os._exit(0)
    """
)


def _seed(root, op, sync=False):
    db = Database(root)
    storage = StorageConfig(compaction_trigger=3 if op == "compact" else 4, wal_sync=sync)
    coll = db.create_collection("c", dim=8, index="flat", metric="l2", storage=storage)
    rng = np.random.default_rng(5)
    truth = {}
    for i in range(30):
        vec = rng.standard_normal(8).astype(np.float32)
        coll.upsert(f"doc-{i}", vec, {"i": i})
        truth[f"doc-{i}"] = vec
        if i in (9, 19):
            coll.flush()  # two segments: one more flush reaches the compaction trigger of 3
    if op == "vacuum":
        coll.upsert("doc-0", truth["doc-0"] + 1, {"i": 0})  # an old version for vacuum to drop
        truth["doc-0"] = truth["doc-0"] + 1
    db.close()
    return truth


def _fsyncs(tmp_path, op, sync=False):
    root = tmp_path / "count"
    _seed(root, op, sync)
    out = subprocess.run(
        [sys.executable, "-c", CHILD, str(root), str(10**9), OPS[op]],
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stderr
    return int(out.stdout)


@pytest.mark.parametrize("sync", [False, True], ids=["wal_sync_off", "wal_sync_on"])
@pytest.mark.parametrize("op", sorted(OPS))
def test_every_crash_point_keeps_the_contract(tmp_path, op, sync):
    total = _fsyncs(tmp_path, op, sync)
    assert total >= 0  # delete and vacuum only append to the WAL (wal_sync is off by default)
    for crash_at in range(1, total + 2):
        root = tmp_path / f"r{crash_at}"
        truth = _seed(root, op, sync)
        out = subprocess.run(
            [sys.executable, "-c", CHILD, str(root), str(crash_at), OPS[op]],
            capture_output=True,
            text=True,
        )
        assert out.returncode in (0, 17), out.stderr
        db = Database(root)
        coll = db.open_collection("c")
        where = f"{op} crashing at fsync {crash_at}/{total}"
        new = [coll.get(f"new-{i}", include_vector=True) for i in range(5)]
        assert all(h is None for h in new) or all(h is not None for h in new), where
        deleted = coll.get("doc-3") is None
        if op == "transaction":
            assert deleted == (new[0] is not None), where  # the delete commits with the upserts
        for doc, vec in truth.items():
            hit = coll.get(doc, include_vector=True)
            if doc == "doc-3" and op in ("transaction", "delete") and hit is None:
                continue
            assert hit is not None and np.array_equal(hit.vector, vec), f"{where}: {doc}"
        db.close()
