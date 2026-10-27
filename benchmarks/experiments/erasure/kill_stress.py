"""SIGKILL at random moments while documents are written and erased; check every recovery.

A child process writes and erases documents in a loop, printing an acknowledgement after each call
returns. The parent kills it with SIGKILL after a random delay, reopens the store, and checks:
  - every acknowledged erasure: the id is gone and no file holds its vector bytes;
  - every acknowledged write that was not erased afterwards: the document is present and intact;
  - an erasure in flight when the kill landed may complete or not, but never half-way (no bytes left
    if the id is gone).
The same store is reused across rounds, so recovery runs on top of earlier recoveries.

    python kill_stress.py <workdir> [rounds]
"""

from __future__ import annotations

import json
import random
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

DIM = 16
CHILD = r"""
import os, sys, random, numpy as np
from annex import Database
from annex.config import StorageConfig
def vec(doc_id):
    return np.random.default_rng(abs(hash(doc_id)) % (2**32)).standard_normal(16).astype(np.float32)
db = Database(sys.argv[1])
try:
    c = db.open_collection("mem")
except Exception:
    c = db.create_collection("mem", dim=16, metric="l2",
                             storage=StorageConfig(memtable_max_records=16, compaction_trigger=2))
rnd = random.Random(int(sys.argv[2]))
alive = [d for d in c._current]
print("READY -", flush=True)
n = int(sys.argv[3])
while True:
    roll = rnd.random()
    if roll < 0.15 and alive:
        victims = rnd.sample(alive, min(len(alive), rnd.randint(1, 3)))
        for v in victims:
            print("I", v, flush=True)  # intent: a kill from here on may or may not complete it
        c.erase_many(victims)
        for v in victims:
            alive.remove(v)
            print("E", v, flush=True)
    elif roll < 0.25:
        ids = [f"b{n}-{j}" for j in range(rnd.randint(2, 6))]
        n += 1
        c.upsert_many({"id": i, "vector": vec(i), "metadata": {"k": i}} for i in ids)
        alive += ids
        for i in ids:
            print("W", i, flush=True)
    else:
        i = f"s{n}"
        n += 1
        c.upsert(i, vec(i), {"k": i}, text="note for " + i)
        alive.append(i)
        print("W", i, flush=True)
"""


def vec(doc_id: str) -> np.ndarray:
    # same derivation as the child; hash randomisation is disabled for both via PYTHONHASHSEED
    return np.random.default_rng(abs(hash(doc_id)) % (2**32)).standard_normal(DIM).astype(np.float32)


def main() -> int:
    import os

    work = Path(sys.argv[1])
    rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 25
    data = work / "db"
    erased: set[str] = set()
    written: set[str] = set()
    in_flight: set[str] = set()
    counter = 0
    failures = []
    env = dict(os.environ, PYTHONHASHSEED="0")
    assert os.environ.get("PYTHONHASHSEED") == "0", "run with PYTHONHASHSEED=0"
    for r in range(rounds):
        proc = subprocess.Popen(
            [sys.executable, "-c", CHILD, str(data), str(r), str(counter * 1000 + r * 100000)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
        )
        rr = random.Random(r)
        phase = "startup" if rr.random() < 0.3 else "workload"
        if phase == "startup":  # i.e. during recovery from the previous kill
            time.sleep(rr.uniform(0.05, 1.5))
        else:
            assert proc.stdout.readline().startswith("READY")
            time.sleep(rr.uniform(0.2, 3.0))
        proc.send_signal(signal.SIGKILL)
        out, err = proc.communicate()
        counter += 1
        intents = set()
        for line in out.splitlines():
            kind, doc = line.split()
            if kind == "READY":
                continue
            if kind == "I":
                intents.add(doc)
            else:
                (erased if kind == "E" else written).add(doc)
        written -= erased
        in_flight |= intents - erased
        from annex import Database

        db = Database(data)
        c = db.open_collection("mem")
        for d in sorted(in_flight):  # settled by recovery: either erased completely or still present
            if c.get(d) is None:
                erased.add(d)
                written.discard(d)
            in_flight.discard(d)
        missing = [d for d in written if c.get(d) is None]
        wrong = [d for d in written if c.get(d) is not None and c.get(d).metadata != {"k": d}]
        resurrected = [d for d in erased if c.get(d) is not None]
        blobs = [f.read_bytes() for f in (data / "mem").rglob("*") if f.is_file()]
        leaked = [d for d in erased if any(vec(d).tobytes() in b for b in blobs)]
        stats = c._store.stats()
        db.close()
        row = {
            "round": r, "killed_during": phase,
            "acked_writes": len(written), "acked_erasures": len(erased),
            "missing": len(missing), "wrong": len(wrong), "resurrected": len(resurrected),
            "bytes_left": len(leaked), "pending_after_recovery": stats["pending_erasures"],
            "child_error": err.strip().splitlines()[-1] if err.strip() and "Traceback" in err else "",
        }
        print(json.dumps(row), flush=True)
        if missing or wrong or resurrected or leaked or row["child_error"]:
            row["examples"] = {"missing": sorted(missing)[:5], "resurrected": sorted(resurrected)[:5]}
            failures.append(row)
            if os.environ.get("STOP_ON_FAILURE"):
                print(json.dumps(row))
                return 1
    print(json.dumps({"rounds": rounds, "failures": len(failures), "writes": len(written), "erasures": len(erased)}))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
