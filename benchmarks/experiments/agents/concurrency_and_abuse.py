"""Multi-agent concurrency and tool-call abuse against today's ANNEX engine.

C1 lost updates: N agents increment a shared memory field by read-modify-write.
   (a) plain upserts, (b) transaction begun AFTER reading (a common agent pattern),
   (c) transaction begun BEFORE reading, retried on conflict, (d) read through the transaction (txn.get).
C2 atomicity under concurrent readers: writers commit pairs of documents in one transaction; readers
   at a snapshot must see both or neither.
C3 lost delete: agent A opens a transaction, agent B deletes a document, A's transaction upserts it.
C5 transaction atomicity under a bad write: one invalid vector in a transaction must leave nothing applied.
C4 snapshot vs vacuum: a snapshot opened before a delete must keep its answer after vacuum.
E1 physical erasure: after delete, vacuum, flush and compaction, do the document's bytes remain on disk?
A1 malformed inputs an LLM produces: wrong shapes, NaN/Inf, huge k, empty or huge ids, odd metadata.
"""

from __future__ import annotations

import os
import tempfile
import threading
from pathlib import Path

import numpy as np

from annex import Database
from annex.errors import ConflictError

rng = np.random.default_rng(0)
DIM = 16


def fresh():
    db = Database(tempfile.mkdtemp(dir=os.environ.get("ANNEX_SANDBOX")))
    return db, db.create_collection("mem", dim=DIM)


def c1(mode, agents=8, rounds=25):
    db, c = fresh()
    v = rng.standard_normal(DIM)
    c.upsert("counter", v, {"count": 0})
    conflicts = [0]

    def agent():
        for _ in range(rounds):
            while True:
                if mode == "plain":
                    cur = c.get("counter").metadata["count"]
                    c.upsert("counter", v, {"count": cur + 1})
                    break
                if mode == "txn_after_read":
                    cur = c.get("counter").metadata["count"]
                    t = c.transaction()
                    t.upsert("counter", v, {"count": cur + 1})
                elif mode == "txn_get":
                    t = c.transaction()
                    cur = t.get("counter").metadata["count"]
                    t.upsert("counter", v, {"count": cur + 1})
                else:  # txn_before_read
                    t = c.transaction()
                    cur = c.get("counter").metadata["count"]
                    t.upsert("counter", v, {"count": cur + 1})
                try:
                    t.commit()
                    break
                except ConflictError:
                    conflicts[0] += 1

    ts = [threading.Thread(target=agent) for _ in range(agents)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    final = c.get("counter").metadata["count"]
    db.close()
    return final, agents * rounds, conflicts[0]


def c2(pairs=200, readers=4):
    db, c = fresh()
    stop = threading.Event()
    torn = [0]
    checks = [0]

    def writer():
        for i in range(pairs):
            with c.transaction() as t:
                t.upsert(f"p{i}a", rng.standard_normal(DIM), {"pair": i})
                t.upsert(f"p{i}b", rng.standard_normal(DIM), {"pair": i})
        stop.set()

    def reader(seed):
        r = np.random.default_rng(seed)
        q = r.standard_normal(DIM)
        while not stop.is_set():
            i = int(r.integers(0, pairs))
            with c.snapshot() as snap:
                n = len(c.search(q, k=10, filter={"pair": i}, snapshot=snap).hits)
            checks[0] += 1
            if n not in (0, 2):
                torn[0] += 1

    ts = [threading.Thread(target=writer)] + [
        threading.Thread(target=reader, args=(s,)) for s in range(readers)
    ]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    db.close()
    return torn[0], checks[0]


def c3():
    db, c = fresh()
    c.upsert("x", rng.standard_normal(DIM), {"v": 1})
    t = c.transaction()
    c.delete("x")  # another agent deletes after t started
    t.upsert("x", rng.standard_normal(DIM), {"v": 2})
    try:
        t.commit()
        out = "committed: the concurrent delete was silently overwritten"
    except ConflictError:
        out = "conflict raised"
    db.close()
    return out


def c5():
    db, c = fresh()
    t = c.transaction()
    t.upsert("good1", rng.standard_normal(DIM))
    t.upsert("bad", np.ones(DIM + 3))
    t.upsert("good2", rng.standard_normal(DIM))
    try:
        t.commit()
        out = "committed?!"
    except Exception as e:  # noqa: BLE001
        out = f"raised {type(e).__name__}"
    present = [i for i in ("good1", "bad", "good2") if c.get(i) is not None]
    path = db.path
    db.close()
    db2 = Database(path)
    after = [i for i in ("good1", "bad", "good2") if db2.open_collection("mem").get(i) is not None]
    db2.close()
    return f"{out}; visible now {present or 'none'}; after reopen {after or 'none'}"


def c4():
    db, c = fresh()
    for i in range(20):
        c.upsert(f"d{i}", rng.standard_normal(DIM), {"i": i})
    q = rng.standard_normal(DIM)
    with c.snapshot() as snap:
        before = [h.id for h in c.search(q, k=5, snapshot=snap).hits]
        for h in before:
            c.delete(h)
        reclaimed = c.vacuum()
        after = [h.id for h in c.search(q, k=5, snapshot=snap).hits]
    reclaimed_after = c.vacuum()
    db.close()
    return before == after, reclaimed, reclaimed_after


def e1():
    db, c = fresh()
    root = Path(db.path) if hasattr(db, "path") else None
    secret_vec = np.full(DIM, 0.123456789, dtype=np.float32)
    marker = "ERASE-ME-7f3a9c"
    c.upsert("victim", secret_vec, {"note": marker}, text=f"{marker} private text")
    for i in range(30):
        c.upsert(f"d{i}", rng.standard_normal(DIM), {"i": i})
    c.flush()
    stages = {}

    def scan(stage):
        base = root or Path(c._store.root)  # noqa: SLF001
        hits = []
        for f in sorted(base.rglob("*")):
            if f.is_file():
                b = f.read_bytes()
                if marker.encode() in b or secret_vec.tobytes() in b:
                    hits.append(f.relative_to(base).as_posix())
        stages[stage] = hits

    scan("after write + flush")
    c.delete("victim")
    scan("after delete")
    c.vacuum()
    c.flush()
    scan("after vacuum + flush")
    c._store.compact()  # noqa: SLF001 - no public compaction API today
    scan("after compaction")
    db.close()
    scan("after close")
    return stages


def a1():
    db, c = fresh()
    for i in range(50):
        c.upsert(f"d{i}", rng.standard_normal(DIM), {"i": i})
    q = rng.standard_normal(DIM)
    cases = {
        "vector shaped (2, 8) for dim 16": lambda: c.upsert("x1", np.ones((2, 8))),
        "vector shaped (1, 16)": lambda: c.upsert("x2", np.ones((1, 16))),
        "vector with NaN": lambda: c.upsert("x3", np.r_[np.ones(15), np.nan]),
        "vector 1e39 (overflows float32)": lambda: c.upsert("x4", np.full(16, 1e39)),
        "vector 1e-50 (underflows to 0)": lambda: c.upsert("x5", np.full(16, 1e-50)),
        "all-zero vector (cosine undefined)": lambda: c.upsert("x6", np.zeros(16)),
        "empty id": lambda: c.upsert("", np.ones(16)),
        "1 MB id": lambda: c.upsert("x" * 1_000_000, np.ones(16)),
        "id with newline and NUL": lambda: c.upsert("a\nb\x00c", np.ones(16)),
        "metadata nested 200 levels": lambda: c.upsert("x7", np.ones(16), _nest(200)),
        "metadata non-JSON value (set)": lambda: c.upsert("x8", np.ones(16), {"tags": {1, 2}}),
        "search k = 10**7": lambda: len(c.search(q, k=10**7).hits),
        "search k = 0": lambda: len(c.search(q, k=0).hits),
        "search k = -5": lambda: len(c.search(q, k=-5).hits),
        "search query all zeros": lambda: len(c.search(np.zeros(16), k=5).hits),
        "search query wrong dim": lambda: len(c.search(np.ones(15), k=5).hits),
    }
    out = {}
    for name, fn in cases.items():
        try:
            r = fn()
            out[name] = f"accepted ({r})" if r is not None else "accepted"
        except Exception as e:  # noqa: BLE001
            out[name] = f"rejected: {type(e).__name__}: {str(e)[:70]}"
    db.close()
    return out


def _nest(n):
    d = {}
    cur = d
    for _ in range(n):
        cur["x"] = {}
        cur = cur["x"]
    return d


if __name__ == "__main__":
    for mode in ("plain", "txn_after_read", "txn_before_read", "txn_get"):
        final, expected, conflicts = c1(mode)
        print(
            f"C1 {mode:16s}: final count {final} of {expected} increments ({expected - final} lost), {conflicts} conflicts retried"
        )
    torn, checks = c2()
    print(f"C2 atomicity: {torn} torn reads in {checks} snapshot reads")
    print(f"C3 lost delete: {c3()}")
    print(f"C5 atomicity with one bad write: {c5()}")
    same, r1, r2 = c4()
    print(
        f"C4 snapshot vs vacuum: snapshot answer unchanged={same}; reclaimed {r1} while open, {r2} after close"
    )
    for stage, files in e1().items():
        print(f"E1 {stage:22s}: erased bytes found in {files if files else 'no files'}")
    for k, v in a1().items():
        print(f"A1 {k:38s} -> {v}")
