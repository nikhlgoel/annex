"""Engine-level latency of ``Collection`` operations, with a result digest per case.

The digest is a sha256 over everything a caller can observe except ``took_ms`` (ids, score
bits, versions, metadata, ``candidates_scanned`` and the plan), so a speed-up that changes an
answer shows up as a mismatch between two runs::

    python benchmarks/experiments/perf/engine_bench.py --out benchmarks/experiments/perf/engine-bench-before.json
    python benchmarks/experiments/perf/engine_bench.py --out benchmarks/experiments/perf/engine-bench-after.json
    python benchmarks/experiments/perf/engine_bench.py --compare engine-bench-before.json engine-bench-after.json

``--compare`` exits 1 when any digest differs.  Scores are canonical float64 values, so the same
workload must give the same digest whether or not the native kernel is installed; that is how the
two backends are compared (the extension is picked up from ``PYTHONPATH``)::

    python .../engine_bench.py --out .../engine-bench-canonical-numpy.json
    PYTHONPATH=<dir with annex_kernel> python .../engine_bench.py --out .../engine-bench-canonical-native.json
    python .../engine_bench.py --compare .../engine-bench-canonical-numpy.json .../engine-bench-canonical-native.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

QUERIES = 200
WARMUP = 20
REPEATS = 5
VOCAB = 2000

FILTER_EQ = {"g": 3}
FILTER_RANGE = {"p": {"$lt": 2000}}
#: the payload index cannot narrow an $or, so every version meets the predicate
FILTER_OR = {"$or": [{"g": 3}, {"p": {"$lt": 100}}]}
TEXT = "w5 w17 w99"


def _digest(results) -> str:
    h = hashlib.sha256()
    for res in results:
        for hit in res.hits:
            h.update(f"{hit.id}|{float(hit.score).hex()}|{hit.version}|".encode())
            h.update(json.dumps(hit.metadata, sort_keys=True).encode())
        h.update(f"#{res.candidates_scanned}#".encode())
        h.update(json.dumps(res.plan, sort_keys=True, default=str).encode())
        h.update(b"\n")
    return h.hexdigest()


def _measure(fn, n: int = QUERIES) -> dict:
    """``fn(i)`` runs query ``i``; returns timing stats and the digest of the first pass."""
    for i in range(WARMUP):
        fn(i % n)
    medians, p99s, results = [], [], None
    for rep in range(REPEATS):
        times, out = [], []
        for i in range(n):
            t0 = time.perf_counter_ns()
            r = fn(i)
            times.append(time.perf_counter_ns() - t0)
            if rep == 0:
                out.append(r)
        if rep == 0:
            results = out
        times.sort()
        medians.append(times[len(times) // 2] / 1e3)
        p99s.append(times[int(len(times) * 0.99) - 1] / 1e3)
    return {
        "median_us": round(statistics.median(medians), 1),
        "p99_us": round(statistics.median(p99s), 1),
        "digest": _digest(results)
        if results and hasattr(results[0], "hits")
        else _digest_get(results),
    }


def _digest_get(results) -> str:
    h = hashlib.sha256()
    for hit in results:
        h.update(
            f"{hit.id}|{hit.version}|{json.dumps(hit.metadata, sort_keys=True)}|{hit.text}".encode()
        )
    return h.hexdigest()


def build(kind: str, n: int, d: int, metric: str, seed: int):
    from annex import Database

    rng = np.random.default_rng(seed)
    vecs = rng.normal(size=(n, d)).astype(np.float32)
    words = [f"w{i}" for i in range(VOCAB)]
    texts = [" ".join(words[j] for j in rng.integers(0, VOCAB, 12)) for _ in range(n)]
    db = Database(tempfile.mkdtemp(prefix="annex-bench-"))
    col = db.create_collection("c", dim=d, metric=metric, index=kind)
    t0 = time.perf_counter()
    step = 1000
    for lo in range(0, n, step):
        col.upsert_many(
            {
                "id": f"d{i}",
                "vector": vecs[i],
                "metadata": {"g": i % 10, "p": float(i)},
                "text": texts[i],
            }
            for i in range(lo, min(n, lo + step))
        )
    print(f"  [{kind}] ingest {n} docs: {time.perf_counter() - t0:.1f}s", file=sys.stderr)
    queries = rng.normal(size=(QUERIES, d)).astype(np.float32)
    return db, col, vecs, queries, rng


def run_kind(kind: str, n: int, d: int, metric: str, seed: int) -> dict:
    db, col, _vecs, queries, rng = build(kind, n, d, metric, seed)
    cases: dict[str, dict] = {}

    def vec(i, **kw):
        return col.search(queries[i], k=10, **kw)

    cases["vector"] = _measure(lambda i: vec(i))
    cases["filter g==3"] = _measure(lambda i: vec(i, filter=FILTER_EQ))
    cases["range p<2000"] = _measure(lambda i: vec(i, filter=FILTER_RANGE))
    cases["filter $or (unindexed)"] = _measure(lambda i: vec(i, filter=FILTER_OR))
    cases["hybrid"] = _measure(lambda i: vec(i, text=TEXT))
    cases["lexical"] = _measure(lambda i: col.search(text=TEXT, k=10))
    ids = [f"d{j}" for j in rng.integers(0, n, QUERIES)]
    cases["get"] = _measure(lambda i: col.get(ids[i]))

    # an old snapshot must keep answering while newer versions pile up behind it
    snap = col.snapshot()
    for j in rng.integers(0, n, 2000):
        col.upsert(
            f"d{j}", rng.normal(size=d).astype(np.float32), {"g": int(j) % 10, "p": float(j)}
        )
    for j in rng.choice(n, 500, replace=False):
        col.delete(f"d{j}")
    cases["vector @old snapshot"] = _measure(lambda i: vec(i, snapshot=snap))
    snap.close()

    live = [f"d{j}" for j in range(n) if f"d{j}" in col]
    for doc in live[::2]:
        col.delete(doc)  # half of what is left; not vacuumed
    cases["vector, 50% deleted"] = _measure(lambda i: vec(i))
    db.close()
    return cases


def compare(a_path: str, b_path: str, partial: bool = False) -> int:
    a, b = json.loads(Path(a_path).read_text()), json.loads(Path(b_path).read_text())
    bad = 0
    for label, doc in (("A", a), ("B", b)):
        info = doc.get("kernel")
        if info:
            print(
                f"{label}: backend {info['backend']} (isa {info['isa']}), {' '.join(doc['label'])}"
            )
    print(f"{'index':<6}{'case':<26}{'A us':>11}{'B us':>11}{'A/B':>9}  digest")
    for kind in a["cases"]:
        if partial and kind not in b["cases"]:
            continue
        for name, ca in a["cases"][kind].items():
            cb = b["cases"].get(kind, {}).get(name)
            if cb is None:
                print(f"{kind:<6}{name:<26}  missing in {b_path}")
                bad += 1
                continue
            same = ca["digest"] == cb["digest"]
            bad += not same
            print(
                f"{kind:<6}{name:<26}{ca['median_us']:>11.1f}{cb['median_us']:>11.1f}"
                f"{ca['median_us'] / cb['median_us']:>8.2f}x  {'same' if same else 'MISMATCH'}"
            )
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20_000)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--hnsw-n", type=int, default=6_000)
    ap.add_argument("--metric", default="l2")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--kinds", default="flat,hnsw")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--compare", nargs=2, metavar=("BEFORE", "AFTER"))
    ap.add_argument(
        "--partial", action="store_true", help="with --compare: ignore index kinds missing in AFTER"
    )
    args = ap.parse_args()
    if args.compare:
        return compare(*args.compare, partial=args.partial)

    cases = {}
    for kind in args.kinds.split(","):
        cases[kind] = run_kind(
            kind, args.n if kind == "flat" else args.hnsw_n, args.d, args.metric, args.seed
        )
    from annex import kernel

    info = kernel.info()
    doc = {
        "label": sys.argv[1:],
        "kernel": {key: info[key] for key in ("backend", "native_version", "isa")},
        "cases": cases,
    }
    text = json.dumps(doc, indent=2)
    if args.out:
        args.out.write_text(text + "\n")
    for kind, cs in cases.items():
        for name, c in cs.items():
            print(f"{kind:<5}{name:<26}{c['median_us']:>10.1f} us  p99 {c['p99_us']:>10.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
