"""Stage 1: filtered queries through ``Collection.search`` (planner, payload index, acorn).

Where ``filtered_search.py`` measures the graph in isolation, this measures what a
caller sees: ms per query, recall against exact filtered ground truth, and the plan
the planner chose.

    python benchmarks/filtered_e2e.py --data sift-128-euclidean.hdf5 --n 20000 --out benchmarks/filtered-e2e-n20000.json
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np

K = 10
CASES = (
    ("none", None),
    ("half = 0 (s=0.5, equality)", {"half": 0}),
    ("bucket < 50 (s=0.5, range)", {"bucket": {"$lt": 50}}),
    ("bucket < 10 (s=0.1, range)", {"bucket": {"$lt": 10}}),
    ("bucket < 2 (s=0.02, range)", {"bucket": {"$lt": 2}}),
    ("bucket = 3 (s=0.01, equality)", {"bucket": 3}),
    ("bucket = 3 and half = 0 (s=0.005)", {"bucket": 3, "half": 0}),
    # \$or cannot be narrowed by an index, so this is where the acorn walk earns its keep
    (
        "bucket < 5 or > 97 (s=0.07, $or)",
        {"$or": [{"bucket": {"$lt": 5}}, {"bucket": {"$gt": 97}}]},
    ),
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, default=20_000)
    ap.add_argument("--queries", type=int, default=100)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    import h5py

    from annex import Database
    from annex.config import HNSWConfig

    with h5py.File(args.data) as f:
        data = np.asarray(f["train"][: args.n], dtype=np.float32)
        qs = np.asarray(f["test"][: args.queries], dtype=np.float32)
    n = len(data)
    bucket = np.random.default_rng(0).integers(0, 100, n)
    meta = [{"bucket": int(bucket[i]), "half": i % 2} for i in range(n)]

    db = Database(tempfile.mkdtemp())
    col = db.create_collection(
        "c",
        dim=data.shape[1],
        metric="l2",
        hnsw=HNSWConfig(m=16, ef_construction=100),
        enable_text_index=False,
    )
    t0 = time.perf_counter()
    col.upsert_many({"id": str(i), "vector": data[i], "metadata": meta[i]} for i in range(n))
    ingest = time.perf_counter() - t0
    print(f"ingest {ingest:.1f}s", flush=True)

    rows = []
    for name, flt in CASES:
        mask = np.ones(n, dtype=bool)
        if flt is not None:
            mask = np.array([_match(flt, m) for m in meta])
        ids = np.flatnonzero(mask)
        lat, rec, plan = [], [], {}
        for q in qs:
            t = time.perf_counter()
            res = col.search(q, k=K, filter=flt, ef=64)
            lat.append((time.perf_counter() - t) * 1000.0)
            plan = res.plan
            top = ids[np.argsort(((data[ids] - q) ** 2).sum(1))[:K]]
            rec.append(len({int(h.id) for h in res.hits} & set(top.tolist())) / max(1, len(top)))
        lat.sort()
        row = {
            "case": name,
            "true_selectivity": round(float(mask.mean()), 4),
            "ms_per_query": round(sum(lat) / len(lat), 2),
            "p99_ms": round(lat[int(len(lat) * 0.99)], 2),
            "qps": round(1000.0 * len(lat) / sum(lat), 1),
            "recall": round(float(np.mean(rec)), 4),
            "strategy": plan.get("strategy"),
            "filter_mode": plan.get("filter_mode"),
            "estimated_selectivity": plan.get("selectivity"),
        }
        rows.append(row)
        print(
            f"{name:36s} {row['ms_per_query']:8.2f} ms  {row['qps']:8.1f} q/s  recall={row['recall']:.3f}  "
            f"{row['strategy']}/{row['filter_mode']}  est_s={row['estimated_selectivity']}",
            flush=True,
        )
    if args.out:
        args.out.write_text(
            json.dumps(
                {"n": n, "queries": len(qs), "k": K, "ingest_s": round(ingest, 1), "rows": rows},
                indent=2,
            )
            + "\n"
        )
    return 0


def _match(flt: dict, m: dict) -> bool:
    if "$or" in flt:
        return any(_match(sub, m) for sub in flt["$or"])
    for key, cond in flt.items():
        v = m[key]
        if isinstance(cond, dict):
            if "$lt" in cond and not v < cond["$lt"]:
                return False
            if "$gt" in cond and not v > cond["$gt"]:
                return False
        elif v != cond:
            return False
    return True


if __name__ == "__main__":
    raise SystemExit(main())
