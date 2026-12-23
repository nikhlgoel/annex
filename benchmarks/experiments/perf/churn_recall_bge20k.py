"""Recall under erase-and-reinsert churn (graph reader finding 1: FreshDiskANN Fig. 3, SPatch, IP-DiskANN).

bge-small 20,000 x 384 cosine, native graph. Each cycle erases a random 5% of the rows with `erase_many` (the engine's
real erasure: the nodes leave the graph) and writes the same rows back; the vectors are identical, so the exact answers
never change and any fall in recall is the graph's. Per cycle: signed recall@10 at ef 64 (200 held-out queries, certified
exact truth), the graph coverage (rows reachable from the entry point), the average layer-0 degree and distance calls
per query. argv[1] work dir, argv[2] output json, argv[3] cycles (default 20).
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

from annex import Database
from annex.coverage import graph_coverage
from annex.recall import recall_report

raw = np.fromfile("/home/datan/s5-data/bge20k.f32", dtype=np.float32).reshape(-1, 384)
rows, queries = raw[:20000], raw[20000:20200]
cycles = int(sys.argv[3]) if len(sys.argv) > 3 else 20


def measure(col, cycle, out):
    idx = col._index
    c0 = idx.stats()["distance_calls"]
    for q in queries:
        col.search(q, k=10, ef=64, explain=False)
    calls = (idx.stats()["distance_calls"] - c0) / len(queries)
    rep = recall_report(col, queries, k=10, ef=64, seed=1)
    cov = graph_coverage(col)
    st = idx.stats()
    rc = rep["recall"]
    row = {
        "cycle": cycle,
        "recall": rc["mean"],
        "lo": rc["interval"]["lo"],
        "hi": rc["interval"]["hi"],
        "worst": rc["worst_query"],
        "full": rc["queries_with_full_recall"],
        "dist_calls": calls,
        "avg_degree_l0": st.get("avg_degree_l0"),
        "rows": cov["rows"],
        "reachable": cov["reachable"],
        "missing": len(cov["missing"]),
        "unreachable": cov["unreachable"]
        if isinstance(cov["unreachable"], int)
        else len(cov["unreachable"]),
    }
    out.append(row)
    print(
        f"cycle {cycle:2d} recall {row['recall']:.4f} [{row['lo']:.4f},{row['hi']:.4f}] full {row['full']}/200 "
        f"dist calls {calls:.0f} degree {row['avg_degree_l0']} reachable {row['reachable']}/{row['rows']}",
        flush=True,
    )


def main():
    out = []
    rng = np.random.RandomState(11)
    with tempfile.TemporaryDirectory(dir=sys.argv[1]) as d, Database(Path(d)) as db:
        col = db.create_collection("c", dim=384, index="hnsw", metric="cosine")
        col.upsert_many({"id": f"r{i}", "vector": rows[i]} for i in range(len(rows)))
        measure(col, 0, out)
        for c in range(1, cycles + 1):
            ids = [f"r{i}" for i in rng.choice(20000, 1000, replace=False)]
            col.erase_many(ids)
            col.upsert_many({"id": i, "vector": rows[int(i[1:])]} for i in ids)
            measure(col, c, out)
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
