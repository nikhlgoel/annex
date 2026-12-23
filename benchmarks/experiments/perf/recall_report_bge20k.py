"""Recall report on real embeddings: bge-small 384-d cosine, 20,000 rows indexed, 200 held-out queries.
Writes one JSON report per ef into the output directory (given as argv[1]) and prints a one-line summary each."""

import json
import sys
import time
from pathlib import Path

import numpy as np

from annex import Database
from annex.recall import recall_report, verify_recall_report

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
raw = np.fromfile("/home/datan/s5-data/bge20k.f32", dtype=np.float32).reshape(-1, 384)
rows, queries = raw[:20000], raw[20000:20200]
assert len(queries) == 200
work = Path(sys.argv[2])
with Database(work) as db:
    col = db.create_collection("bge", dim=384, index="hnsw", metric="cosine")
    t = time.time()
    col.upsert_many({"id": f"r{i}", "vector": rows[i]} for i in range(len(rows)))
    print(f"loaded {len(rows)} rows in {time.time() - t:.1f}s", flush=True)
    for ef in (16, 32, 64, 128):
        t = time.time()
        rep = recall_report(col, queries, k=10, ef=ef, seed=1)
        took = time.time() - t
        ok = verify_recall_report(rep, col=col, vectors=queries)
        r = rep["recall"]
        iv = r["interval"]
        print(
            f"ef {ef:3d}: recall {r['mean']:.4f} [{iv['lo']:.4f}, {iv['hi']:.4f}] "
            f"worst query {r['worst_query']:.1f}, full-recall queries {r['queries_with_full_recall']}/200, "
            f"{took:.1f}s, verify ok={ok['ok']}",
            flush=True,
        )
        (out / f"recall-bge20k-ef{ef}.json").write_text(json.dumps(rep, indent=1))
