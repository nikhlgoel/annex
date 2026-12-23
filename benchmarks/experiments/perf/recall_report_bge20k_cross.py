import json

import numpy as np

from annex import Database

raw = np.fromfile("/home/datan/s5-data/bge20k.f32", dtype=np.float32).reshape(-1, 384)
rows, queries = raw[:20000].astype(np.float64), raw[20000:20200].astype(np.float64)
with open("/home/datan/annex/benchmarks/experiments/perf/recall-bge20k-ef16.json") as fh:
    rep = json.load(fh)
rn = rows / np.linalg.norm(rows, axis=1, keepdims=True)
truth = []
for q in queries:
    s = rn @ (q / np.linalg.norm(q))
    truth.append({f"r{i}" for i in np.argsort(-s, kind="stable")[:10]})
with Database("/home/datan/recall-real/db") as db:
    col = db.open_collection("bge")
    approx = [
        {h.id for h in col.search(q.astype(np.float32), k=10, ef=16, explain=False).hits}
        for q in queries
    ]
found = [len(t & a) for t, a in zip(truth, approx, strict=True)]
print(
    "report found == independent numpy oracle:",
    found == rep["per_query"]["found"],
    "| sum",
    sum(found),
    "of",
    10 * len(found),
    "->",
    sum(found) / (10 * len(found)),
    "report mean",
    rep["recall"]["mean"],
)
