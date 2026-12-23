"""R68: replay the churn of R67 (seed 11, 20 cycles of 1,000 rows), then repair the graph it damaged.

Prints coverage, the certificate scope digest and recall@10 (ef 64, 200 held-out queries) before and after
`repair_graph`, and times the call on the damaged and on the already-repaired graph. argv[1] work dir, argv[2] json.
"""

import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from annex import Database
from annex.coverage import graph_coverage, repair_graph
from annex.recall import recall_report

raw = np.fromfile("/home/datan/s5-data/bge20k.f32", dtype=np.float32).reshape(-1, 384)
rows, queries = raw[:20000], raw[20000:20200]


def state(col, label):
    cov = graph_coverage(col)
    rec = recall_report(col, queries, k=10, ef=64, seed=1)["recall"]
    row = {
        "label": label,
        "rows": cov["rows"],
        "reachable": cov["reachable"],
        "unreachable": cov["unreachable"],
        "scope_digest": cov["scope_digest"],
        "recall": rec["mean"],
        "lo": rec["interval"]["lo"],
        "hi": rec["interval"]["hi"],
    }
    print(label, row, flush=True)
    return row


def main():
    out = {}
    rng = np.random.RandomState(11)
    with tempfile.TemporaryDirectory(dir=sys.argv[1]) as d, Database(Path(d)) as db:
        col = db.create_collection("c", dim=384, index="hnsw", metric="cosine")
        col.upsert_many({"id": f"r{i}", "vector": rows[i]} for i in range(len(rows)))
        for _ in range(20):
            ids = [f"r{i}" for i in rng.choice(20000, 1000, replace=False)]
            col.erase_many(ids)
            col.upsert_many({"id": i, "vector": rows[int(i[1:])]} for i in ids)
        out["before"] = state(col, "before")
        for name in ("repair_damaged", "repair_clean"):
            t = time.perf_counter()
            report = repair_graph(col)
            out[name] = {"seconds": time.perf_counter() - t, **report}
            print(name, out[name], flush=True)
        out["after"] = state(col, "after")
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
