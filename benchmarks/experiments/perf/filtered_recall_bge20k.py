"""Filtered-search recall by selectivity on real embeddings (research plan: ACORN, JAG; graph-reader finding 4).

bge-small 20,000 x 384 cosine, 200 held-out queries, k = 10. Two integer attributes per row, both in [0, 1000):
`s` is independent of the vectors (a shuffled rank); `p` is the percentile rank of the row's projection on the first
principal direction of the data (so a filter `p < N` selects a region of the space: for queries inside it the filter
agrees with similarity, for queries far from it the filter fights similarity). The filter `{"s": {"$lt": N}}` keeps
about N/1000 of the rows. Recall is the signed report of R62 against the certified exact answer under the same filter;
the plan chosen per query is read from the result. argv[1]: work dir, argv[2]: output JSON.
"""

import json
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np

from annex import Database
from annex.recall import recall_report

raw = np.fromfile("/home/datan/s5-data/bge20k.f32", dtype=np.float32).reshape(-1, 384)
rows, queries = raw[:20000], raw[20000:20200]
rng = np.random.RandomState(5)
s_attr = rng.permutation(20000) * 1000 // 20000
centred = rows - rows.mean(axis=0)
direction = np.linalg.svd(centred[:4000], full_matrices=False)[2][0]
order = np.argsort(np.argsort(centred @ direction))
p_attr = order * 1000 // 20000
SEL = (500, 200, 100, 50, 20, 10, 1)  # of 1000


def main():
    out = []
    with tempfile.TemporaryDirectory(dir=sys.argv[1]) as d, Database(Path(d)) as db:
        col = db.create_collection("c", dim=384, index="hnsw", metric="cosine")
        col.upsert_many(
            {
                "id": f"r{i}",
                "vector": rows[i],
                "metadata": {"s": int(s_attr[i]), "p": int(p_attr[i])},
            }
            for i in range(len(rows))
        )
        for attr in ("s", "p"):
            for n in SEL:
                flt = {attr: {"$lt": n}}
                for ef in (64, 128):
                    plans = Counter()
                    t = time.perf_counter()
                    for q in queries:
                        r = col.search(q, k=10, ef=ef, filter=flt, explain=True)
                        pl = r.plan
                        plans[f"{pl['strategy']}/{pl.get('filter_mode', '-')}"] += 1
                    us = (time.perf_counter() - t) / len(queries) * 1e6
                    rep = recall_report(col, queries, k=10, ef=ef, filter=flt, seed=1)
                    rc = rep["recall"]
                    row = {
                        "attr": attr,
                        "selectivity": n / 1000,
                        "ef": ef,
                        "recall": rc["mean"],
                        "lo": rc["interval"]["lo"],
                        "hi": rc["interval"]["hi"],
                        "worst": rc["worst_query"],
                        "full": rc["queries_with_full_recall"],
                        "us_per_query": us,
                        "plans": dict(plans),
                        "rows_matching": int(rep["scope"]["rows"]),
                    }
                    out.append(row)
                    print(
                        f"{attr} sel {n / 1000:5.3f} ef {ef:3d} matching {row['rows_matching']:6d} recall {rc['mean']:.4f} "
                        f"[{rc['interval']['lo']:.4f},{rc['interval']['hi']:.4f}] worst {rc['worst_query']:.1f} "
                        f"{us:8.1f} us  {dict(plans)}",
                        flush=True,
                    )
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
