"""Flat versus hierarchical graph on real embeddings (research plan step 2; 'Down with the Hierarchy', arXiv 2412.01940).

bge-small 384-d cosine, 20,000 rows indexed, 200 held-out queries. The flat graph puts every node on layer 0 (a level
multiplier so small the drawn level is always 0); everything else is identical (M, ef_construction, seed, insertion order).
Reports build time, recall@10 against the certified exact answer, distance evaluations and time per query at four ef.
argv[1]: work directory; argv[2]: output JSON.
"""

import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from annex import Database
from annex.config import HNSWConfig
from annex.recall import recall_report

raw = np.fromfile("/home/datan/s5-data/bge20k.f32", dtype=np.float32).reshape(-1, 384)
rows, queries = raw[:20000], raw[20000:20200]
EFS = (16, 32, 64, 128)
ROUNDS = 7


def build(db, name, level_multiplier):
    cfg = HNSWConfig(level_multiplier=level_multiplier)
    col = db.create_collection(name, dim=384, index="hnsw", metric="cosine", hnsw=cfg)
    t = time.perf_counter()
    col.upsert_many({"id": f"r{i}", "vector": rows[i]} for i in range(len(rows)))
    return col, time.perf_counter() - t


def run(col, ef):
    idx = col._index
    c0 = idx.stats()["distance_calls"]
    t = time.perf_counter()
    for q in queries:
        col.search(q, k=10, ef=ef, explain=False)
    took = time.perf_counter() - t
    return took / len(queries) * 1e6, (idx.stats()["distance_calls"] - c0) / len(queries)


def main():
    out = {}
    with tempfile.TemporaryDirectory(dir=sys.argv[1]) as d, Database(Path(d)) as db:
        cols = {}
        for name, lm in (("hier", None), ("flat", 1e-9)):
            cols[name], secs = build(db, name, lm)
            levels = cols[name]._index.stats()
            print(
                f"{name}: build {secs:.1f}s, stats { ({k: levels[k] for k in levels if k != 'distance_calls'}) }",
                flush=True,
            )
            out[name] = {"build_s": secs}
        for ef in EFS:
            rec = {
                n: recall_report(c, queries, k=10, ef=ef, seed=1)["recall"] for n, c in cols.items()
            }
            times = {"hier": [], "flat": []}
            calls = {}
            for r in range(ROUNDS):
                order = ("hier", "flat") if r % 2 == 0 else ("flat", "hier")
                for n in order:
                    us, dc = run(cols[n], ef)
                    times[n].append(us)
                    calls[n] = dc
            for n in ("hier", "flat"):
                out[n][ef] = {
                    "recall": rec[n]["mean"],
                    "lo": rec[n]["interval"]["lo"],
                    "hi": rec[n]["interval"]["hi"],
                    "us_median": statistics.median(times[n]),
                    "us_all": times[n],
                    "dist_calls": calls[n],
                }
            h, f = out["hier"][ef], out["flat"][ef]
            print(
                f"ef {ef:3d}  recall hier {h['recall']:.4f} flat {f['recall']:.4f} | us/query hier {h['us_median']:.1f} "
                f"flat {f['us_median']:.1f} (flat/hier {f['us_median'] / h['us_median']:.3f}) | dist calls hier {h['dist_calls']:.0f} "
                f"flat {f['dist_calls']:.0f}",
                flush=True,
            )
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
