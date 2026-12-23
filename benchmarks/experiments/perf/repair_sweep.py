"""The small orphaning cases of L53, repaired with `repair_graph`: fresh builds and after-erase."""

import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from annex import Database
from annex.config import HNSWConfig
from annex.coverage import repair_graph

SHAPES = (
    (12, 2, 1, 2),
    (24, 2, 2, 2),
    (40, 2, 3, 3),
    (60, 3, 4, 4),
    (120, 4, 8, 4),
    (200, 4, 10, 8),
)
SEEDS = 150


def main():
    tally = Counter()
    for n, m, k_erase, dim in SHAPES:
        for seed in range(SEEDS):
            rng = np.random.default_rng(seed)
            rows = rng.normal(size=(n, dim)).astype(np.float32)
            with tempfile.TemporaryDirectory(dir="/home/datan/flat-work") as d, Database(d) as db:
                col = db.create_collection(
                    "c",
                    dim,
                    index="hnsw",
                    metric="l2",
                    hnsw=HNSWConfig(m=m, ef_construction=16, seed=2),
                )
                col.upsert_many({"id": f"d{i}", "vector": rows[i]} for i in range(n))
                for stage in ("fresh", "erased"):
                    if stage == "erased":
                        col.erase_many([f"d{i}" for i in rng.choice(n, k_erase, replace=False)])
                    r = repair_graph(col)
                    tally[f"{stage}: graphs"] += 1
                    if r["unreachable_before"]:
                        tally[f"{stage}: orphaned"] += 1
                        outcome = "NOT fixed" if r["remaining"] else "fixed in " + str(r["rounds"])
                        tally[stage + ": " + outcome] += 1
    print(json.dumps(dict(sorted(tally.items())), indent=1))
    Path(sys.argv[1]).write_text(
        json.dumps({"shapes_n_m_erase_dim": SHAPES, "seeds": SEEDS, "tally": tally}, indent=1)
    )


main()
