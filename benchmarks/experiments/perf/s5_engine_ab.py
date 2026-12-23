"""The S5 codes measured through the engine (L43, L47): the same collection with them off and on, alternating.

Both collections are built in one process from the same rows, so the graphs are identical; every answer is compared
(id and score) before anything is timed. Needs a kernel built with the ``s5`` feature. Usage:

    PYTHONPATH=<s5 wheel dir> taskset -c 3 python benchmarks/experiments/perf/s5_engine_ab.py <bge20k.f32> <out.json>
"""

import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from annex import Database

ROUNDS, QUERIES, EFS = 11, 200, (32, 64, 128)


def bge():
    raw = np.fromfile(sys.argv[1], dtype=np.float32).reshape(-1, 384)
    return raw[:20000], raw[20000 : 20000 + QUERIES], "cosine"


def clustered():
    rng = np.random.default_rng(7)
    centres = rng.normal(size=(64, 128))
    pts = centres[rng.integers(0, 64, 20000 + QUERIES)] + 0.35 * rng.normal(
        size=(20000 + QUERIES, 128)
    )
    pts = pts.astype(np.float32)
    return pts[:20000], pts[20000:], "l2"


def one_at_a_time(col, queries, ef):
    return [[(h.id, h.score) for h in col.search(q, k=10, ef=ef, explain=False)] for q in queries]


def batched(col, queries, ef):
    res = col.search_many(queries, k=10, ef=ef)
    return [list(zip(i, s, strict=True)) for i, s in zip(res.ids, res.scores, strict=True)]


def timed(fn, col, queries, ef):
    start = time.perf_counter()
    fn(col, queries, ef)
    return (time.perf_counter() - start) / len(queries) * 1e6


def measure(name, rows, queries, metric, work):
    cols, out = {}, []
    with Database(Path(work) / f"{name}-off") as off, Database(Path(work) / f"{name}-on") as on:
        for label, db, flag in (("off", off, "0"), ("on", on, "1")):
            os.environ["ANNEX_S5"] = flag
            col = db.create_collection("c", dim=rows.shape[1], metric=metric, index="hnsw")
            col.upsert_many({"id": f"r{i}", "vector": v} for i, v in enumerate(rows))
            assert col._index.stats()["traversal_codes"] is (flag == "1")
            cols[label] = col
        for ef in EFS:
            for mode, fn in (("search", one_at_a_time), ("search_many", batched)):
                assert fn(cols["on"], queries, ef) == fn(cols["off"], queries, ef), (name, ef, mode)
                before = cols["on"]._index.stats()
                fn(cols["on"], queries, ef)
                after = cols["on"]._index.stats()
                calls = after["distance_calls"] - before["distance_calls"]
                skipped = after["codes_skipped"] - before["codes_skipped"]
                times = {"off": [], "on": []}
                for r in range(ROUNDS):
                    for label in ("off", "on") if r % 2 == 0 else ("on", "off"):
                        times[label].append(timed(fn, cols[label], queries, ef))
                ratios = [a / b for a, b in zip(times["off"], times["on"], strict=True)]
                row = {
                    "data": name,
                    "ef": ef,
                    "mode": mode,
                    "off_us": round(statistics.median(times["off"]), 1),
                    "on_us": round(statistics.median(times["on"]), 1),
                    "paired_speedup": round(statistics.median(ratios), 3),
                    "evaluations_per_query": round(calls / len(queries)),
                    "skipped_share": round(skipped / calls, 3),
                    "ratio_range": [round(min(ratios), 3), round(max(ratios), 3)],
                }
                print(json.dumps(row), flush=True)
                out.append(row)
    return out


def main():
    results = []
    with tempfile.TemporaryDirectory() as work:
        for name, data in (("bge-small-20k-384-cosine", bge), ("clustered-20k-128-l2", clustered)):
            results += measure(name, *data(), work)
    Path(sys.argv[2]).write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
