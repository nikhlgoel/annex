"""What does the real planner choose, and what would each strategy cost? (the engine, end to end)

For each collection size and filter selectivity: p50 latency of a search with the strategy forced to the exact
scan, forced to the graph, and left to the planner (which strategy it picked)."""

import statistics
import tempfile
import time

import numpy as np

from annex import Database, kernel
from annex.bench.datasets import clustered_dataset, query_set

dim, nq, K = 128, 150, 10
print(
    f"kernel: {kernel.info()['backend']} native_graph={kernel.HAS_NATIVE_GRAPH} | dim={dim} k={K} queries={nq}, cosine, one thread"
)
FILTERS = {"none": None, "50%": {"g": {"$lt": 50}}, "10%": {"g": {"$lt": 10}}, "1%": {"g": 5}}


def p50(coll, qs, f):
    lat = []
    plan = None
    for q in qs:
        t = time.perf_counter()
        r = coll.search(q, k=K, filter=f)
        lat.append(time.perf_counter() - t)
        plan = r.plan
    return statistics.median(lat) * 1e3, plan


print(
    f"{'n':>6} {'filter':>6} | {'exact ms':>9} {'graph ms':>9} | {'planner picks':>14} {'ms':>7} | verdict"
)
for n in (1000, 2000, 4000, 8000, 16000):
    data = clustered_dataset(n, dim, seed=0)
    qs = list(query_set(data, nq, seed=1))
    with tempfile.TemporaryDirectory() as tmp, Database(tmp) as db:
        coll = db.create_collection("c", dim=dim, index="hnsw", metric="cosine")
        coll.upsert_many(
            {"id": f"d{i}", "vector": v, "metadata": {"g": i % 100}} for i, v in enumerate(data)
        )
        defaults = (coll.planner.small_collection_threshold, coll.planner.scan_speedup)
        for name, f in FILTERS.items():
            coll.planner.small_collection_threshold, coll.planner.scan_speedup = (
                10**9,
                defaults[1],
            )  # force exact
            t_exact, _ = p50(coll, qs, f)
            coll.planner.small_collection_threshold, coll.planner.scan_speedup = (
                0,
                0.001,
            )  # force the graph
            t_graph, _ = p50(coll, qs, f)
            coll.planner.small_collection_threshold, coll.planner.scan_speedup = (
                defaults  # the planner decides
            )
            t_plan, plan = p50(coll, qs, f)
            picked = plan["strategy"]
            best = "exact_scan" if t_exact <= t_graph else "ann_graph"
            ratio = max(t_exact, t_graph) / min(t_exact, t_graph)
            ok = (
                "ok"
                if (picked == best or ratio < 1.15)
                else f"WRONG: {best} is {ratio:.1f}x faster"
            )
            print(
                f"{n:6d} {name:>6} | {t_exact:9.3f} {t_graph:9.3f} | {picked:>14} {t_plan:7.3f} | {ok}",
                flush=True,
            )
