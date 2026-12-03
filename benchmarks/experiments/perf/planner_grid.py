"""The planner's data: for a grid of collection sizes and filter selectivities, the p50 latency of a search with the strategy
forced to the exact scan and forced to the graph, plus what the planner estimated for each. One JSON line per point.

    python benchmarks/experiments/perf/planner_grid.py > planner-grid.jsonl

`planner_fit.py` reads the file and compares the planner's decisions, and a refit of its constants, with it."""

import json
import statistics
import sys
import tempfile
import time

from annex import Database, kernel
from annex.bench.datasets import clustered_dataset, query_set

dim, nq, K = 128, 120, 10
SIZES = (500, 1000, 2000, 4000, 8000, 16000)
FILTERS = {
    "none": None,
    "50%": {"g": {"$lt": 50}},
    "25%": {"g": {"$lt": 25}},
    "10%": {"g": {"$lt": 10}},
    "5%": {"g": {"$lt": 5}},
    "2%": {"g": {"$lt": 2}},
    "1%": {"g": 5},
}
SEED = 0
if "--holdout" in sys.argv:
    # sizes and selectivities the fit did not see, on a different draw of the data
    SIZES = (750, 1500, 3000, 6000, 12000)
    FILTERS = {
        "none": None,
        "70%": {"g": {"$lt": 70}},
        "40%": {"g": {"$lt": 40}},
        "15%": {"g": {"$lt": 15}},
        "7%": {"g": {"$lt": 7}},
        "3%": {"g": {"$lt": 3}},
        "0.5%": {"$and": [{"g": 5}, {"h": 1}]},
    }
    SEED = 1
print(
    json.dumps(
        {
            "kernel": kernel.info()["backend"],
            "native_graph": kernel.HAS_NATIVE_GRAPH,
            "dim": dim,
            "k": K,
            "queries": nq,
        }
    ),
    flush=True,
)


def p50(coll, qs, f):
    lat = []
    plan = {}
    for q in qs:
        t = time.perf_counter()
        r = coll.search(q, k=K, filter=f)
        lat.append(time.perf_counter() - t)
        plan = r.plan
    return statistics.median(lat) * 1e3, plan


for n in SIZES:
    data = clustered_dataset(n, dim, seed=SEED)
    qs = list(query_set(data, nq, seed=SEED + 1))
    with tempfile.TemporaryDirectory() as tmp, Database(tmp) as db:
        coll = db.create_collection("c", dim=dim, index="hnsw", metric="cosine")
        coll.upsert_many(
            {"id": f"d{i}", "vector": v, "metadata": {"g": i % 100, "h": (i // 100) % 2}}
            for i, v in enumerate(data)
        )
        planner = coll.planner
        saved = (planner.small_collection_threshold, planner.scan_speedup)
        for name, f in FILTERS.items():
            planner.small_collection_threshold, planner.scan_speedup = 10**9, saved[1]
            t_exact, exact_plan = p50(coll, qs, f)
            planner.small_collection_threshold, planner.scan_speedup = 0, 0.001
            t_graph, graph_plan = p50(coll, qs, f)
            planner.small_collection_threshold, planner.scan_speedup = saved
            t_plan, plan = p50(coll, qs, f)
            print(
                json.dumps(
                    {
                        "n": n,
                        "filter": name,
                        "exact_ms": round(t_exact, 4),
                        "graph_ms": round(t_graph, 4),
                        "planner_ms": round(t_plan, 4),
                        "picked": plan["strategy"],
                        "plan": {
                            k: plan.get(k)
                            for k in (
                                "selectivity",
                                "estimated_survivors",
                                "scan_cost",
                                "graph_cost",
                                "traverse_cost",
                                "acorn_cost",
                                "payload_candidates",
                                "filter_mode",
                            )
                        },
                        "graph_mode": graph_plan.get("filter_mode"),
                    }
                ),
                flush=True,
            )
sys.stdout.flush()
