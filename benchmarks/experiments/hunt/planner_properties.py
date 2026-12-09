# ruff: noqa
"""Planner properties on random HNSW collections: whatever strategy it picks, an answer holds only live rows that pass the filter,
no duplicates, and k rows whenever k rows qualify. Counts how often each fails, by strategy."""
import random, sys, tempfile, pathlib
from collections import Counter, defaultdict
import numpy as np
from annex import Database
from annex.query.filter import compile_filter

seed0 = int(sys.argv[1]) if len(sys.argv) > 1 else 1
trials = int(sys.argv[2]) if len(sys.argv) > 2 else 40
tmp = pathlib.Path(tempfile.mkdtemp())
tally = defaultdict(Counter); examples = {}
for t in range(trials):
    rng = random.Random(seed0 * 100 + t); nrng = np.random.default_rng(seed0 * 100 + t)
    n = rng.choice([30, 200, 800, 2500]); dim = rng.choice([4, 16]); metric = rng.choice(["l2", "cosine"])
    with Database(tmp / f"p{seed0}-{t}") as db:
        c = db.create_collection("c", dim, metric=metric, index="hnsw")
        metas = {}
        X = nrng.standard_normal((n, dim)).astype(np.float32)
        c.upsert_many([{"id": f"d{i}", "vector": X[i], "metadata": (metas.setdefault(f"d{i}", {"g": i % rng.choice([2, 10, 100]), "v": float(i)}))} for i in range(n)])
        for i in rng.sample(range(n), n // 5):
            c.delete(f"d{i}"); metas.pop(f"d{i}")
        for i in rng.sample(range(n), n // 10):
            if f"d{i}" in metas:
                metas[f"d{i}"] = {"g": rng.randrange(5), "v": float(i)}; c.upsert(f"d{i}", nrng.standard_normal(dim).astype(np.float32), metas[f"d{i}"])
        for _ in range(12):
            k = rng.choice([1, 5, 10, 50])
            flt = rng.choice([None, {"g": rng.randrange(5)}, {"v": {"$lt": rng.choice([0.1, 0.5, 0.9]) * n}}, {"$or": [{"g": 1}, {"g": 3}]}, {"g": {"$ne": 0}}, {"v": {"$between": [0, n * rng.choice([.02, .3])]}}])
            pred = compile_filter(flt).predicate if flt else (lambda m: True)
            qualify = {i for i, m in metas.items() if pred(m)}
            q = nrng.standard_normal(dim).astype(np.float32)
            res = c.search(q, k=k, filter=flt, ef=rng.choice([None, 16, 64]))
            strat = res.plan.get("strategy", "?") + "/" + str(res.plan.get("filter_mode", ""))
            ids = res.ids()
            tally[strat]["queries"] += 1
            if len(set(ids)) != len(ids): tally[strat]["DUPLICATES"] += 1; examples.setdefault((strat, "dup"), flt)
            if not set(ids) <= qualify: tally[strat]["NOT-QUALIFYING"] += 1; examples.setdefault((strat, "nq"), (flt, [i for i in ids if i not in qualify][:3]))
            if len(ids) < min(k, len(qualify)): tally[strat]["SHORT"] += 1; examples.setdefault((strat, "short"), (flt, k, len(ids), len(qualify), n))
print("strategy".ljust(28), "queries  duplicates  not-qualifying  short")
for s, c_ in sorted(tally.items()):
    print(f"{s:28s} {c_['queries']:7d} {c_['DUPLICATES']:10d} {c_['NOT-QUALIFYING']:15d} {c_['SHORT']:6d}")
for k, v in list(examples.items())[:6]: print("  example", k, str(v)[:200])
