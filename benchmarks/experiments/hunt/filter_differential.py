# ruff: noqa
"""Differential: a filter answered through the payload index, the planner and the search must select exactly the documents
its compiled predicate selects when run on the raw metadata. Random data and filters; writes, deletes and updates in between."""
import random, sys, tempfile, pathlib
import numpy as np
from annex import Database
from annex.query.filter import compile_filter
from annex.errors import AnnexError

seed0 = int(sys.argv[1]) if len(sys.argv) > 1 else 1
trials = int(sys.argv[2]) if len(sys.argv) > 2 else 60
tmp = pathlib.Path(tempfile.mkdtemp())
bad = []

def rmeta(rng):
    m = {}
    if rng.random() < .9: m["i"] = rng.choice([0, 1, 2, 3, 5, 10, -1, 2**40, True, False, None, 1.0, 2.5, float("nan") if False else 7])
    if rng.random() < .8: m["f"] = rng.choice([0.0, 1.0, 1.5, 2.0, 3.25, -2.5, 1e10, 1, 2])
    if rng.random() < .8: m["s"] = rng.choice(["a", "b", "ab", "A", "", "ü", "x y", "1"])
    if rng.random() < .5: m["l"] = rng.sample(["a", "b", "c", 1, 2, 3], rng.randint(0, 3))
    if rng.random() < .4: m["n"] = {"a": rng.choice([1, 2, "z"]), "b": rng.choice([None, True])}
    if rng.random() < .3: m["t"] = rng.choice([True, False])
    return m

def rleaf(rng):
    field = rng.choice(["i", "f", "s", "l", "n.a", "n.b", "t", "zz"])
    op = rng.choice(["$eq", "$ne", "$gt", "$gte", "$lt", "$lte", "$in", "$nin", "$contains", "$exists", "$between", "eqshort"])
    val = rng.choice([0, 1, 2, 3, 1.0, 2.5, "a", "b", "ab", True, False, None, "z", -1, 10])
    if op == "eqshort": return {field: val}
    if op in ("$in", "$nin"): return {field: {op: rng.sample([0, 1, 2, "a", "b", True, None, 2.5], rng.randint(0, 4))}}
    if op == "$exists": return {field: {op: rng.choice([True, False])}}
    if op == "$between": return {field: {op: sorted([rng.choice([0, 1, 2, 3]), rng.choice([1, 2, 5, 10])])}}
    return {field: {op: val}}

def rfilter(rng, depth=0):
    r = rng.random()
    if depth >= 3 or r < .45: return rleaf(rng)
    if r < .65: return {"$and": [rfilter(rng, depth + 1) for _ in range(rng.randint(1, 3))]}
    if r < .85: return {"$or": [rfilter(rng, depth + 1) for _ in range(rng.randint(1, 3))]}
    return {"$not": rfilter(rng, depth + 1)}

nfilters = 0
for t in range(trials):
    rng = random.Random(seed0 * 1000 + t); nrng = np.random.default_rng(seed0 * 1000 + t)
    n = rng.randint(5, 150)
    with Database(tmp / f"d{seed0}-{t}") as db:
        index = rng.choice(["flat", "hnsw"])
        c = db.create_collection("c", 4, metric="l2", index=index)
        metas = {}
        for i in range(n):
            metas[f"d{i}"] = rmeta(rng)
            c.upsert(f"d{i}", nrng.standard_normal(4).astype(np.float32), metas[f"d{i}"])
        def mutate():
            for _ in range(n // 3):
                i = f"d{rng.randrange(n)}"
                if rng.random() < .4:
                    c.delete(i); metas.pop(i, None)
                else:
                    metas[i] = rmeta(rng); c.upsert(i, nrng.standard_normal(4).astype(np.float32), metas[i])
        for rnd in range(3):
            if rnd: mutate()
            q = nrng.standard_normal(4).astype(np.float32)
            for _ in range(12):
                flt = rfilter(rng)
                try:
                    pred = compile_filter(flt)
                except AnnexError:
                    continue
                want = {i for i, m in metas.items() if pred.predicate(m)}
                nfilters += 1
                try:
                    got = set(c.search(q, k=1000, filter=flt, ef=4096).ids())
                except AnnexError as e:
                    bad.append((seed0, t, "search raised", flt, str(e)[:60])); continue
                if index == "hnsw" and len(got) < len(want) and len(want) <= 3 and False:
                    pass
                if index == "flat" or True:
                    if got != want:
                        # an approximate graph may miss rows; only exact paths must agree
                        exact = c.search(q, k=1000, filter=flt, certify=True) if True else None
                        got2 = set(exact.ids())
                        if got2 != want:
                            bad.append((seed0, t, index, "certified search differs from the predicate", flt, sorted(want ^ got2)[:4]))
                        elif index == "flat":
                            bad.append((seed0, t, index, "flat search differs from the predicate", flt, sorted(want ^ got)[:4]))
print(f"seed {seed0}: {trials} collections, {nfilters} random filters, problems {len(bad)}")
seen = set()
for b in bad:
    k = json_k = str(b[3:5])[:80]
    if k in seen: continue
    seen.add(k); print(" ", str(b)[:300])
