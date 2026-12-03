"""Filtered search and exact search, Annex against hnswlib and FAISS, in one process, one thread, one query at a time.

    python benchmarks/experiments/perf/compare_filtered.py [n]        (needs hnswlib and faiss-cpu)

Filtered: the data of `compare_hnsw_libs.py` (clustered, 128-d, cosine, m = 16, ef_construction = 200) with an integer field
g = i mod 100 and a filter g < s for s = 50, 10 and 1 (50%, 10%, 1% of the vectors). Recall is against the exact filtered
answer. The peers are given the filter the way their Python bindings take it: hnswlib a Python callable per candidate, FAISS an
`IDSelectorBatch` of the allowed ids. Annex is called through its database API (`Collection.search` with a metadata filter),
which also does visibility (transactions, snapshots) and returns the ids and metadata, so it does more work per query than a
bare index; its planner picks the strategy.

Exact: top-10 of all vectors, no filter: FAISS `IndexFlatIP`, NumPy (one matrix-vector product and a partial sort), and Annex's
flat index (a fast float32 pass, then the canonical float64 re-scoring that makes its scores identical on every machine)."""

import json
import statistics
import sys
import tempfile
import time

import faiss
import hnswlib
import numpy as np

from annex import Database, kernel
from annex.bench.datasets import clustered_dataset, query_set

N = int(sys.argv[1]) if len(sys.argv) > 1 else 20_000
DIM, NQ, K, M, EFC = 128, 300, 10, 16, 200
data = clustered_dataset(N, DIM, seed=0)
queries = query_set(data, NQ, seed=1)
group = np.arange(N) % 100
print(
    f"annex kernel {kernel.info()['backend']} {kernel.info()['isa']} native_graph={kernel.HAS_NATIVE_GRAPH} | "
    f"hnswlib | faiss {faiss.__version__} | n={N} dim={DIM} queries={NQ} k={K} cosine, one thread"
)
faiss.omp_set_num_threads(1)


def timed(fn):
    lat, out = [], []
    for q in queries:
        t = time.perf_counter()
        out.append(fn(q))
        lat.append(time.perf_counter() - t)
    return statistics.median(lat) * 1e3, out


def recall(found, truth):
    return float(
        np.mean([len(set(f) & set(t)) / len(t) for f, t in zip(found, truth, strict=True)])
    )


def truth_for(allowed: np.ndarray):
    ids = np.flatnonzero(allowed)
    sims = data[ids] @ queries.T
    top = np.argsort(-sims, axis=0)[:K]
    return [list(ids[top[:, j]]) for j in range(len(queries))]


# ---- the indexes
hn = hnswlib.Index(space="cosine", dim=DIM)
hn.init_index(max_elements=N, ef_construction=EFC, M=M, random_seed=0)
hn.add_items(data, np.arange(N), num_threads=1)
fh = faiss.IndexHNSWFlat(DIM, M, faiss.METRIC_INNER_PRODUCT)
fh.hnsw.efConstruction = EFC
fh.add(data)
tmp = tempfile.TemporaryDirectory()
db = Database(tmp.name)
coll = db.create_collection("c", dim=DIM, index="hnsw", metric="cosine")
coll.upsert_many(
    {"id": f"d{i}", "vector": v, "metadata": {"g": int(group[i])}} for i, v in enumerate(data)
)

results = []
print(f"\n{'filter':>7} | {'engine':<34} {'recall@10':>9} {'p50 ms':>8}")
for name, s in (("50%", 50), ("10%", 10), ("1%", 1)):
    allowed = group < s
    allowed_ids = np.flatnonzero(allowed).astype(np.int64)
    truth = truth_for(allowed)
    rows = []
    for ef in (64, 256):
        hn.set_ef(ef)
        ms, out = timed(
            lambda q, ef=ef, allowed=allowed: hn.knn_query(
                q[None, :], k=K, num_threads=1, filter=lambda i: bool(allowed[i])
            )[0][0]
        )
        rows.append((f"hnswlib, filter callable, ef={ef}", recall(out, truth), ms))
    sel = faiss.IDSelectorBatch(allowed_ids)
    for ef in (64, 256):
        params = faiss.SearchParametersHNSW()
        params.efSearch = ef
        params.sel = sel
        ms, out = timed(lambda q, p=params: fh.search(q[None, :], K, params=p)[1][0])
        rows.append((f"FAISS HNSW, IDSelectorBatch, ef={ef}", recall(out, truth), ms))
    ms, out = timed(
        lambda q, s=s: [int(h.id[1:]) for h in coll.search(q, k=K, filter={"g": {"$lt": s}}).hits]
    )
    plan = coll.search(queries[0], k=K, filter={"g": {"$lt": s}}).plan
    rows.append((f"Annex, planner picks {plan['strategy']}", recall(out, truth), ms))
    for engine, rec, ms in rows:
        print(f"{name:>7} | {engine:<34} {rec:9.3f} {ms:8.3f}", flush=True)
        results.append(
            {"filter": name, "engine": engine, "recall": round(rec, 4), "p50_ms": round(ms, 4)}
        )

# ---- exact search
print(f"\n{'exact':>7} | {'engine':<34} {'recall@10':>9} {'p50 ms':>8}")
truth_all = truth_for(np.ones(N, dtype=bool))
flat = faiss.IndexFlatIP(DIM)
flat.add(data)
ms, out = timed(lambda q: flat.search(q[None, :], K)[1][0])
exact_rows = [("FAISS IndexFlatIP", recall(out, truth_all), ms)]


def numpy_top(q):
    s = data @ q
    part = np.argpartition(-s, K)[:K]
    return part[np.argsort(-s[part])]


ms, out = timed(numpy_top)
exact_rows.append(("NumPy matvec + argpartition", recall(out, truth_all), ms))
fcoll = db.create_collection("flat", dim=DIM, index="flat", metric="cosine")
fcoll.upsert_many({"id": f"d{i}", "vector": v, "metadata": {}} for i, v in enumerate(data))
ms, out = timed(lambda q: [int(h.id[1:]) for h in fcoll.search(q, k=K).hits])
exact_rows.append(("Annex flat (canonical re-scoring)", recall(out, truth_all), ms))
for engine, rec, ms in exact_rows:
    print(f"{'none':>7} | {engine:<34} {rec:9.3f} {ms:8.3f}", flush=True)
    results.append(
        {"filter": "exact", "engine": engine, "recall": round(rec, 4), "p50_ms": round(ms, 4)}
    )
db.close()
tmp.cleanup()
print("\n" + json.dumps(results))
