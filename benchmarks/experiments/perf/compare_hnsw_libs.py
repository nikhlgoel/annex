"""Annex's HNSW against hnswlib and FAISS on the same data, with the same parameters.

    python compare_hnsw_libs.py [n] [dim] [queries]

Needs ``hnswlib`` and ``faiss-cpu`` (neither is a dependency of Annex). Clustered data, cosine, m = 16,
ef_construction = 200, k = 10, one thread, one query at a time through each library's Python call. Recall is
scored against exact brute force on the same data. Each query set is run three times; the reported queries
per second and latency are those of the median pass. Four rows per beam width: hnswlib, FAISS
``IndexHNSWFlat`` (inner product on normalised vectors), Annex with the native graph (ADR 0009) and Annex with the
Python graph. The result is one run on one machine; the machine and versions are printed.
"""

from __future__ import annotations

import platform
import statistics
import sys
import time

import faiss
import hnswlib
import numpy as np

from annex import kernel
from annex.bench.datasets import clustered_dataset, query_set
from annex.bench.suite import exact_ground_truth
from annex.config import CollectionConfig, HNSWConfig
from annex.index.factory import build_index
from annex.index.hnsw import HNSWIndex
from annex.index.space import ExactSpace
from annex.types import IndexKind, Metric

n = int(sys.argv[1]) if len(sys.argv) > 1 else 20_000
dim = int(sys.argv[2]) if len(sys.argv) > 2 else 128
nq = int(sys.argv[3]) if len(sys.argv) > 3 else 500
K, M, EFC, PASSES = 10, 16, 200, 3
EFS = (16, 32, 64, 128, 256)

print(
    f"python {platform.python_version()} | numpy {np.__version__} | hnswlib {getattr(hnswlib, '__version__', '?')}"
    f" | faiss {faiss.__version__} | annex kernel {kernel.info()['native_version']} ({kernel.info()['isa']})"
)
print(
    f"data: clustered, n={n}, dim={dim}, queries={nq}, k={K}, cosine, m={M}, ef_construction={EFC}, one thread"
)

data = clustered_dataset(n, dim, seed=0)
qs = query_set(data, nq, seed=1)
truth = exact_ground_truth(data, qs, K, Metric.COSINE)
unit = lambda x: (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)  # noqa: E731
data_u, qs_u = unit(data), unit(qs)


def recall(found: list[list[int]]) -> float:
    return float(
        np.mean([len(set(f) & set(t.tolist())) / K for f, t in zip(found, truth, strict=True)])
    )


def measure(search, ef: int):
    """(recall, queries/s, p50 ms, p95 ms) of the median of PASSES passes over the query set."""
    search(qs[0], ef)  # warm up
    passes = []
    for _ in range(PASSES):
        lat, found = [], []
        for q in qs:
            t = time.perf_counter()
            found.append(search(q, ef))
            lat.append(time.perf_counter() - t)
        passes.append((sum(lat), sorted(lat), found))
    total, lat, found = sorted(passes, key=lambda p: p[0])[PASSES // 2]
    return recall(found), nq / total, statistics.median(lat) * 1e3, lat[int(nq * 0.95)] * 1e3


rows = []


def run(name, build, make_search):
    t = time.perf_counter()
    handle = build()
    built = time.perf_counter() - t
    search = make_search(handle)
    for ef in EFS:
        r, qps, p50, p95 = measure(search, ef)
        rows.append((name, ef, r, qps, p50, p95, built))
        print(
            f"{name:22s} ef={ef:4d}  recall@10={r:6.3f}  qps={qps:9.1f}  p50={p50:7.3f}ms  p95={p95:7.3f}ms  build={built:7.2f}s",
            flush=True,
        )


def build_hnswlib():
    p = hnswlib.Index(space="cosine", dim=dim)
    p.init_index(max_elements=n, ef_construction=EFC, M=M, random_seed=100)
    p.set_num_threads(1)
    p.add_items(data, np.arange(n), num_threads=1)
    return p


def search_hnswlib(p):
    def go(q, ef):
        p.set_ef(ef)
        return p.knn_query(q, k=K)[0][0].tolist()

    return go


def build_faiss():
    faiss.omp_set_num_threads(1)
    idx = faiss.IndexHNSWFlat(dim, M, faiss.METRIC_INNER_PRODUCT)
    idx.hnsw.efConstruction = EFC
    idx.add(data_u)
    return idx


def search_faiss(idx):
    def go(q, ef):
        idx.hnsw.efSearch = ef
        return idx.search(unit(q[None, :]), K)[1][0].tolist()

    return go


def build_annex(native: bool):
    def build():
        cfg = CollectionConfig(
            name="b", dim=dim, index=IndexKind.HNSW, hnsw=HNSWConfig(m=M, ef_construction=EFC)
        )
        index = (
            build_index(cfg, n)
            if native
            else HNSWIndex(ExactSpace(dim, Metric.COSINE, capacity=n), cfg.hnsw)
        )
        for i, v in enumerate(data):
            index.add(i, v)
        return index

    return build


def search_annex(index):
    return lambda q, ef: [key for key, _ in index.search(q, K, ef=ef)]


run("hnswlib", build_hnswlib, search_hnswlib)
run("faiss IndexHNSWFlat", build_faiss, search_faiss)
run("annex (native graph)", build_annex(True), search_annex)
run("annex (Python graph)", build_annex(False), search_annex)

print("\nsummary at about equal recall (the beam width that first reaches recall@10 >= 0.97):")
for name in dict.fromkeys(r[0] for r in rows):
    pick = next((r for r in rows if r[0] == name and r[2] >= 0.97), None)
    if pick:
        print(
            f"  {name:22s} ef={pick[1]:4d} recall={pick[2]:.3f} qps={pick[3]:9.1f} p50={pick[4]:.3f}ms build={pick[6]:.2f}s"
        )
