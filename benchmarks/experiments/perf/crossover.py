"""Where does the exact scan stop beating the graph? flat (exact) against HNSW with the native and the Python graph."""

import statistics
import time

import numpy as np

from annex.bench.datasets import clustered_dataset, query_set
from annex.config import CollectionConfig, HNSWConfig
from annex.index.factory import build_index
from annex.index.hnsw import HNSWIndex
from annex.index.space import ExactSpace
from annex.types import IndexKind, Metric

dim, k, nq, ef = 128, 10, 300, 64
print(
    f"dim={dim} k={k} queries={nq} ef={ef} (hnsw m=16, ef_construction=200), cosine, one thread, p50 per query"
)
print(
    f"{'n':>7} | {'flat p50':>9} | {'native hnsw p50':>16} {'recall':>7} | {'python hnsw p50':>16}"
)
for n in (500, 1000, 2000, 4000, 8000, 16000):
    data = clustered_dataset(n, dim, seed=0)
    qs = query_set(data, nq, seed=1)
    flat = build_index(CollectionConfig(name="b", dim=dim, index=IndexKind.FLAT), n)
    hn = build_index(
        CollectionConfig(
            name="b", dim=dim, index=IndexKind.HNSW, hnsw=HNSWConfig(m=16, ef_construction=200)
        ),
        n,
    )
    hp = HNSWIndex(
        ExactSpace(dim, Metric.COSINE, capacity=n), HNSWConfig(m=16, ef_construction=200)
    )
    for i, v in enumerate(data):
        flat.add(i, v)
        hn.add(i, v)
        if n <= 4000:
            hp.add(i, v)  # the Python graph is slow to build: only at the small sizes

    def p50(idx, queries=qs, **kw):
        lat, found = [], []
        for q in queries:
            t = time.perf_counter()
            found.append([key for key, _ in idx.search(q, k, **kw)])
            lat.append(time.perf_counter() - t)
        return statistics.median(lat) * 1e3, found

    f, truth = p50(flat)
    nat, found = p50(hn, ef=ef)
    rec = float(np.mean([len(set(a) & set(b)) / k for a, b in zip(found, truth, strict=True)]))
    py = f"{p50(hp, ef=ef)[0]:.3f} ms" if n <= 4000 else "(not built)"
    print(f"{n:7d} | {f:6.3f} ms | {nat:13.3f} ms {rec:7.3f} | {py:>16}", flush=True)
