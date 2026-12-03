"""Distances evaluated per insert, and the time per distance, for the native graph (20,000 x 128, cosine).

The build time divided by the number of distance evaluations is an upper bound on the cost of one distance (it
includes the rest of the insert), and tells whether the build is bound by arithmetic or by something else."""

import time

from annex.bench.datasets import clustered_dataset
from annex.config import CollectionConfig, HNSWConfig
from annex.index.factory import build_index
from annex.types import IndexKind

n, dim = 20_000, 128
data = clustered_dataset(n, dim, seed=0)
cfg = CollectionConfig(
    name="b", dim=dim, index=IndexKind.HNSW, hnsw=HNSWConfig(m=16, ef_construction=200)
)
index = build_index(cfg, n)
t = time.perf_counter()
for i, v in enumerate(data):
    index.add(i, v)
dt = time.perf_counter() - t
calls = index.stats()["distance_calls"]
print(
    f"build {dt:.2f} s | distances evaluated {calls:,} = {calls / n:,.0f} per insert"
    f" | {dt / calls * 1e9:.0f} ns per distance"
)
print(
    f"a {dim}-d row is {dim * 4} bytes = {dim * 4 // 64} cache lines; "
    f"the matrix is {n * dim * 4 / 1e6:.1f} MB (L2 is typically 1-2 MB per core)"
)
