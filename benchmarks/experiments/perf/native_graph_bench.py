"""The benchmark behind issues #1 and #42, with the native graph: same data, same parameters as
`python -m annex.bench --n 20000 --dim 128 --queries 200` (metric cosine, clustered data, m = 16,
ef_construction = 200), so the numbers sit beside the Python graph's in RESULTS R20."""

import sys
import time

from annex import kernel
from annex.bench.datasets import clustered_dataset, query_set
from annex.bench.suite import benchmark_index, benchmark_index_prebuilt, exact_ground_truth
from annex.config import CollectionConfig, HNSWConfig
from annex.index.factory import build_index
from annex.types import IndexKind, Metric

n, dim, nq, k = 20_000, 128, 200, 10
if len(sys.argv) > 1:
    n = int(sys.argv[1])
print(
    f"kernel: {kernel.info()['backend']} {kernel.info()['isa']} native_graph={kernel.HAS_NATIVE_GRAPH}"
)
data = clustered_dataset(n, dim, seed=0)
qs = query_set(data, nq, seed=1)
t = time.perf_counter()
truth = exact_ground_truth(data, qs, k, Metric.COSINE)
print(f"ground truth: {time.perf_counter() - t:.1f} s  (n={n}, dim={dim}, queries={nq}, k={k})")

cfg = CollectionConfig(
    name="bench", dim=dim, index=IndexKind.HNSW, hnsw=HNSWConfig(m=16, ef_construction=200)
)
index = build_index(cfg, n)
print("index class:", type(index).__name__)
first = True
for ef in (32, 64, 128, 256):
    if first:
        r = benchmark_index(f"hnsw ef={ef}", index, data, qs, truth, k, ef=ef)
        first = False
    else:
        r = benchmark_index_prebuilt(f"hnsw ef={ef}", index, qs, truth, k, ef, n, dim)
    print(
        f"{r.name:14s} recall@10={r.recall:6.3f}  qps={r.qps:8.1f}  p50={r.p50_ms:6.3f}ms  p95={r.p95_ms:6.3f}ms  build={r.build_seconds:7.2f}s"
    )
