import cProfile
import io
import pstats
import time

import numpy as np

from annex.config import CollectionConfig, HNSWConfig, IndexKind, Metric
from annex.index.factory import build_index

rng = np.random.default_rng(0)
n, dim = 3000, 128
x = rng.standard_normal((n, dim)).astype(np.float32)
cfg = CollectionConfig(
    name="b",
    dim=dim,
    metric=Metric.L2,
    index=IndexKind.HNSW,
    hnsw=HNSWConfig(m=16, ef_construction=200),
)
idx = build_index(cfg, n)
pr = cProfile.Profile()
t = time.perf_counter()
pr.enable()
for i in range(n):
    idx.add(i, x[i])
pr.disable()
dt = time.perf_counter() - t
print(f"{n} inserts in {dt:.2f} s ({dt / n * 1000:.2f} ms per insert, with the profiler on)")
for sort in ("tottime", "cumulative"):
    s = io.StringIO()
    pstats.Stats(pr, stream=s).strip_dirs().sort_stats(sort).print_stats(11)
    out = s.getvalue().split("\n")
    print(f"\n== sorted by {sort}")
    print("\n".join(line[:150] for line in out[4:20] if line.strip()))
