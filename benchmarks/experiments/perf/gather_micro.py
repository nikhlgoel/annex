"""The cost of one canonical distance in isolation: `kernel.canon_gather` over random rows of a 20,000 x 128 matrix.

Compare with `distances_per_insert.py`, which divides a whole build by its distance count: the difference is what the
graph code around the distances costs. Run it as it is and with `ANNEX_KERNEL_ISA=scalar` for the scalar arithmetic."""

import time

import numpy as np

from annex import kernel
from annex.types import Metric

n, dim = 20_000, 128
rng = np.random.default_rng(0)
data = rng.standard_normal((n, dim)).astype(np.float32)
data /= np.linalg.norm(data, axis=1, keepdims=True)
query = data[0].copy()
print(
    f"kernel isa: {kernel.info()['isa']} | {n} x {dim}, cosine, random rows (the matrix is {data.nbytes / 1e6:.1f} MB)"
)
for batch in (8, 16, 32, 4096):
    keys = rng.integers(0, n, size=batch).astype(np.uint32)
    reps = max(2000, 2_000_000 // batch)
    for _ in range(200):  # warm up
        kernel.canon_gather(data, keys, query, Metric.COSINE)
    t = time.perf_counter()
    for _ in range(reps):
        kernel.canon_gather(data, keys, query, Metric.COSINE)
    dt = time.perf_counter() - t
    print(
        f"batch {batch:5d}: {dt / (reps * batch) * 1e9:6.1f} ns per distance ({dt / reps * 1e6:.2f} us per call)"
    )
