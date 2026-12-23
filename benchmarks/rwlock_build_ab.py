"""One round of the build-time comparison for the reader/writer lock (L30): does the native graph build any slower?

    PYTHONPATH=src <venv>/bin/python benchmarks/rwlock_build_ab.py <label>

Run it once per kernel build, alternating the builds. Prints one JSON line: seconds for 20,000 random 128-d l2 vectors
added one key at a time (``HnswGraph.add``), with the bulk build on one thread, and with the bulk build on every core,
each into a fresh graph straight through the kernel, plus a digest of each graph (the same digest is the same graph).
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time

import annex_kernel
import numpy as np

from annex import kernel

N, DIM, M = 20_000, 128, 16


def digest(g) -> str:
    h = hashlib.sha256()
    for key in range(N):
        top = g.level_of(key)
        for lv in range(top + 1):
            h.update(np.asarray(g.neighbors(key, lv), dtype=np.uint32).tobytes())
    return h.hexdigest()[:16]


def main(label: str) -> None:
    rng = np.random.default_rng(21)
    data = rng.normal(size=(N, DIM)).astype(np.float32)
    u = np.maximum(rng.random(N), 1e-12)
    levels = np.floor(-np.log(u) / math.log(M)).astype(np.uint64)
    keys = np.arange(N, dtype=np.uint32)
    tag = kernel.metric_tag("l2")
    out = {"label": label, "kernel": annex_kernel.__file__}

    g = annex_kernel.HnswGraph(DIM, tag, M, 2 * M, 100)
    t = time.perf_counter()
    for key in range(N):
        g.add(data, key, int(levels[key]))
    out["add_s"] = round(time.perf_counter() - t, 3)
    out["add_digest"] = digest(g)

    for threads in (1, 0):
        g = annex_kernel.HnswGraph(DIM, tag, M, 2 * M, 100)
        t = time.perf_counter()
        g.add_batch(data, keys, levels, threads)
        name = "bulk_1thread" if threads == 1 else "bulk_all"
        out[f"{name}_s"] = round(time.perf_counter() - t, 3)
        out[f"{name}_digest"] = digest(g)
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
