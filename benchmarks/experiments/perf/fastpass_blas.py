"""T038: the fast pass of an exact search, four ways, with the machine idle and under load.

    python benchmarks/experiments/perf/fastpass_blas.py [--load N]

Methods, for `rows` of shape (n, dim) float32 and one query: `einsum` (what the engine uses without the native kernel),
`blas` (`rows @ query`, OpenBLAS with the thread count the environment gives it), and `kernel` (the Rust AVX2 fast scan).
Run it under `OPENBLAS_NUM_THREADS=1` and with the default to see what threads do. `--load N` starts N busy processes first
(a machine doing other work, which is when the earlier measurement of OpenBLAS went wrong: R13 and its correction in R17)."""

import multiprocessing
import statistics
import sys
import time

import numpy as np

from annex import kernel
from annex.types import Metric


def busy(stop):
    x = 0
    while not stop.is_set():
        x += 1


def run(n, dim, reps=300):
    rng = np.random.default_rng(0)
    rows = rng.standard_normal((n, dim)).astype(np.float32)
    rows /= np.linalg.norm(rows, axis=1, keepdims=True)
    q = rows[3].copy()
    methods = {
        "einsum": lambda: np.einsum("ij,j->i", rows, q),
        "blas": lambda: rows @ q,
    }
    if kernel.HAS_NATIVE:
        methods["kernel"] = lambda: kernel.fast_scan(rows, q, Metric.COSINE)
    out = {}
    for name, fn in methods.items():
        for _ in range(20):
            fn()
        lat = []
        for _ in range(reps):
            t = time.perf_counter()
            fn()
            lat.append(time.perf_counter() - t)
        lat.sort()
        out[name] = (statistics.median(lat) * 1e6, lat[int(0.95 * len(lat))] * 1e6, lat[-1] * 1e6)
    return out


if __name__ == "__main__":
    load = int(sys.argv[sys.argv.index("--load") + 1]) if "--load" in sys.argv else 0
    stop = multiprocessing.Event()
    procs = [multiprocessing.Process(target=busy, args=(stop,)) for _ in range(load)]
    for p in procs:
        p.start()
    time.sleep(1.0 if load else 0)
    try:
        print(f"busy processes: {load}")
        print(f"{'n x dim':>12} | {'method':>7} | {'p50 us':>8} {'p95 us':>8} {'max us':>8}")
        for n, dim in ((20_000, 128), (100_000, 128), (20_000, 768), (200_000, 128)):
            for name, (p50, p95, mx) in run(n, dim).items():
                print(
                    f"{n:>7} x {dim:<3} | {name:>7} | {p50:8.0f} {p95:8.0f} {mx:8.0f}", flush=True
                )
    finally:
        stop.set()
        for p in procs:
            p.join()
