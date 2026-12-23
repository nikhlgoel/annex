"""One round of the kernel-only lock comparison (L30): searches straight on ``HnswGraph``, no database layer.

    PYTHONPATH=src <venv>/bin/python benchmarks/rwlock_kernel_ab.py <label>

Run it once per kernel build, alternating the builds. A graph of 20,000 random 128-d l2 vectors (bulk build); then
(1) 2,000 searches (k=10, ef=64) per thread on 1, 2, 4 and 8 threads at once, searches per second over the whole run;
(2) 1,000 searches timed one by one on one thread with nothing else running, p50 and p99 in microseconds;
(3) searches timed one by one while a second thread adds new keys one at a time (``HnswGraph.add``) for 5 seconds:
how many searches completed while the writer ran, their p50 and p99, and the writer's keys per second. (The first
version of this script gave the writer only 20,000 keys, which it could finish inside the timed window, so the
'beside writer' latencies mixed searches during and after the writes; this one stops the writer on a clock and counts
only the searches that finished while it was still writing.) Prints one JSON line.
"""

from __future__ import annotations

import json
import math
import statistics
import sys
import threading
import time

import annex_kernel
import numpy as np

from annex import kernel

N, EXTRA, DIM, M, K, EF = 20_000, 60_000, 128, 16, 10, 64
WRITE_SECONDS = 5.0


def pct(lat: list[float], q: float) -> float:
    lat = sorted(lat)
    return round(lat[min(len(lat) - 1, int(len(lat) * q))], 1) if lat else float("nan")


def main(label: str) -> None:
    rng = np.random.default_rng(8)
    data = rng.normal(size=(N + EXTRA, DIM)).astype(np.float32)
    queries = rng.normal(size=(2_000, DIM)).astype(np.float32)
    u = np.maximum(rng.random(N + EXTRA), 1e-12)
    levels = np.floor(-np.log(u) / math.log(M)).astype(np.uint64)
    g = annex_kernel.HnswGraph(DIM, kernel.metric_tag("l2"), M, 2 * M, 100)
    g.add_batch(data, np.arange(N, dtype=np.uint32), levels[:N], 0)
    out = {"label": label, "kernel": annex_kernel.__file__}

    for threads in (1, 2, 4, 8):

        def work() -> None:
            for q in queries:
                g.search(data, q, K, EF)

        pool = [threading.Thread(target=work) for _ in range(threads)]
        t = time.perf_counter()
        for th in pool:
            th.start()
        for th in pool:
            th.join()
        out[f"threads_{threads}_per_s"] = round(threads * len(queries) / (time.perf_counter() - t))

    lat = []
    for q in queries[:1_000]:
        t = time.perf_counter()
        g.search(data, q, K, EF)
        lat.append((time.perf_counter() - t) * 1e6)
    out["idle"] = {"p50_us": round(statistics.median(lat), 1), "p99_us": pct(lat, 0.99)}

    writing = threading.Event()
    added = [0, 0.0]

    def writer() -> None:
        key, start = N, time.perf_counter()
        writing.set()
        while time.perf_counter() - start < WRITE_SECONDS and key < N + EXTRA:
            g.add(data, key, int(levels[key]))
            key += 1
        added[0], added[1] = key - N, time.perf_counter() - start
        writing.clear()

    th = threading.Thread(target=writer)
    th.start()
    writing.wait()
    during = []
    i = 0
    while writing.is_set():
        t = time.perf_counter()
        g.search(data, queries[i % len(queries)], K, EF)
        if writing.is_set():  # finished while the writer was still writing
            during.append((time.perf_counter() - t) * 1e6)
        i += 1
    th.join()
    out["beside_writer"] = {
        "searches_during_writes": len(during),
        "p50_us": round(statistics.median(during), 1) if during else None,
        "p99_us": pct(during, 0.99),
        "keys_added": added[0],
        "keys_per_s": round(added[0] / added[1]),
    }
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
