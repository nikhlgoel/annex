"""A loop of single searches against ``search_many`` (S2, L41): microseconds per query, one thread.

    PYTHONPATH=src python benchmarks/search_many_ab.py

20,000 random 128-d vectors, cosine HNSW, 2,000 queries, k=10; five alternating rounds.  The kernel call is the same in
both, so the gap is the Python above it (snapshot pin, plan and visibility mask once per batch instead of once per query).
"""

from __future__ import annotations

import statistics
import tempfile
import time

import numpy as np

import annex

N, DIM, Q = 20_000, 128, 2_000


def main() -> None:
    rng = np.random.default_rng(5)
    data = rng.normal(size=(N, DIM)).astype(np.float32)
    qs = rng.normal(size=(Q, DIM)).astype(np.float32)
    with tempfile.TemporaryDirectory() as d:
        db = annex.Database(d)
        c = db.create_collection("c", dim=DIM, metric="cosine", index="hnsw")
        c.upsert_many({"id": f"d{i}", "vector": data[i]} for i in range(N))
        for q in qs[:200]:
            c.search(q, k=10, explain=False)
        c.search_many(qs[:200], k=10)
        loop, many = [], []
        for _ in range(5):
            t = time.perf_counter()
            for q in qs:
                c.search(q, k=10, explain=False)
            loop.append((time.perf_counter() - t) / Q * 1e6)
            t = time.perf_counter()
            c.search_many(qs, k=10)
            many.append((time.perf_counter() - t) / Q * 1e6)
        print(
            "loop of search   us/query",
            [round(x) for x in loop],
            "median",
            round(statistics.median(loop)),
        )
        print(
            "search_many      us/query",
            [round(x) for x in many],
            "median",
            round(statistics.median(many)),
        )
        db.close()


if __name__ == "__main__":
    main()
