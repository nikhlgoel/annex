"""One round of the abi3-against-extension-module kernel comparison (T094, L24).

Run once per virtual environment, alternating them; each run prints one JSON line.

    PYTHONPATH=src <venv>/bin/python benchmarks/abi3_ab.py <label>

Measures, on 20,000 random 128-d vectors: the bulk build, 1,000 single HNSW searches and 100 certified (exact) searches.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time

import numpy as np

import annex

N, DIM, Q, QC = 20_000, 128, 1_000, 100


def main(label: str) -> None:
    rng = np.random.default_rng(11)
    data = rng.normal(size=(N, DIM)).astype(np.float32)
    queries = rng.normal(size=(Q, DIM)).astype(np.float32)
    with tempfile.TemporaryDirectory() as d:
        db = annex.Database(d)
        c = db.create_collection("c", dim=DIM, metric="l2", index="hnsw")
        t = time.perf_counter()
        c.upsert_many({"id": f"d{i}", "vector": data[i]} for i in range(N))
        build = time.perf_counter() - t
        t = time.perf_counter()
        for q in queries:
            c.search(q, k=10, explain=False)
        search = time.perf_counter() - t
        t = time.perf_counter()
        for q in queries[:QC]:
            c.search(q, k=10, certify=True, explain=False)
        exact = time.perf_counter() - t
        db.close()
    print(
        json.dumps(
            {
                "label": label,
                "build_s": round(build, 4),
                "search_us": round(search / Q * 1e6, 1),
                "certified_ms": round(exact / QC * 1e3, 3),
            }
        )
    )


if __name__ == "__main__":
    main(sys.argv[1])
