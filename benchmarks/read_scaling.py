"""Do more reader threads give more search throughput? (L30, R55)

    PYTHONPATH=src python benchmarks/read_scaling.py

20,000 random 128-d vectors in one cosine HNSW collection; each of 1, 2, 4 and 8 threads runs 600 searches (k=10);
prints searches per second over the whole run.  Run twice in a row so the second pass shows the warm figures.
"""

from __future__ import annotations

import tempfile
import threading
import time

import numpy as np

import annex

N, DIM, Q = 20_000, 128, 600


def main() -> None:
    rng = np.random.default_rng(5)
    data = rng.normal(size=(N, DIM)).astype(np.float32)
    queries = rng.normal(size=(Q, DIM)).astype(np.float32)
    info = annex.kernel.info()
    print(f"# backend={info['backend']} native_graph={info['native_graph']}")
    with tempfile.TemporaryDirectory() as d:
        db = annex.Database(d)
        c = db.create_collection("c", dim=DIM, metric="cosine", index="hnsw")
        c.upsert_many({"id": f"d{i}", "vector": data[i]} for i in range(N))
        for rep in range(2):
            for threads in (1, 2, 4, 8):

                def work() -> None:
                    for q in queries:
                        c.search(q, k=10, explain=False)

                pool = [threading.Thread(target=work) for _ in range(threads)]
                t = time.perf_counter()
                for th in pool:
                    th.start()
                for th in pool:
                    th.join()
                el = time.perf_counter() - t
                print(f"rep{rep} threads {threads}: {threads * Q / el:8.0f} searches/s")
        db.close()


if __name__ == "__main__":
    main()
