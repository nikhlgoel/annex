"""One round of the read-path comparison (L24, R52): search latency, idle and beside a writer.

Run it once per source tree, alternating the trees, from the same virtual environment:

    PYTHONPATH=<tree>/src python benchmarks/read_path_ab.py <label>

Prints one JSON line.  On 10,000 documents (64-d vectors, short texts) it times 400 vector searches, 400 text searches
and 400 hybrid searches, first with nothing else running and then while a second thread upserts continuously.  Only
calls that exist in both trees are used, so the same script runs on the code before and after the fix.
"""

from __future__ import annotations

import json
import statistics
import sys
import tempfile
import threading
import time

import numpy as np

import annex

N, DIM, Q = 10_000, 64, 400
WORDS = [f"w{i}" for i in range(400)]


def timed(fn, items) -> dict:
    out = []
    for item in items:
        t = time.perf_counter()
        fn(item)
        out.append((time.perf_counter() - t) * 1e6)
    out.sort()
    return {
        "p50_us": round(statistics.median(out), 1),
        "p99_us": round(out[int(len(out) * 0.99) - 1], 1),
    }


def main(label: str) -> None:
    rng = np.random.default_rng(5)
    data = rng.normal(size=(N, DIM)).astype(np.float32)
    texts = [" ".join(rng.choice(WORDS, size=8)) for _ in range(N)]
    qv = rng.normal(size=(Q, DIM)).astype(np.float32)
    qt = [" ".join(rng.choice(WORDS, size=3)) for _ in range(Q)]
    result = {"label": label, "annex": annex.__file__}
    with tempfile.TemporaryDirectory() as d:
        db = annex.Database(d)
        c = db.create_collection("c", dim=DIM, metric="cosine", index="hnsw")
        c.upsert_many(
            {"id": f"d{i}", "vector": data[i], "text": texts[i], "metadata": {"g": i % 7}}
            for i in range(N)
        )
        for phase in ("idle", "beside_writer"):
            stop = threading.Event()
            written = [0]

            def writer(stop=stop, written=written) -> None:
                i = 0
                while not stop.is_set():
                    c.upsert(f"w{i % 500}", data[i % N], {"g": 1}, texts[i % N])
                    i += 1
                    written[0] = i

            thread = threading.Thread(target=writer)
            if phase == "beside_writer":
                thread.start()
                time.sleep(0.2)
            result[phase] = {
                "vector": timed(lambda q: c.search(q, k=10), qv),
                "text": timed(lambda t: c.search(text=t, k=10), qt),
                "hybrid": timed(lambda i: c.search(qv[i], text=qt[i], k=10), range(Q)),
            }
            stop.set()
            if phase == "beside_writer":
                thread.join()
                result[phase]["writes_during"] = written[0]
        db.close()
    print(json.dumps(result))


if __name__ == "__main__":
    main(sys.argv[1])
