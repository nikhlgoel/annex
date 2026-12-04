"""Does the broad-range mask cost a write-heavy collection anything? One write, then Q broad-range searches, repeated.

Prints, for Q = 0, 1, 2, 5 and 20 searches per write, the mean microseconds a write takes and a search takes. The mask
(issue #44) keeps an array of keys beside the payload index's sorted list, which every write must update, so the question
is what that costs when writes and searches are mixed. 20,000 x 128 clustered, cosine, filter g < 50."""

import random
import statistics
import tempfile
import time

from annex import Database
from annex.bench.datasets import clustered_dataset, query_set

n, dim = 20000, 128
data = clustered_dataset(n, dim, seed=0)
qs = list(query_set(data, 400, seed=1))
rng = random.Random(0)
f = {"g": {"$lt": 50}}
with tempfile.TemporaryDirectory() as tmp, Database(tmp) as db:
    coll = db.create_collection("c", dim=dim, index="hnsw", metric="cosine")
    coll.upsert_many(
        {"id": f"d{i}", "vector": v, "metadata": {"g": i % 100}} for i, v in enumerate(data)
    )
    for q in qs[:40]:  # warm-up: builds whatever the engine builds lazily
        coll.search(q, k=10, filter=f)
    print(f"{'searches/write':>14} | {'write us':>9} | {'search us':>9} | {'cycle us':>9}")
    for per_write in (0, 1, 2, 5, 20):
        writes, searches = [], []
        cycles = 60 if per_write < 20 else 30
        for c in range(cycles):
            i = rng.randrange(n)
            t = time.perf_counter()
            coll.upsert(f"d{i}", data[i], {"g": rng.randrange(100)})
            writes.append(time.perf_counter() - t)
            for j in range(per_write):
                t = time.perf_counter()
                coll.search(qs[(c * 7 + j) % len(qs)], k=10, filter=f)
                searches.append(time.perf_counter() - t)
        w = statistics.mean(writes) * 1e6
        s = statistics.mean(searches) * 1e6 if searches else 0.0
        print(f"{per_write:14d} | {w:9.0f} | {s:9.0f} | {w + per_write * s:9.0f}", flush=True)
