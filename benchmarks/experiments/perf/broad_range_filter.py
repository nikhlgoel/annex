"""p50 of a filtered search on a single broad numeric range (more than 30% of the versions), through `Collection.search`.

For such a range the payload index does not narrow the scan (`Collection.RANGE_NARROW_FRACTION`), so the filter is decided by the
Python predicate, once per node the graph search visits, and the planner has to estimate the selectivity. 20,000 x 128 clustered,
cosine, k = 10; the filters keep 50%, 40% and 70% of the versions; the first 30 searches of each are warm-up."""

import statistics
import tempfile
import time

from annex import Database
from annex.bench.datasets import clustered_dataset, query_set

n, dim = 20000, 128
data = clustered_dataset(n, dim, seed=0)
qs = list(query_set(data, 300, seed=1))
with tempfile.TemporaryDirectory() as tmp, Database(tmp) as db:
    coll = db.create_collection("c", dim=dim, index="hnsw", metric="cosine")
    coll.upsert_many(
        {"id": f"d{i}", "vector": v, "metadata": {"g": i % 100}} for i, v in enumerate(data)
    )
    out = []
    for f in ({"g": {"$lt": 50}}, {"g": {"$lt": 40}}, {"g": {"$gte": 30}}):
        for q in qs[:30]:
            coll.search(q, k=10, filter=f)
        lat = []
        for q in qs:
            t = time.perf_counter()
            coll.search(q, k=10, filter=f)
            lat.append(time.perf_counter() - t)
        out.append(f"{statistics.median(lat) * 1e3:.3f}")
    print(" | ".join(out), "ms (g<50, g<40, g>=30)")
