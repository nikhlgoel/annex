"""cProfile of one engine search (S3 of docs/SPEED.md): where the Python time goes. Run: python benchmarks/profile_search.py"""

import cProfile
import io
import pstats
import tempfile

import numpy as np

from annex import Database

rng = np.random.default_rng(5)
N, DIM = 10000, 64
data = rng.normal(size=(N, DIM)).astype(np.float32)
qs = rng.normal(size=(1500, DIM)).astype(np.float32)
with tempfile.TemporaryDirectory() as d:
    db = Database(d + "/db")
    c = db.create_collection("c", dim=DIM, metric="cosine", index="hnsw")
    c.upsert_many({"id": f"d{i}", "vector": data[i], "metadata": {"g": i % 7}} for i in range(N))
    for q in qs[:200]:
        c.search(q, k=10)
    pr = cProfile.Profile()
    pr.enable()
    for q in qs[200:1500]:
        c.search(q, k=10)
    pr.disable()
    s = io.StringIO()
    pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(18)
    print(s.getvalue()[:3800])
