"""What a certificate costs: certified search against the same exact search without one, what the proof rules out,
and what verifying takes.

    python benchmarks/experiments/perf/certified_search.py [n] [dim] [queries]

Clustered data, cosine, k = 10, one thread. "plain exact" is ``search(..., certify=False)`` forced onto the exact scan by a
filter that keeps every row, so both columns run the same exact two-stage search; the difference is the certificate.
"""

from __future__ import annotations

import platform
import statistics
import sys
import tempfile
import time

from annex import Database, kernel
from annex.bench.datasets import clustered_dataset, query_set

n = int(sys.argv[1]) if len(sys.argv) > 1 else 20_000
dim = int(sys.argv[2]) if len(sys.argv) > 2 else 128
nq = int(sys.argv[3]) if len(sys.argv) > 3 else 200

print(
    f"python {platform.python_version()} | annex kernel {kernel.info().get('native_version')} ({kernel.info().get('isa')})"
)
print(f"data: clustered, n={n}, dim={dim}, queries={nq}, k=10, cosine")
data = clustered_dataset(n, dim)
queries = query_set(data, nq)
with tempfile.TemporaryDirectory() as tmp, Database(tmp) as db:
    c = db.create_collection("c", dim=dim, metric="cosine", index="flat")
    for i in range(n):
        c.upsert(f"d{i}", data[i], {"g": i % 10})

    def run(f, reps=3):
        out = []
        for _ in range(reps):
            t = time.perf_counter()
            for q in queries:
                f(q)
            out.append((time.perf_counter() - t) / len(queries) * 1e3)
        return statistics.median(out)

    plain = run(lambda q: c.search(q, k=10, filter={"g": {"$gte": 0}}))
    certified = run(lambda q: c.search(q, k=10, certify=True))
    certs = [c.search(q, k=10, certify=True).certificate for q in queries[:50]]
    skipped = statistics.mean(x["work"]["skipped_by_bound"] / x["scope"]["rows"] for x in certs)
    t = time.perf_counter()
    oks = [c.verify(x, q)["ok"] for x, q in zip(certs[:10], queries[:10], strict=True)]
    verify_ms = (time.perf_counter() - t) / 10 * 1e3
    print(f"plain exact search   {plain:8.3f} ms/query")
    print(f"certified search     {certified:8.3f} ms/query  ({certified / plain:.2f}x)")
    print(f"rows the proof rules out without a canonical distance: {skipped * 100:.2f}% of {n}")
    print(
        f"verify a certificate {verify_ms:8.1f} ms  (all ok: {all(oks)}); it recomputes every row a second way, so it scales with n"
    )
    print(f"certificate size     {len(str(certs[0]))} characters")
