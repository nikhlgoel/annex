"""A five-minute tour of ANNEX. Needs only NumPy; uses a temporary directory and leaves nothing behind.

    python examples/quickstart.py

It shows what ANNEX is for, and prints what it did so you can read the output next to the code:
  1. hybrid search with a filter, and the plan the engine chose (EXPLAIN for vector search);
  2. a certified answer, checked again without the search path, and a forged one that fails;
  3. a snapshot: the same query, the same answer, after the data has changed;
  4. erasure: a document removed from every file the engine holds, with a receipt.
"""

from __future__ import annotations

import copy
import tempfile

import numpy as np

import annex
from annex import kernel

DIM, N = 32, 2000


def main() -> None:
    rng = np.random.default_rng(7)
    topics = ["retrieval", "storage", "consensus", "indexing", "security"]
    vectors = rng.normal(size=(N, DIM)).astype(np.float32)
    query = rng.normal(size=DIM).astype(np.float32)
    print(f"annex {annex.__version__}, kernel backend: {kernel.info()['backend']}")

    with tempfile.TemporaryDirectory() as directory:
        db = annex.Database(directory)
        docs = db.create_collection("docs", dim=DIM, metric="cosine", index="hnsw")
        docs.upsert_many(
            {
                "id": f"doc{i}",
                "vector": vectors[i],
                "metadata": {"year": 2015 + i % 10, "topic": topics[i % len(topics)]},
                "text": f"note {i} about {topics[i % len(topics)]} and {topics[(i * 3) % len(topics)]}",
            }
            for i in range(N)
        )
        print(f"\n1. {len(docs)} documents stored")

        # -- 1. hybrid search, filtered, with the plan ------------------------------------------
        res = docs.search(
            query,
            text="consensus storage",
            k=3,
            filter={"$and": [{"year": {"$gte": 2020}}, {"topic": "consensus"}]},
        )
        print("   top 3:", [(h.id, round(h.score, 4)) for h in res.hits])
        print("   plan :", {k: res.plan[k] for k in ("strategy", "live", "selectivity", "reason")})

        # -- 2. a certified answer ---------------------------------------------------------------
        certified = docs.search(query, k=5, filter={"year": {"$gte": 2020}}, certify=True)
        report = docs.verify(certified.certificate, query)
        print(f"\n2. certified top 5: {certified.ids()}")
        print("   verified without the search path:", report["ok"])
        forged = copy.deepcopy(certified.certificate)
        forged["hits"][0]["id"], forged["hits"][1]["id"] = (
            forged["hits"][1]["id"],
            forged["hits"][0]["id"],
        )  # swap the first two answers
        print("   a forged certificate verifies:", docs.verify(forged, query)["ok"])

        # -- 3. a snapshot ---------------------------------------------------------------------
        with docs.snapshot() as snap:
            before = docs.search(query, k=3, snapshot=snap).ids()
            docs.upsert("doc-new", query * 1.0, {"year": 2026, "topic": "retrieval"}, "an exact match")
            now = docs.search(query, k=3).ids()
            again = docs.search(query, k=3, snapshot=snap).ids()
        print(f"\n3. before the write {before}; after it {now}; the snapshot still says {again}")

        # -- 4. erasure ---------------------------------------------------------------------------
        receipt = docs.erase("doc-new")
        gone = docs.get("doc-new") is None and "doc-new" not in docs.search(query, k=3).ids()
        print(f"\n4. erased doc-new: gone from search and get: {gone}")
        info = receipt.as_dict()
        print("   receipt:", {k: info[k] for k in ("seq", "documents", "versions", "stage", "verified")})
        print("   what the engine says it cannot reach:", *info["residual"], sep="\n     - ")
        db.close()

    print("\nDone. Next: docs/PREVIEW.md says what to try and what to expect.")


if __name__ == "__main__":
    main()
