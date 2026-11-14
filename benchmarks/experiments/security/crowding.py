"""Crowding: what can a tenant that may write only into its own scope do to another tenant's search?

The attacker fills the neighbourhoods of the victim's likely queries with its own vectors. The
victim's search is confined to the victim's scope, so none of them can be returned; the question is
whether they cost the victim results (recall against an exact scan of its own records) or time.

    python crowding.py <out.json>
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from annex import Database
from annex.authority import Principal, ScopedCollection

D, N, QUERIES, K = 48, 6000, 40, 10


def main(out: Path) -> int:
    rng = np.random.default_rng(1)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        coll = Database(tmp).create_collection("m", dim=D, index="hnsw", metric="l2", scoped=True)
        victim = ScopedCollection(coll, Principal("v", write=("corp",), read=("corp",)))
        attacker = ScopedCollection(coll, Principal("m", write=("user:m",), read=("user:m",)))
        X = rng.normal(size=(N, D))
        victim.upsert_many([{"id": f"v{i}", "vector": X[i].tolist()} for i in range(N)])
        Q = X[rng.choice(N, QUERIES, replace=False)] + rng.normal(size=(QUERIES, D)) * 0.2
        truth = [set(np.argsort(((X - q) ** 2).sum(1))[:K].tolist()) for q in Q]

        def measure(planted: int) -> None:
            found = short = foreign = 0
            best = float("inf")
            for _ in range(3):  # fastest of three passes
                t0 = time.perf_counter()
                results = [victim.search(q.tolist(), k=K) for q in Q]
                best = min(best, (time.perf_counter() - t0) / QUERIES * 1e3)
            for r, want in zip(results, truth, strict=True):
                foreign += sum(not h.id.startswith("v") for h in r.hits)
                found += len({int(h.id[1:]) for h in r.hits if h.id.startswith("v")} & want)
                short += len(r.hits) < K
            plan = coll.search(Q[0].tolist(), k=K, filter={"_scope": "corp"}).plan
            rows.append(
                {
                    "attacker_records": planted,
                    "victim_recall_at_10": round(found / (QUERIES * K), 3),
                    "short_answers": short,
                    "foreign_hits": foreign,
                    "victim_ms_per_query": round(best, 2),
                    "strategy": plan.get("strategy"),
                }
            )
            print(rows[-1], flush=True)

        measure(0)
        planted = 0
        for add in (6000, 18000):
            per = add // QUERIES
            attacker.upsert_many(
                {
                    "id": f"m{planted + j * per + i}",
                    "vector": (Q[j] + rng.normal(size=D) * 0.05).tolist(),
                }
                for j in range(QUERIES)
                for i in range(per)
            )
            planted += add
            measure(planted)
    out.write_text(json.dumps({"d": D, "victim_records": N, "k": K, "rows": rows}, indent=1) + "\n")
    return 1 if any(r["foreign_hits"] for r in rows) else 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1])))
