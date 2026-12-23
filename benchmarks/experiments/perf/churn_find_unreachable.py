"""Find the unreachable row of R67: the same churn (seed 11, 1,000 of 20,000 rows per cycle), coverage only.

For each cycle: the rows `graph_coverage` calls unreachable (document ids), the cycles in which each was erased and
reinserted, its layer-0 out-degree and level, and how many other nodes link to it (in-degree). argv[1] work dir,
argv[2] output json.
"""

import json
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from annex import Database
from annex.coverage import graph_coverage

raw = np.fromfile("/home/datan/s5-data/bge20k.f32", dtype=np.float32).reshape(-1, 384)
rows = raw[:20000]


def describe(col, doc, history):
    idx = col._index
    key = next(k for k, v in col._versions.items() if v.doc_id == doc and v.dead > v.born)
    in_degree = sum(1 for k in col._versions if k != key and key in idx.neighbors(k, 0))
    return {
        "doc": doc,
        "key": int(key),
        "erased_and_reinserted_in_cycles": history.get(doc, []),
        "level": int(idx.levels_of(key)),
        "out_degree_l0": len(idx.neighbors(key, 0)),
        "in_degree_l0": in_degree,
    }


def main():
    out = []
    history = defaultdict(list)
    rng = np.random.RandomState(11)
    with tempfile.TemporaryDirectory(dir=sys.argv[1]) as d, Database(Path(d)) as db:
        col = db.create_collection("c", dim=384, index="hnsw", metric="cosine")
        col.upsert_many({"id": f"r{i}", "vector": rows[i]} for i in range(len(rows)))
        for c in range(1, 21):
            ids = [f"r{i}" for i in rng.choice(20000, 1000, replace=False)]
            for i in ids:
                history[i].append(c)
            col.erase_many(ids)
            col.upsert_many({"id": i, "vector": rows[int(i[1:])]} for i in ids)
            cov = graph_coverage(col)
            entries = [describe(col, doc, history) for doc in cov["unreachable"]]
            print(
                f"cycle {c:2d} reachable {cov['reachable']}/{cov['rows']} "
                f"entry {cov['entry_point']} unreachable {entries}",
                flush=True,
            )
            out.append({"cycle": c, "reachable": cov["reachable"], "entries": entries})
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
