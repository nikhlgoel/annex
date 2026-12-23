"""Batch search throughput: Annex ``search_many`` (the kernel's batch search, S2) against a loop of ``search`` and
against hnswlib ``knn_query(num_threads=N)``, on real SIFT, with recall.

    # once, in an environment with h5py: the first N base vectors, the first Q test queries, exact top-10 by L2
    python search_many_vs_hnswlib.py prep <sift-128-euclidean.hdf5> <dir> [N] [Q]
    # one round per library, alternating the two (each run builds its index, then measures)
    PYTHONPATH=src <annex venv>/bin/python search_many_vs_hnswlib.py annex <dir>
    <hnswlib venv>/bin/python search_many_vs_hnswlib.py hnswlib <dir>

Both indexes: L2, M = 16 (32 links on layer 0), ef_construction = 200, k = 10, the same ``ef`` values. For each ``ef``
and each thread count (1, 2, 4, 8, 16) the whole query set goes through one batch call; queries per second is the
median of three passes; recall@10 is against the exact top 10. Annex also runs a plain loop of ``Collection.search`` on
one thread over the first 2,000 queries (three passes, median). Annex is measured through its public API (snapshot,
planning, visibility mask, ids and scores per hit), hnswlib through its own. Prints one JSON line per run.
"""

from __future__ import annotations

import json
import os
import platform
import statistics
import sys
import tempfile
import time

import numpy as np

K, M, EFC = 10, 16, 200
EFS = (16, 32, 64, 128)
THREADS = (1, 2, 4, 8, 16)
PASSES = 3
LOOP_QUERIES = 2_000


def prep(h5: str, out: str, n: int, nq: int) -> None:
    import h5py

    with h5py.File(h5, "r") as f:
        base = np.ascontiguousarray(f["train"][:n], dtype=np.float32)
        queries = np.ascontiguousarray(f["test"][:nq], dtype=np.float32)
    b64 = base.astype(np.float64)
    norms = (b64 * b64).sum(1)
    truth = np.empty((nq, K), dtype=np.int64)
    for s in range(0, nq, 500):
        q = queries[s : s + 500].astype(np.float64)
        d = norms[None, :] - 2.0 * q @ b64.T
        part = np.argpartition(d, K, axis=1)[:, :K]
        order = np.take_along_axis(d, part, 1).argsort(1, kind="stable")
        truth[s : s + 500] = np.take_along_axis(part, order, 1)
    os.makedirs(out, exist_ok=True)
    np.save(f"{out}/base.npy", base)
    np.save(f"{out}/queries.npy", queries)
    np.save(f"{out}/truth.npy", truth)
    print(f"wrote {out}: base {base.shape}, queries {queries.shape}, exact top-{K} (L2, float64)")


def recall(found, truth) -> float:
    return float(
        np.mean([len(set(f) & set(t)) / K for f, t in zip(found, truth.tolist(), strict=True)])
    )


def timed(fn, nq: int) -> tuple[float, object]:
    rates, out = [], None
    for _ in range(PASSES):
        t = time.perf_counter()
        out = fn()
        rates.append(nq / (time.perf_counter() - t))
    return statistics.median(rates), out


def run_annex(d: str) -> dict:
    import annex
    from annex import kernel

    base, queries, truth = (np.load(f"{d}/{x}.npy") for x in ("base", "queries", "truth"))
    info = kernel.info()
    res = {
        "lib": "annex",
        "python": platform.python_version(),
        "kernel": info["native_version"],
        "isa": info["isa"],
        "batch_search": kernel.HAS_BATCH_SEARCH,
        "n": len(base),
        "queries": len(queries),
    }
    with tempfile.TemporaryDirectory() as tmp:
        db = annex.Database(tmp)
        c = db.create_collection("sift", dim=base.shape[1], metric="l2", index="hnsw")
        t = time.perf_counter()
        c.upsert_many({"id": str(i), "vector": base[i]} for i in range(len(base)))
        res["build_s"] = round(time.perf_counter() - t, 2)
        for ef in EFS:
            row = {}
            for threads in THREADS:
                qps, batch = timed(
                    lambda ef=ef, threads=threads: c.search_many(
                        queries, k=K, ef=ef, threads=threads
                    ),
                    len(queries),
                )
                row[f"batch_t{threads}_qps"] = round(qps)
                row["recall"] = round(
                    recall([[int(i) for i in ids] for ids in batch.ids], truth), 4
                )
            lq = queries[:LOOP_QUERIES]
            qps, hits = timed(
                lambda ef=ef, lq=lq: [c.search(q, k=K, ef=ef, explain=False) for q in lq], len(lq)
            )
            row["loop_t1_qps"] = round(qps)
            row["loop_recall"] = round(
                recall([[int(h.id) for h in r.hits] for r in hits], truth[:LOOP_QUERIES]), 4
            )
            res[f"ef{ef}"] = row
        db.close()
    return res


def run_hnswlib(d: str) -> dict:
    import hnswlib

    base, queries, truth = (np.load(f"{d}/{x}.npy") for x in ("base", "queries", "truth"))
    res = {
        "lib": "hnswlib",
        "python": platform.python_version(),
        "hnswlib": getattr(hnswlib, "__version__", "?"),
        "n": len(base),
        "queries": len(queries),
    }
    idx = hnswlib.Index(space="l2", dim=base.shape[1])
    idx.init_index(max_elements=len(base), M=M, ef_construction=EFC, random_seed=100)
    t = time.perf_counter()
    idx.add_items(base, np.arange(len(base)), num_threads=-1)
    res["build_s"] = round(time.perf_counter() - t, 2)
    for ef in EFS:
        idx.set_ef(ef)
        row = {}
        for threads in THREADS:
            qps, (labels, _) = timed(
                lambda threads=threads: idx.knn_query(queries, k=K, num_threads=threads),
                len(queries),
            )
            row[f"batch_t{threads}_qps"] = round(qps)
            row["recall"] = round(recall(labels.astype(np.int64).tolist(), truth), 4)
        res[f"ef{ef}"] = row
    return res


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "prep":
        n = int(sys.argv[4]) if len(sys.argv) > 4 else 100_000
        nq = int(sys.argv[5]) if len(sys.argv) > 5 else 10_000
        prep(sys.argv[2], sys.argv[3], n, nq)
    else:
        out = run_annex(sys.argv[2]) if mode == "annex" else run_hnswlib(sys.argv[2])
        print(json.dumps(out), flush=True)
