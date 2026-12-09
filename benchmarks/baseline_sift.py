"""Stage 0 baseline: ANNEX vs hnswlib vs FAISS-HNSW on SIFT (ann-benchmarks HDF5).

Each engine runs in its own subprocess so memory is measured per engine and one
engine's allocations cannot distort another. All engines use M=16 and
efConstruction=200, one thread, one query at a time, L2 distance.

    python benchmarks/baseline_sift.py --data sift-128-euclidean.hdf5 --n 20000 --queries 1000

Ground truth is recomputed by exact search on the subsample, so recall is exact
for the subsample actually used (the file's neighbours are for the full 1M).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

K = 10
M = 16
EF_CONSTRUCTION = 200
EF_SWEEP = (16, 32, 64, 128, 256, 512)


def rss_mb() -> float:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024.0
    return 0.0


def load(path: str, n: int, queries: int) -> tuple[np.ndarray, np.ndarray]:
    import h5py

    with h5py.File(path) as f:
        return np.asarray(f["train"][:n], dtype=np.float32), np.asarray(
            f["test"][:queries], dtype=np.float32
        )


def ground_truth(data: np.ndarray, qs: np.ndarray) -> np.ndarray:
    norms = np.einsum("ij,ij->i", data, data)
    out = np.empty((len(qs), K), dtype=np.int64)
    for i, q in enumerate(qs):
        d = norms - 2.0 * (data @ q)
        part = np.argpartition(d, K - 1)[:K]
        out[i] = part[np.argsort(d[part])]
    return out


def recall(found: list[list[int]], truth: np.ndarray) -> float:
    return sum(len(set(f) & set(t.tolist())) / K for f, t in zip(found, truth, strict=True)) / len(
        found
    )


def timed(search, qs: np.ndarray) -> tuple[list[list[int]], list[float]]:
    found, lat = [], []
    for q in qs:
        t0 = time.perf_counter()
        found.append(search(q))
        lat.append((time.perf_counter() - t0) * 1000.0)
    return found, lat


def run_engine(engine: str, data: np.ndarray, qs: np.ndarray, truth: np.ndarray) -> list[dict]:
    # BENCH_THREADS threads for the build in every engine (default 1: the comparison of docs/COMPARISON.md; 0 is every core for
    # ANNEX, and the machine's count is asked for explicitly with a number for the libraries); BENCH_SEQUENTIAL=1 makes ANNEX
    # add one vector at a time, as it did before the bulk build existed.
    threads = int(os.environ.get("BENCH_THREADS", "1"))
    base = rss_mb()
    t0 = time.perf_counter()
    if engine == "annex":
        from annex.config import CollectionConfig, HNSWConfig
        from annex.index import build_index
        from annex.types import IndexKind, Metric

        cfg = CollectionConfig(
            name="b",
            dim=data.shape[1],
            metric=Metric.L2,
            index=IndexKind.HNSW,
            hnsw=HNSWConfig(m=M, ef_construction=EF_CONSTRUCTION),
        )
        idx = build_index(cfg, len(data))
        if getattr(idx, "bulk_build", False) and not os.environ.get("BENCH_SEQUENTIAL"):
            idx.add_many(np.arange(len(data)), data, threads=threads)  # one bulk call, as the libraries get
        else:
            for i, v in enumerate(data):
                idx.add(i, v)

        def make(ef):
            return lambda q: [k for k, _ in idx.search(q, K, ef=ef)]
    elif engine == "hnswlib":
        import hnswlib

        idx = hnswlib.Index(space="l2", dim=data.shape[1])
        idx.init_index(max_elements=len(data), M=M, ef_construction=EF_CONSTRUCTION, random_seed=42)
        idx.set_num_threads(threads)
        idx.add_items(data, np.arange(len(data)), num_threads=threads)

        def make(ef):
            idx.set_ef(ef)
            return lambda q: idx.knn_query(q, k=K)[0][0].tolist()
    elif engine == "faiss":
        import faiss

        faiss.omp_set_num_threads(threads)
        idx = faiss.IndexHNSWFlat(data.shape[1], M)
        idx.hnsw.efConstruction = EF_CONSTRUCTION
        idx.add(data)

        def make(ef):
            idx.hnsw.efSearch = ef
            return lambda q: idx.search(q[None, :], K)[1][0].tolist()
    else:
        raise SystemExit(f"unknown engine {engine}")
    build = time.perf_counter() - t0
    mem = rss_mb() - base

    rows = []
    for ef in EF_SWEEP:
        search = make(ef)
        search(qs[0])  # warm up
        found, lat = timed(search, qs)
        lat_sorted = sorted(lat)
        rows.append(
            {
                "engine": engine,
                "ef": ef,
                "recall": round(recall(found, truth), 4),
                "qps": round(len(qs) / (sum(lat) / 1000.0), 1),
                "p50_ms": round(statistics.median(lat), 3),
                "p99_ms": round(lat_sorted[int(len(lat) * 0.99)], 3),
                "build_s": round(build, 2),
                "rss_mb": round(mem, 1),
            }
        )
        print(
            f"  {engine:8s} ef={ef:<4d} recall={rows[-1]['recall']:.4f} qps={rows[-1]['qps']:>9.1f} p99={rows[-1]['p99_ms']:.2f}ms",
            flush=True,
        )
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, default=20_000)
    ap.add_argument("--queries", type=int, default=1000)
    ap.add_argument("--engine", choices=["annex", "hnswlib", "faiss"])
    ap.add_argument("--engines", default="annex,hnswlib,faiss")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    data, qs = load(args.data, args.n, args.queries)
    if args.engine:
        truth = ground_truth(data, qs)
        rows = run_engine(args.engine, data, qs, truth)
        print("JSON " + json.dumps(rows))
        return 0

    rows: list[dict] = []
    for engine in args.engines.split(","):
        print(f"[{engine}] n={args.n} queries={args.queries}", flush=True)
        proc = subprocess.run(
            [
                sys.executable,
                __file__,
                "--data",
                args.data,
                "--n",
                str(args.n),
                "--queries",
                str(args.queries),
                "--engine",
                engine,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        sys.stdout.write(
            "".join(ln + "\n" for ln in proc.stdout.splitlines() if not ln.startswith("JSON "))
        )
        if proc.returncode:
            sys.stderr.write(proc.stderr)
            return proc.returncode
        rows += json.loads(
            next(ln for ln in proc.stdout.splitlines() if ln.startswith("JSON "))[5:]
        )
    result = {
        "dataset": "sift-128-euclidean",
        "n": args.n,
        "queries": args.queries,
        "k": K,
        "m": M,
        "ef_construction": EF_CONSTRUCTION,
        "threads": 1,
        "rows": rows,
    }
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
