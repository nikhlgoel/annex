"""Stage 1: recall and cost of filtered HNSW search across selectivities.

Builds an HNSW index over a SIFT subsample once, then for each selectivity and
filter type measures recall@10 against *filtered* exact ground truth, queries per
second and distance computations per query, for each search method.

Filter types:
  uniform  - each vector passes independently with probability s (no relation to geometry)
  regional - the filter keeps whole spatial regions, so the allowed set can sit far from a query

    python benchmarks/filtered_search.py --data sift-128-euclidean.hdf5 --n 20000 \
        --methods traverse,acorn,scan --out benchmarks/filtered-sift-n20000.json
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np

K = 10
SELECTIVITIES = (0.5, 0.1, 0.02, 0.005, 0.001)
EFS = (64, 128)


def build(data: np.ndarray, cache: Path | None):
    if cache and cache.exists():
        return pickle.loads(cache.read_bytes())
    from annex.config import CollectionConfig, HNSWConfig
    from annex.index import build_index
    from annex.types import IndexKind, Metric

    cfg = CollectionConfig(
        name="b",
        dim=data.shape[1],
        metric=Metric.L2,
        index=IndexKind.HNSW,
        hnsw=HNSWConfig(m=16, ef_construction=200),
    )
    idx = build_index(cfg, len(data))
    for i, v in enumerate(data):
        idx.add(i, v)
    if cache:
        cache.write_bytes(pickle.dumps(idx))
    return idx


def masks(data: np.ndarray, rng: np.random.Generator) -> dict[str, dict[float, np.ndarray]]:
    n = len(data)
    out: dict[str, dict[float, np.ndarray]] = {"uniform": {}, "regional": {}}
    for s in SELECTIVITIES:
        out["uniform"][s] = rng.random(n) < s
    centres = data[rng.choice(n, 256, replace=False)]
    d = (data**2).sum(1)[:, None] - 2 * data @ centres.T + (centres**2).sum(1)[None, :]
    region = d.argmin(1)
    order = rng.permutation(256)
    for s in SELECTIVITIES:
        m = np.zeros(n, dtype=bool)
        for r in order:
            m |= region == r
            if m.sum() >= s * n:
                break
        out["regional"][s] = m
    return out


def truth(data: np.ndarray, q: np.ndarray, mask: np.ndarray) -> list[int]:
    ids = np.flatnonzero(mask)
    d = ((data[ids] - q) ** 2).sum(1)
    part = np.argsort(d)[:K]
    return ids[part].tolist()


def run(method: str, idx, data, queries, mask, ef: int, gt: list[list[int]]):
    allow = mask.__getitem__
    before = idx.stats()["distance_calls"]
    found, lat = [], []
    for q in queries:
        t0 = time.perf_counter()
        if method == "scan":
            ids = np.flatnonzero(mask)
            d = ((data[ids] - q) ** 2).sum(1)
            top = ids[np.argsort(d)[:K]]
            found.append(top.tolist())
        else:
            kw = {} if method == "traverse" else {"filter_mode": method}
            found.append([k for k, _ in idx.search(q, K, ef=ef, allow=allow, **kw)])
        lat.append((time.perf_counter() - t0) * 1000.0)
    calls = (idx.stats()["distance_calls"] - before) / len(queries)
    rec = np.mean([len(set(f) & set(g)) / max(1, len(g)) for f, g in zip(found, gt, strict=True)])
    lat.sort()
    return {
        "method": method,
        "ef": ef,
        "recall": round(float(rec), 4),
        "qps": round(len(queries) / (sum(lat) / 1000.0), 1),
        "p99_ms": round(lat[int(len(lat) * 0.99)], 2),
        "dist_calls": round(calls, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, default=20_000)
    ap.add_argument("--queries", type=int, default=200)
    ap.add_argument("--methods", default="traverse,scan")
    ap.add_argument("--cache", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    import h5py

    with h5py.File(args.data) as f:
        data = np.asarray(f["train"][: args.n], dtype=np.float32)
        queries = np.asarray(f["test"][: args.queries], dtype=np.float32)
    idx = build(data, args.cache)
    rng = np.random.default_rng(0)
    all_masks = masks(data, rng)

    rows = []
    for ftype, per_s in all_masks.items():
        for s, mask in per_s.items():
            gt = [truth(data, q, mask) for q in queries]
            for method in args.methods.split(","):
                for ef in EFS if method != "scan" else (0,):
                    r = {"filter": ftype, "selectivity": s, "actual": round(float(mask.mean()), 4)}
                    r.update(run(method, idx, data, queries, mask, ef, gt))
                    rows.append(r)
                    print(
                        f"{ftype:8s} s={s:<6} {r['method']:9s} ef={ef:<4d} recall={r['recall']:.3f} "
                        f"qps={r['qps']:>8.1f} calls={r['dist_calls']:>8.1f}",
                        flush=True,
                    )
    if args.out:
        out = {
            "dataset": "sift-128-euclidean",
            "n": args.n,
            "queries": args.queries,
            "k": K,
            "rows": rows,
        }
        args.out.write_text(json.dumps(out, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
