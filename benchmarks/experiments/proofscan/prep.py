"""Prepare a dataset for the Rust proof-search prototype.

Fits (on a sample) a PCA rotation and a per-dimension bit allocation (reverse water-filling) for a
schedule of levels, builds dyadic quantile cell grids with OPEN outer cells, encodes every vector,
packs level 1 into 4-bit groups for the SIMD first pass, and writes little-endian raw files.

    python prep.py --data sift.hdf5 --kind hdf5-l2 --n 1000000 --out DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

LEVEL_BUDGETS = (1.0, 2.0, 3.0, 4.0)  # average bits per dimension at each level (cumulative)
MAXB = 8


def load(args):
    if args.kind.startswith("hdf5"):
        import h5py

        f = h5py.File(args.data)
        X = np.asarray(f["train"][: args.n], dtype=np.float32)
        Q = np.asarray(f["test"][: args.queries], dtype=np.float32)
        gt = np.asarray(f["neighbors"][: args.queries]) if args.n >= len(f["train"]) else None
        if args.kind == "hdf5-angular":
            X /= np.linalg.norm(X, axis=1, keepdims=True)
            Q /= np.linalg.norm(Q, axis=1, keepdims=True)
        return X, Q, gt
    if args.kind == "npy":
        X = np.load(args.data)[: args.n].astype(np.float32)
        Q = np.load(args.data.replace("_docs", "_queries"))[: args.queries].astype(np.float32)
        return X, Q, None
    if args.kind == "parquet":
        import pyarrow.parquet as pq

        cols = []
        for p in sorted(Path(args.data).glob("*.parquet")):
            t = pq.read_table(p)
            col = [c for c in t.column_names if "embedding" in c][0]
            arr = t.column(col).combine_chunks()
            dim = len(arr[0])
            cols.append(
                arr.flatten().to_numpy(zero_copy_only=False).astype(np.float32).reshape(-1, dim)
            )
        A = np.concatenate(cols)
        rng = np.random.default_rng(0)
        perm = rng.permutation(len(A))
        Q = A[perm[: args.queries]]
        X = A[perm[args.queries :]][: args.n]
        if args.dims:
            X, Q = X[:, : args.dims], Q[:, : args.dims]
            X /= np.linalg.norm(X, axis=1, keepdims=True)
            Q /= np.linalg.norm(Q, axis=1, keepdims=True)
        return X, Q, None
    raise SystemExit(args.kind)


def waterfill(var, budget, maxb=MAXB):
    lo, hi = 1e-30, float(var.max()) * 4
    for _ in range(200):
        th = (lo * hi) ** 0.5
        b = np.clip(np.floor(0.5 * np.log2(var / th) + 0.5), 0, maxb)
        if b.sum() > budget:
            lo = th
        else:
            hi = th
    return np.clip(np.floor(0.5 * np.log2(var / hi) + 0.5), 0, maxb).astype(np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--kind", required=True)
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--queries", type=int, default=200)
    ap.add_argument("--dims", type=int, default=0, help="truncate (Matryoshka) and renormalise")
    ap.add_argument("--no-pca", action="store_true")
    ap.add_argument(
        "--levels", default="1,2,3,4", help="cumulative average bits per dimension per level"
    )
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    X, Q, gt = load(args)
    n, d = X.shape
    budgets = [float(x) for x in args.levels.split(",")]
    rng = np.random.default_rng(0)
    sample = X[rng.choice(n, min(n, 100_000), replace=False)].astype(np.float64)
    mu = sample.mean(0)
    if args.no_pca or len(sample) < 2 or d < 2:
        R = np.eye(
            d
        )  # degenerate scopes: no model to fit (the engine should use a plain exact scan)
    else:
        w, V = np.linalg.eigh(np.atleast_2d(np.cov((sample - mu).T)))
        R = V[:, ::-1].copy()
    Ys = (sample - mu) @ R
    var = (Ys.var(0) if len(Ys) > 1 else np.ones(d)) + 1e-30
    # level 1 is packed into 4-bit SIMD groups, so no dimension may exceed 4 bits there
    bits = np.stack([waterfill(var, b * d, 4 if i == 0 else MAXB) for i, b in enumerate(budgets)])
    bits = np.maximum.accumulate(bits, axis=0)
    bmax = bits[-1]
    # dyadic quantile grid per dimension with 2^bmax cells; open outer edges
    edges = np.full((d, (1 << MAXB) + 1), np.nan)
    for j in range(d):
        c = 1 << bmax[j]
        e = np.quantile(Ys[:, j], np.linspace(0, 1, c + 1))
        e[0], e[-1] = -np.inf, np.inf
        edges[j, : c + 1] = e
    # encode all vectors (rotated) in chunks
    codes = np.empty((n, d), dtype=np.uint8)
    # range of each rotated coordinate: closes the open outer cells for inner-product bounds
    rlo, rhi = np.full(d, np.inf), np.full(d, -np.inf)
    for s in range(0, n, 200_000):
        Y = (X[s : s + 200_000].astype(np.float64) - mu) @ R
        rlo, rhi = np.minimum(rlo, Y.min(0)), np.maximum(rhi, Y.max(0))
        for j in range(d):
            c = 1 << bmax[j]
            codes[s : s + 200_000, j] = np.clip(
                np.searchsorted(edges[j, : c + 1], Y[:, j], side="right") - 1, 0, c - 1
            )
    # level-1 4-bit groups: first-fit decreasing over dims with level-1 bits > 0
    b1 = bits[0]
    assert b1.max() <= 4, "level-1 bits must fit a 4-bit group"
    order = sorted([j for j in range(d) if b1[j] > 0], key=lambda j: -b1[j])
    groups: list[list[int]] = []
    room: list[int] = []
    for j in order:
        for gi in range(len(groups)):
            if room[gi] >= b1[j]:
                groups[gi].append(j)
                room[gi] -= b1[j]
                break
        else:
            groups.append([j])
            room.append(4 - b1[j])
    G = len(groups) + (len(groups) % 2)  # even number of groups for the AVX2 kernel
    while len(groups) < G:
        groups.append([])
    npad = (n + 31) // 32 * 32
    gcode = np.zeros((npad, G), dtype=np.uint8)
    for gi, dims in enumerate(groups):
        shift = 0
        for j in dims:
            top = (codes[:, j] >> (bmax[j] - b1[j])).astype(np.uint8)
            gcode[:n, gi] |= (top.astype(np.int64) << shift).astype(np.uint8)
            shift += b1[j]
    # fastscan layout: blocks of 32; per group 16 bytes; byte t = code(v t) | code(v t+16) << 4
    blk = gcode.reshape(npad // 32, 32, G).transpose(0, 2, 1)  # blocks x G x 32
    packed = (blk[:, :, :16] | (blk[:, :, 16:] << 4)).astype(np.uint8)
    packed.tofile(out / "pass1.u8")
    codes.tofile(out / "codes.u8")
    X.astype(np.float32).tofile(out / "vectors.f32")
    Q.astype(np.float32).tofile(out / "queries.f32")
    R.astype(np.float64).tofile(out / "rotation.f64")
    mu.astype(np.float64).tofile(out / "mean.f64")
    np.stack([rlo, rhi], 1).astype(np.float64).tofile(out / "range.f64")
    np.nan_to_num(edges, nan=0.0, posinf=np.inf, neginf=-np.inf).astype(np.float64).tofile(
        out / "edges.f64"
    )
    bits.astype(np.uint8).tofile(out / "bits.u8")
    gdims = np.full((G, 4), -1, dtype=np.int32)
    for gi, dims in enumerate(groups):
        gdims[gi, : len(dims)] = dims
    gdims.tofile(out / "groups.i32")
    if gt is not None:
        np.asarray(gt[:, :10], dtype=np.int32).tofile(out / "gt10.i32")
    # rigorous floating-point guard inputs (docs/framework/PROVE.md, numerical soundness): every rotated
    # coordinate computed here is within g * |x - mu| * max_j |R[:, j]| of its exact value, with
    # g = (d+1)u / (1 - (d+1)u), u = 2^-53, whatever the summation order or FMA use.
    u = 2.0**-53
    gam = (d + 1) * u / (1 - (d + 1) * u)
    max_dev = 0.0
    for s0 in range(0, n, 200_000):
        dv = np.linalg.norm(X[s0 : s0 + 200_000].astype(np.float64) - mu, axis=1)
        if len(dv):
            max_dev = max(max_dev, float(dv.max()))
    guard = {
        "gamma": gam,
        "max_dev": max_dev * (1 + 1e-9),
        "colnorm_max": float(np.linalg.norm(R, axis=0).max()) * (1 + 1e-12),
        "orth_defect": float(np.linalg.norm(R.T @ R - np.eye(d))) * 2 + 1e-15,
    }
    meta = {
        "guard": guard,
        "n": int(n),
        "npad": int(npad),
        "d": int(d),
        "groups": int(G),
        "levels": len(budgets),
        "budgets": budgets,
        "maxb": MAXB,
        "queries": int(len(Q)),
        "level_bits_total": bits.sum(1).tolist(),
        "has_gt": gt is not None,
    }
    (out / "meta.json").write_text(json.dumps(meta))
    print(json.dumps(meta))
    print(
        "level-1 bits per dim histogram:",
        np.bincount(b1, minlength=5).tolist(),
        "| final bits histogram:",
        np.bincount(bmax, minlength=MAXB + 1).tolist(),
    )


if __name__ == "__main__":
    main()
