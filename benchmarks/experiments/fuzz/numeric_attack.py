"""Targeted attack on the floating-point guard.

Distance-zero queries (the query is a stored vector) make any relative safety factor useless; duplicated
vectors put quantile cell edges exactly on data values; mixed scales make the rotation's rounding error
(about (d+1) * 2^-53 * |x - mu|) large relative to small-magnitude edges, where a fixed absolute guard is tiny.
Writes datasets for prep.py (kind npy)."""

import sys
from pathlib import Path

import numpy as np

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(5)
for name, d, big, small in (
    ("mixed_1e6_1e-3_d128", 128, 1e6, 1e-3),
    ("mixed_1e8_1e-6_d512", 512, 1e8, 1e-6),
    ("mixed_1e4_1e-2_d1024", 1024, 1e4, 1e-2),
):
    scale = np.where(np.arange(d) % 2 == 0, big, small)
    base = rng.standard_normal((400, d)) * scale
    X = base[np.repeat(np.arange(400), 10)]  # every vector 10 times: edges land on data values
    Q = np.concatenate([base[:30], base[30:40] + rng.standard_normal((10, d)) * scale * 1e-9])
    np.save(out / f"{name}_docs.npy", X.astype(np.float32))
    np.save(out / f"{name}_queries.npy", Q.astype(np.float32))
    print(name, X.shape, Q.shape)

# Cancellation: rank-1/rank-3 data at scale 1e6, so every low-variance rotated direction is computed by
# cancelling huge terms; duplicates put edges on data values; distance-zero queries remove any slack.
for name, d, rank in (("cancel_rank1_d256", 256, 1), ("cancel_rank3_d1024", 1024, 3)):
    U = rng.standard_normal((rank, d))
    base = (rng.standard_normal((400, rank)) @ U) * 1e6 + 1e6
    X = base[np.repeat(np.arange(400), 10)]
    Q = np.concatenate([base[:30], base[30:40]])
    np.save(out / f"{name}_docs.npy", X.astype(np.float32))
    np.save(out / f"{name}_queries.npy", Q.astype(np.float32))
    print(name, X.shape, Q.shape)
