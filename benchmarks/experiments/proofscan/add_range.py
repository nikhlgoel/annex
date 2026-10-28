"""Add range.f64 (per-dimension min and max of the rotated data) to a directory prepared before
prep.py wrote it. Any computation of the rotated coordinates is within the guard w_data of the exact
values, and the bounds that use the range widen it by w_data, so recomputing it here is sound.

    python add_range.py <prepared dir> [...]
"""

import json
import sys
from pathlib import Path

import numpy as np

for arg in sys.argv[1:]:
    d_dir = Path(arg)
    meta = json.loads((d_dir / "meta.json").read_text())
    n, d = meta["n"], meta["d"]
    X = np.fromfile(d_dir / "vectors.f32", dtype=np.float32).reshape(n, d)
    R = np.fromfile(d_dir / "rotation.f64").reshape(d, d)
    mu = np.fromfile(d_dir / "mean.f64")
    lo, hi = np.full(d, np.inf), np.full(d, -np.inf)
    for s in range(0, n, 200_000):
        Y = (X[s : s + 200_000].astype(np.float64) - mu) @ R
        lo, hi = np.minimum(lo, Y.min(0)), np.maximum(hi, Y.max(0))
    np.stack([lo, hi], 1).astype(np.float64).tofile(d_dir / "range.f64")
    print(d_dir.name, "range written")
