"""Write eligibility bitmaps (filters + deletions) for proofscan: little-endian bits, u64 words."""

import json
import sys
from pathlib import Path

import numpy as np

d_dir = Path(sys.argv[1])
meta = json.loads((d_dir / "meta.json").read_text())
n, d = meta["n"], meta["d"]
rng = np.random.default_rng(11)
words = meta["npad"] // 64 + 2


def save(name, m):
    bits = np.zeros(words * 64, dtype=np.uint8)
    bits[:n] = m
    np.packbits(bits, bitorder="little").tofile(d_dir / f"mask_{name}.u64")
    print(name, f"{m.mean():.5f}", int(m.sum()))


for s in (0.5, 0.1, 0.01, 0.001):
    save(f"uniform_{s}", rng.random(n) < s)
deleted = rng.random(n) < 0.1
save("uniform_0.1_minus_10pct_deleted", (rng.random(n) < 0.1) & ~deleted)
# regional: keep the ~1% of vectors nearest to a random point far from the queries (anti-correlated)
X = np.fromfile(d_dir / "vectors.f32", dtype=np.float32).reshape(n, d)
Q = np.fromfile(d_dir / "queries.f32", dtype=np.float32).reshape(-1, d)
qc = Q.mean(0)
far = X[np.argmax(((X[rng.choice(n, 20000, replace=False)] - qc) ** 2).sum(1))]
dist = ((X - far) ** 2).sum(1)
save("regional_far_0.01", dist <= np.quantile(dist, 0.01))
save("exactly_7", np.isin(np.arange(n), rng.choice(n, 7, replace=False)))
