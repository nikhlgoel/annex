"""H1: how much of a collection must be refined to *prove* the exact top-10,
when only the leading p bits per (rotated) dimension are read?"""

import sys

import h5py
import numpy as np

path, n, nq, angular = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4] == "1"
f = h5py.File(path)
X = np.asarray(f["train"][:n], dtype=np.float32)
Q = np.asarray(f["test"][:nq], dtype=np.float32)
if angular:
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
d = X.shape[1]
rng = np.random.default_rng(0)
R, _ = np.linalg.qr(rng.normal(size=(d, d)))
for rot in (False, True):
    Xr = X @ R if rot else X
    Qr = Q @ R if rot else Q
    lo = Xr.min(0)
    hi = Xr.max(0)
    span = np.maximum(hi - lo, 1e-12)
    codes8 = np.clip(((Xr - lo) / span * 256).astype(np.int32), 0, 255)  # 8-bit cell index
    xn = (Xr**2).sum(1)
    res = {}
    for p in (1, 2, 3, 4, 6, 8):
        c = codes8 >> (8 - p)
        w = span / (1 << p)
        a = lo + c * w
        b = a + w
        surv = []
        for qi in range(nq):
            q = Qr[qi]
            dist = xn - 2 * Xr @ q + q @ q
            tau = np.partition(dist, 9)[9]
            g = q - np.clip(q, a, b)
            lb = (g * g).sum(1)
            surv.append((lb <= tau + 1e-9).mean())
        res[p] = float(np.mean(surv))
    print(f"rotation={rot}: fraction of collection that must be refined to certify exact top-10:")
    for p, v in res.items():
        print(
            f"   {p} bits/dim ({p * d // 8:4d} B/vector, {p * d / (32 * d):.3f} of float32): {v * 100:7.3f}%   -> {v * n:9.1f} vectors"
        )
