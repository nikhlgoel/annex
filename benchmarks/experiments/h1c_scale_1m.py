"""H1c: does the refinement fraction hold (or shrink) at 1M vectors?"""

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
xn = (X**2).sum(1)
taus = [np.partition(xn - 2 * X @ q + q @ q, 9)[9] for q in Q]
qs = np.linspace(0, 1, 33)
E = np.quantile(X[np.random.default_rng(0).choice(n, 100000, replace=False)], qs, axis=0).T.astype(
    np.float32
)
E[:, 0] = np.minimum(E[:, 0], X.min(0))
E[:, -1] = np.maximum(E[:, -1], X.max(0))
idx5 = np.empty((n, d), dtype=np.uint8)
for j in range(d):
    idx5[:, j] = np.clip(np.searchsorted(E[j], X[:, j], side="right") - 1, 0, 31)
for p in (2, 3, 4):
    step = 1 << (5 - p)
    c = (idx5 >> (5 - p)).astype(np.int64)
    Ed = E[:, ::step]  # edges at p bits
    surv = []
    for q, tau in zip(Q, taus, strict=True):
        lb = np.zeros(n, dtype=np.float32)
        for j in range(d):
            a = Ed[j][c[:, j]]
            b = Ed[j][c[:, j] + 1]
            g = q[j] - np.clip(q[j], a, b)
            lb += g * g
        surv.append((lb <= tau + 1e-9).mean())
    print(
        f"n={n} {p} bits/dim (quantile cells): {np.mean(surv) * 100:.3f}% of vectors need refinement ({np.mean(surv) * n:.0f})",
        flush=True,
    )
