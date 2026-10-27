"""H2: can partition-level bounds skip whole regions while still certifying exact top-10?"""

import sys

import h5py
import numpy as np

path, n, nq, angular, C = (
    sys.argv[1],
    int(sys.argv[2]),
    int(sys.argv[3]),
    sys.argv[4] == "1",
    int(sys.argv[5]),
)
f = h5py.File(path)
X = np.asarray(f["train"][:n], dtype=np.float32)
Q = np.asarray(f["test"][:nq], dtype=np.float32)
if angular:
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
rng = np.random.default_rng(0)
cent = X[rng.choice(n, C, replace=False)].copy()
xn = (X**2).sum(1)
for _ in range(12):
    lab = ((cent**2).sum(1)[None, :] - 2 * X @ cent.T).argmin(1)
    for c in range(C):
        m = lab == c
        if m.any():
            cent[c] = X[m].mean(0)
lab = ((cent**2).sum(1)[None, :] - 2 * X @ cent.T).argmin(1)
sizes = np.bincount(lab, minlength=C)
rad = np.zeros(C)
bmin = np.zeros((C, X.shape[1]))
bmax = np.zeros((C, X.shape[1]))
for c in range(C):
    m = X[lab == c]
    rad[c] = np.sqrt(((m - cent[c]) ** 2).sum(1).max())
    bmin[c], bmax[c] = m.min(0), m.max(0)
ball, box = [], []
for q in Q:
    dist = xn - 2 * X @ q + q @ q
    tau = np.partition(dist, 9)[9]
    dc = np.sqrt(((cent - q) ** 2).sum(1))
    lb_ball = np.maximum(0, dc - rad) ** 2
    g = q - np.clip(q, bmin, bmax)
    lb_box = (g * g).sum(1)
    ball.append(sizes[lb_ball <= tau].sum() / n)
    box.append(sizes[np.maximum(lb_ball, lb_box) <= tau].sum() / n)
print(
    f"{C} partitions: vectors in partitions that cannot be ruled out -> ball bound {np.mean(ball) * 100:.1f}%, ball+box {np.mean(box) * 100:.1f}%  (median {np.median(box) * 100:.1f}%, p90 {np.percentile(box, 90) * 100:.1f}%)"
)
