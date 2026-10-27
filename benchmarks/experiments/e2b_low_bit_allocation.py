"""E2: PCA rotation + rate-distortion bit allocation (more bits where variance is) vs uniform bits.

Same total bit budget per vector. Reports the fraction of vectors whose lower bound does not
exclude them from the exact top-10 (lower is better)."""

import sys

import h5py
import numpy as np


def load(path, n, nq, angular):
    if path.endswith(".npy"):
        return np.load(path)[:n].astype(np.float32), np.load(path.replace("_docs", "_queries"))[
            :nq
        ].astype(np.float32)
    f = h5py.File(path)
    X = np.asarray(f["train"][:n], dtype=np.float32)
    Q = np.asarray(f["test"][:nq], dtype=np.float32)
    if angular:
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    return X, Q


def survivors(X, Q, taus, bits):
    n, d = X.shape
    a = np.empty_like(X)
    b = np.empty_like(X)
    for j in range(d):
        cells = 1 << int(bits[j])
        e = np.quantile(X[:, j], np.linspace(0, 1, cells + 1))
        e[0] = X[:, j].min()
        e[-1] = X[:, j].max()
        c = np.clip(np.searchsorted(e, X[:, j], side="right") - 1, 0, cells - 1)
        a[:, j] = e[c]
        b[:, j] = e[c + 1]
    s = []
    for q, tau in zip(Q, taus, strict=True):
        g = q - np.clip(q, a, b)
        s.append(((g * g).sum(1) <= tau + 1e-7).mean())
    return float(np.mean(s))


def alloc(var, budget, maxb=8):
    # reverse water-filling: b_j = 0.5*log2(var_j / theta), integer, sum = budget
    lo, hi = 1e-12, float(var.max())
    for _ in range(100):
        th = (lo * hi) ** 0.5
        b = np.clip(np.floor(0.5 * np.log2(var / th) + 0.5), 0, maxb)
        lo, hi = (th, hi) if b.sum() > budget else (lo, th)
    return np.clip(np.floor(0.5 * np.log2(var / hi) + 0.5), 0, maxb)


path, n, nq, angular = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4] == "1"
X, Q = load(path, n, nq, angular)
d = X.shape[1]
xn = (X**2).sum(1)
taus = [np.partition(xn - 2 * X @ q + q @ q, 9)[9] for q in Q]
mu = X.mean(0)
C = np.cov((X - mu)[:50000].T)
w, V = np.linalg.eigh(C)
V = V[:, ::-1]
w = w[::-1]
Xp = (X - mu) @ V
Qp = (Q - mu) @ V
for avg in [float(a) for a in sys.argv[5].split(",")]:
    budget = int(avg * d)
    u = survivors(X, Q, taus, np.full(d, max(1, int(avg))))
    up = u
    ba = alloc(np.maximum(w, 1e-12), budget)
    rd = survivors(Xp, Qp, taus, ba)
    print(
        f"{path.split('/')[-1]} {avg} bits/dim avg: uniform {u * 100:6.2f}% | PCA uniform {up * 100:6.2f}% | PCA + bit allocation {rd * 100:6.2f}% (bits used {int(ba.sum())}/{budget}, max {int(ba.max())})",
        flush=True,
    )
