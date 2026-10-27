"""H1b: data-adaptive (per-dimension quantile) cells vs uniform cells; progressive bytes touched."""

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
taus = []
for q in Q:
    dist = xn - 2 * X @ q + q @ q
    taus.append(np.partition(dist, 9)[9])


def edges_uniform(p):
    lo, hi = X.min(0), X.max(0)
    return np.linspace(lo, hi, (1 << p) + 1).T  # d x (cells+1)


def edges_quantile(p):
    qs = np.linspace(0, 1, (1 << p) + 1)
    e = np.quantile(X, qs, axis=0).T.copy()
    e[:, 0] = X.min(0)
    e[:, -1] = X.max(0)
    return e


def survivors(edges):
    cells = edges.shape[1] - 1
    idx = np.empty_like(X, dtype=np.int32)
    for j in range(d):
        idx[:, j] = np.clip(np.searchsorted(edges[j], X[:, j], side="right") - 1, 0, cells - 1)
    a = np.take_along_axis(edges, idx.T, axis=1).T
    b = np.take_along_axis(edges, idx.T + 1, axis=1).T
    out = []
    for q, tau in zip(Q, taus, strict=True):
        g = q - np.clip(q, a, b)
        out.append(((g * g).sum(1) <= tau + 1e-9).mean())
    return float(np.mean(out))


for name, fn in (("uniform", edges_uniform), ("quantile", edges_quantile)):
    s = {p: survivors(fn(p)) for p in (1, 2, 3, 4, 5)}
    # progressive cost: read planes in pairs of bits; survivors of level p continue to p+1; finally float32
    bytes_touched = n * 2 * d / 8 + sum(s[p] * n * d / 8 for p in (2, 3, 4)) + s[5] * n * d * 4
    print(
        f"{name:9s} " + "  ".join(f"{p}b:{v * 100:6.2f}%" for p, v in s.items()),
        f"| progressive bytes/query = {bytes_touched / 1e6:6.2f} MB  vs float32 scan {n * d * 4 / 1e6:6.1f} MB  ({n * d * 4 / bytes_touched:4.1f}x less)",
    )
