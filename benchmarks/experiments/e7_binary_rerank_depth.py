"""E7: the industry default (1-bit sign quantisation + Hamming shortlist + float rerank).

How deep must the shortlist be so that every true top-10 is included (recall 1.0)? Bytes read
= n*d/8 + depth*4d. Compare with the proof search's bytes (E1). No guarantee is produced."""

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


path, n, nq, angular = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4] == "1"
X, Q = load(path, n, nq, angular)
n, d = X.shape
mu = X.mean(0)
B = (X - mu) > 0
depths99, depths100 = [], []
for q in Q:
    qb = (q - mu) > 0
    ham = (qb != B).sum(1)
    est = ham + 1e-6 * np.random.default_rng(0).random(n)  # random tie-break
    rank = np.empty(n, dtype=np.int64)
    rank[np.argsort(est)] = np.arange(n)
    truth = np.argsort(((X - q) ** 2).sum(1))[:10]
    r = np.sort(rank[truth])
    depths100.append(r[-1] + 1)
    depths99.append(r[8] + 1)  # depth to get 10/10 and 9/10
for name, ds in (("recall 0.9", depths99), ("recall 1.0", depths100)):
    ds = np.array(ds)
    med, p99 = np.median(ds), np.percentile(ds, 99)
    print(
        f"{path.split('/')[-1]} n={n}: shortlist depth for {name}: median {med:.0f}, p99 {p99:.0f}; "
        f"bytes at p99 depth {(n * d / 8 + p99 * 4 * d) / 1e6:.2f} MB (no proof)",
        flush=True,
    )
