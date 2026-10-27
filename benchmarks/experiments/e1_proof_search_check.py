"""E1: run the actual best-first multi-level proof search and check every answer against brute force.

Bounds from quantile cells read 2,3,4,5 bits per dimension, then float32. A candidate is refined one
level at a time, always popping the smallest current bound; a popped exact distance is final.
Reports violations (must be 0), refinements per level, and bytes read per query.
"""

import heapq
import sys

import h5py
import numpy as np


def load(path, n, nq, angular):
    if path.endswith(".npy"):
        X = np.load(path)[:n].astype(np.float32)
        Q = np.load(path.replace("_docs", "_queries"))[:nq].astype(np.float32)
        return X, Q
    f = h5py.File(path)
    X = np.asarray(f["train"][:n], dtype=np.float32)
    Q = np.asarray(f["test"][:nq], dtype=np.float32)
    if angular:
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    return X, Q


def main():
    path, n, nq, angular, k = (
        sys.argv[1],
        int(sys.argv[2]),
        int(sys.argv[3]),
        sys.argv[4] == "1",
        10,
    )
    X, Q = load(path, n, nq, angular)
    n, d = X.shape
    E = np.quantile(X, np.linspace(0, 1, 33), axis=0).T.astype(np.float32)
    E[:, 0] = X.min(0)
    E[:, -1] = X.max(0)
    idx5 = np.empty((n, d), dtype=np.int64)
    for j in range(d):
        idx5[:, j] = np.clip(np.searchsorted(E[j], X[:, j], side="right") - 1, 0, 31)
    levels = (2, 3, 4, 5)
    lo, hi = {}, {}
    for p in levels:
        step = 1 << (5 - p)
        c = idx5 >> (5 - p)
        Ed = E[:, ::step]
        lo[p] = (
            np.take_along_axis(Ed.T, c, axis=0)
            if False
            else np.stack([Ed[j][c[:, j]] for j in range(d)], 1)
        )
        hi[p] = np.stack([Ed[j][c[:, j] + 1] for j in range(d)], 1)

    def lb(p, i, q):
        g = q - np.clip(q, lo[p][i], hi[p][i])
        return float((g * g).sum())

    violations, refined = 0, dict.fromkeys((3, 4, 5, "exact"), 0)
    for q in Q:
        g = q - np.clip(q, lo[2], hi[2])
        lb2 = (g * g).sum(1)
        order = np.argsort(lb2)
        ptr = 0
        heap = []  # (bound, level_index, id); level_index 0..3 = bit levels, 4 = exact
        out = []
        while len(out) < k:
            nxt = lb2[order[ptr]] if ptr < n else np.inf
            if heap and heap[0][0] <= nxt:
                bound, li, i = heapq.heappop(heap)
            else:
                bound, li, i = float(nxt), 0, int(order[ptr])
                ptr += 1
            if li == 4:
                out.append((bound, i))
                continue
            if li < 3:
                p = levels[li + 1]
                refined[p] += 1
                heapq.heappush(heap, (lb(p, i, q), li + 1, i))
            else:
                refined["exact"] += 1
                heapq.heappush(heap, (float(((X[i] - q) ** 2).sum()), 4, i))
        truth = np.argsort(((X - q) ** 2).sum(1))[:k]
        td = np.sort(((X[truth] - q) ** 2).sum(1))
        od = np.sort([b for b, _ in out])
        if not np.allclose(td, od, rtol=1e-5, atol=1e-6):
            violations += 1
    nqs = len(Q)
    bytes_q = (
        n * 2 * d / 8
        + sum(refined[p] * d / 8 for p in (3, 4, 5)) / nqs
        + refined["exact"] * 4 * d / nqs
    )
    print(
        f"{path.split('/')[-1]} n={n} d={d}: violations={violations}/{nqs}; refinements/query "
        + ", ".join(f"{p}:{refined[p] / nqs:.0f}" for p in refined)
        + f"; bytes/query {bytes_q / 1e6:.2f} MB vs float32 scan {n * d * 4 / 1e6:.1f} MB ({n * d * 4 / bytes_q:.1f}x less)",
        flush=True,
    )


main()
