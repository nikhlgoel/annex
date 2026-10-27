"""Reference proof search (Python), with switchable deliberate faults ("mutations").

Correct mode: per-dimension quantile cells (32 = 5 bits) with OPEN outer cells, so a value outside
the fitted range still lies in its cell; bounds and exact distances in float64; best-first
refinement 2 -> 3 -> 4 -> 5 bits -> exact.  Each mutation is a plausible implementation bug; the
audit checks that the verifier catches every one of them.
"""

from __future__ import annotations

import heapq

import numpy as np

MUTATIONS = (
    "none",
    "inflate_lb",
    "f32_arith",
    "stop_early",
    "cell_shift",
    "drift_clamp",
    "filter_shift",
    "ignore_mask",
)
LEVELS = (2, 3, 4, 5)


class ProofIndex:
    def __init__(self, fit: np.ndarray, mutation: str = "none"):
        assert mutation in MUTATIONS, mutation
        self.mut = mutation
        e = np.quantile(fit.astype(np.float64), np.linspace(0, 1, 33), axis=0).T.copy()
        if mutation == "drift_clamp":  # bug: closed outer cells fitted on the sample only
            e[:, 0], e[:, -1] = fit.min(0), fit.max(0)
        else:  # correct: open outer cells
            e[:, 0], e[:, -1] = -np.inf, np.inf
        self.edges = e

    def encode(self, X: np.ndarray) -> None:
        self.X = X
        d = X.shape[1]
        idx = np.empty(X.shape, dtype=np.int64)
        for j in range(d):
            idx[:, j] = np.clip(np.searchsorted(self.edges[j], X[:, j], side="right") - 1, 0, 31)
        self.idx = idx
        self.lo, self.hi = {}, {}
        for p in LEVELS:
            step = 1 << (5 - p)
            c = idx >> (5 - p)
            ed = self.edges[:, ::step]
            cc = c + 1 if (self.mut == "cell_shift" and p == 3) else c
            cc = np.minimum(cc, (1 << p) - 1)
            self.lo[p] = np.stack([ed[j][cc[:, j]] for j in range(d)], 1)
            self.hi[p] = np.stack([ed[j][cc[:, j] + 1] for j in range(d)], 1)

    def _lb(self, p, rows, q):
        dt = np.float32 if self.mut == "f32_arith" else np.float64
        qq = q.astype(dt)
        g = qq - np.clip(qq, self.lo[p][rows].astype(dt), self.hi[p][rows].astype(dt))
        lb = (g * g).sum(-1)
        return lb * 1.01 if self.mut == "inflate_lb" else lb

    def _exact(self, i, q):
        if self.mut == "f32_arith":
            diff = self.X[i].astype(np.float32) - q.astype(np.float32)
            return float(np.dot(diff, diff))
        diff = self.X[i].astype(np.float64) - q.astype(np.float64)
        return float(np.dot(diff, diff))

    def search(self, q: np.ndarray, k: int, eligible: np.ndarray):
        if self.mut == "filter_shift":
            eligible = np.roll(eligible, 1)
        if self.mut == "ignore_mask":
            eligible = np.ones_like(eligible)
        rows = np.flatnonzero(eligible)
        if len(rows) == 0:
            return [], [], {}
        lb2 = self._lb(2, rows, q)
        order = np.argsort(lb2, kind="stable")
        ptr, heap, out = 0, [], []
        stats = {3: 0, 4: 0, 5: 0, "exact": 0}
        while len(out) < min(k, len(rows)):
            nxt = lb2[order[ptr]] if ptr < len(rows) else np.inf
            if heap and heap[0][0] <= nxt:
                bound, level, i = heapq.heappop(heap)
            else:
                bound, level, i = float(nxt), 2, int(rows[order[ptr]])
                ptr += 1
            if level == "x" or level == 99:
                out.append((i, bound))
                continue
            if self.mut == "stop_early" and len(out) == k - 1:
                out.append((i, bound))  # bug: accept a bound as if it were the distance
                continue
            if level < 5:
                stats[level + 1] += 1
                heapq.heappush(
                    heap, (float(self._lb(level + 1, np.array([i]), q)[0]), level + 1, i)
                )
            else:
                stats["exact"] += 1
                heapq.heappush(heap, (self._exact(i, q), 99, i))
        return [i for i, _ in out], [b for _, b in out], stats
