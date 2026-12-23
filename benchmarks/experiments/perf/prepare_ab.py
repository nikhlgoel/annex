"""Alternating A/B of `Collection._prepare` before and after the norms were fused (T116).

The old version is a frozen copy of the logic with three norm computations. Each round times both on the same
vectors, alternating which goes first; reports the per-call time and the paired ratio over the rounds.
"""

import statistics
import sys
import tempfile
import time

import numpy as np

from annex import Database
from annex.db import UNIT_TOLERANCE
from annex.util.math import NORM_FLOOR, check_normalizable, l2_normalize, validate_vector

CALLS = 20000
ROUNDS = 11


def old_prepare(col, vector):
    vec = validate_vector(vector, col.config.dim, col.config.dtype)
    if not col.metric.normalizes:
        return vec
    check_normalizable(vec)
    norm = float(np.sqrt(np.dot(vec.astype(np.float64), vec.astype(np.float64))))
    if abs(norm - 1.0) <= UNIT_TOLERANCE:
        return vec
    return l2_normalize(vec)


def per_call(fn, col, vecs):
    t0 = time.perf_counter()
    for i in range(CALLS):
        fn(col, vecs[i % len(vecs)])
    return (time.perf_counter() - t0) / CALLS * 1e6


def main():
    assert NORM_FLOOR
    rng = np.random.RandomState(1)
    with tempfile.TemporaryDirectory() as d:
        db = Database(d)
        for dim in (64, 384):
            col = db.create_collection(f"c{dim}", dim=dim, index="flat", metric="cosine")
            raw = [(rng.normal(size=dim) * 3).astype(np.float32) for _ in range(64)]
            unit = [(v / np.float32(np.linalg.norm(v))).astype(np.float32) for v in raw]
            for label, vecs in (("not unit (normalised)", raw), ("already unit", unit)):
                for v in vecs[:8]:
                    a, b = old_prepare(col, v), col._prepare(v)
                    assert a.tobytes() == b.tobytes() and a.dtype == b.dtype
                ratios, olds, news = [], [], []
                for r in range(ROUNDS):
                    first_old = r % 2 == 0
                    if first_old:
                        o = per_call(old_prepare, col, vecs)
                        n = per_call(lambda c, v: c._prepare(v), col, vecs)
                    else:
                        n = per_call(lambda c, v: c._prepare(v), col, vecs)
                        o = per_call(old_prepare, col, vecs)
                    olds.append(o)
                    news.append(n)
                    ratios.append(o / n)
                print(
                    f"dim {dim:4d} {label:22s} old {statistics.median(olds):6.2f} us  new {statistics.median(news):6.2f} us"
                    f"  old/new median {statistics.median(ratios):.3f}  min {min(ratios):.3f}  max {max(ratios):.3f}"
                )
    return 0


if __name__ == "__main__":
    sys.exit(main())
