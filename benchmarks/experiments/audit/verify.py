"""Independent verifier for exact k-nearest-neighbour answers.

It never imports the search code. Given the data, the eligibility mask (filters, deletes) and a
claimed answer (ids and distances), it checks, in float64:

  1. the answer has min(k, #eligible) entries, distinct, in range, all eligible;
  2. each claimed distance matches the float64 recomputation (relative 1e-5);
  3. the kNN property: no eligible vector outside the answer is strictly closer than the
     farthest vector inside it (ties at the boundary are allowed, by definition).

With a radius r2 (squared L2) the answer is the k nearest eligible vectors within r2, or all of
them when k is None: every returned vector must lie within r2, and a short answer must hold every
eligible vector strictly inside r2.

Property 3 is the definition of a correct answer, so it does not depend on any reference
implementation agreeing with the search.
"""

from __future__ import annotations

import numpy as np

REL = 1e-9  # tolerance for ties in float64 (relative)
# A float64 sum of d non-negative terms is within d*u of its real value in ANY order, so squared
# distances are compared with a purely relative tolerance: an absolute slack would hide errors on
# tiny-scale data and make exact zeros (duplicates) look like boundary ties.


def d64(X: np.ndarray, q: np.ndarray, chunk: int = 500_000) -> np.ndarray:
    q = q.astype(np.float64)
    out = np.empty(len(X), dtype=np.float64)
    for s in range(0, len(X), chunk):
        diff = X[s : s + chunk].astype(np.float64) - q
        out[s : s + chunk] = np.einsum("ij,ij->i", diff, diff)
    return out


def check(X, eligible, q, k, ids, dists, r2=None) -> list[str]:
    """Return a list of violations (empty when the answer is correct)."""
    errs: list[str] = []
    ids = np.asarray(ids, dtype=np.int64)
    limit = len(X) if k is None else k
    if r2 is None and len(ids) != min(limit, int(eligible.sum())):
        errs.append(f"size {len(ids)} != {min(limit, int(eligible.sum()))}")
    if len(ids) > limit:
        errs.append(f"size {len(ids)} > k = {limit}")
    if len(set(ids.tolist())) != len(ids):
        errs.append("duplicate ids")
    if len(ids) and (ids.min() < 0 or ids.max() >= len(X)):
        errs.append("id out of range")
        return errs
    if len(ids) and not eligible[ids].all():
        errs.append(f"{int((~eligible[ids]).sum())} ineligible ids returned")
    true = d64(X, q)
    returned = np.zeros(len(X), bool)
    returned[ids] = True
    if r2 is not None:
        far = true[ids] * (1 - REL) > r2
        if far.any():
            errs.append(f"{int(far.sum())} returned vectors outside the radius")
        strict = eligible & (true * (1 + REL) <= r2)
        if len(ids) < limit and (strict & ~returned).any():
            errs.append(
                f"short answer misses {int((strict & ~returned).sum())} vectors inside the radius"
            )
    if len(ids):
        claimed = np.asarray(dists, dtype=np.float64)
        bad = ~np.isclose(claimed, true[ids], rtol=1e-5, atol=0)
        if bad.any():
            errs.append(f"{int(bad.sum())} claimed distances wrong")
        worst_in = true[ids].max()
        outside = eligible & ~returned
        if outside.any():
            best_out = true[outside].min()
            if best_out < worst_in * (1 - REL):
                errs.append(f"missed a closer vector: {best_out:.9g} < {worst_in:.9g}")
    return errs


def max_norm(X, chunk: int = 500_000) -> float:
    return float(
        max(
            np.sqrt((X[s : s + chunk].astype(np.float64) ** 2).sum(1).max())
            for s in range(0, len(X), chunk)
        )
    )


def check_ip(X, eligible, q, k, ids, scores, min_ip=None, xmax=None) -> list[str]:
    """Inner-product version of check: the k eligible vectors with the largest <x, q> (at least
    min_ip when given; k None = no limit). Ties and rounding are judged on the scale |q| max|x|;
    pass xmax (max |x|) to avoid recomputing it per query."""
    errs: list[str] = []
    ids = np.asarray(ids, dtype=np.int64)
    limit = len(X) if k is None else k
    if min_ip is None and len(ids) != min(limit, int(eligible.sum())):
        errs.append(f"size {len(ids)} != {min(limit, int(eligible.sum()))}")
    if len(ids) > limit:
        errs.append(f"size {len(ids)} > k = {limit}")
    if len(set(ids.tolist())) != len(ids):
        errs.append("duplicate ids")
    if len(ids) and (ids.min() < 0 or ids.max() >= len(X)):
        errs.append("id out of range")
        return errs
    if len(ids) and not eligible[ids].all():
        errs.append(f"{int((~eligible[ids]).sum())} ineligible ids returned")
    q64 = q.astype(np.float64)
    true = np.empty(len(X), dtype=np.float64)
    for s in range(0, len(X), 500_000):
        true[s : s + 500_000] = X[s : s + 500_000].astype(np.float64) @ q64
    if xmax is None:
        xmax = max_norm(X)
    tol = REL * float(np.sqrt((q64**2).sum()) * xmax) + 1e-12
    returned = np.zeros(len(X), bool)
    returned[ids] = True
    if min_ip is not None:
        low = true[ids] < min_ip - tol
        if low.any():
            errs.append(f"{int(low.sum())} returned vectors below min_ip")
        strict = eligible & (true > min_ip + tol)
        if len(ids) < limit and (strict & ~returned).any():
            errs.append(
                f"short answer misses {int((strict & ~returned).sum())} vectors above min_ip"
            )
    if len(ids):
        claimed = np.asarray(scores, dtype=np.float64)
        bad = np.abs(claimed - true[ids]) > 1e-5 * np.abs(true[ids]) + 1e3 * tol
        if bad.any():
            errs.append(f"{int(bad.sum())} claimed scores wrong")
        worst_in = true[ids].min()
        outside = eligible & ~returned
        if outside.any():
            best_out = true[outside].max()
            if best_out > worst_in + tol:
                errs.append(f"missed a better vector: {best_out:.12g} > {worst_in:.12g}")
    return errs
