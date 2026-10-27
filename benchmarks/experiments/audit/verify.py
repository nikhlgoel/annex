"""Independent verifier for exact k-nearest-neighbour answers.

It never imports the search code. Given the data, the eligibility mask (filters, deletes) and a
claimed answer (ids and distances), it checks, in float64:

  1. the answer has min(k, #eligible) entries, distinct, in range, all eligible;
  2. each claimed distance matches the float64 recomputation (relative 1e-5);
  3. the kNN property: no eligible vector outside the answer is strictly closer than the
     farthest vector inside it (ties at the boundary are allowed, by definition).

Property 3 is the definition of a correct answer, so it does not depend on any reference
implementation agreeing with the search.
"""

from __future__ import annotations

import numpy as np

REL = 1e-9  # tolerance for ties in float64 (relative)


def d64(X: np.ndarray, q: np.ndarray, chunk: int = 500_000) -> np.ndarray:
    q = q.astype(np.float64)
    out = np.empty(len(X), dtype=np.float64)
    for s in range(0, len(X), chunk):
        diff = X[s : s + chunk].astype(np.float64) - q
        out[s : s + chunk] = np.einsum("ij,ij->i", diff, diff)
    return out


def check(X, eligible, q, k, ids, dists) -> list[str]:
    """Return a list of violations (empty when the answer is correct)."""
    errs: list[str] = []
    ids = np.asarray(ids, dtype=np.int64)
    n_elig = int(eligible.sum())
    want = min(k, n_elig)
    if len(ids) != want:
        errs.append(f"size {len(ids)} != {want}")
    if len(set(ids.tolist())) != len(ids):
        errs.append("duplicate ids")
    if len(ids) and (ids.min() < 0 or ids.max() >= len(X)):
        errs.append("id out of range")
        return errs
    if len(ids) and not eligible[ids].all():
        errs.append(f"{int((~eligible[ids]).sum())} ineligible ids returned")
    true = d64(X, q)
    if len(ids):
        claimed = np.asarray(dists, dtype=np.float64)
        bad = ~np.isclose(claimed, true[ids], rtol=1e-5, atol=1e-9)
        if bad.any():
            errs.append(f"{int(bad.sum())} claimed distances wrong")
        worst_in = true[ids].max()
        outside = eligible.copy()
        outside[ids] = False
        if outside.any():
            best_out = true[outside].min()
            if best_out < worst_in * (1 - REL) - 1e-12:
                errs.append(f"missed a closer vector: {best_out:.9g} < {worst_in:.9g}")
    return errs
