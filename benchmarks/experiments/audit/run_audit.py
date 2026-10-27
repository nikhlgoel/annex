"""Zero-trust audit: adversarial datasets x filters x queries x deliberate faults.

The correct implementation must produce zero violations; every deliberate fault must be caught
on at least one case. A fault that is never caught means the test suite is too weak.
"""

from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from refsearch import MUTATIONS, ProofIndex  # noqa: E402
from verify import check  # noqa: E402

rng = np.random.default_rng(7)
K = 10


def datasets(sift_path, glove_path, quora_npy):
    s = h5py.File(sift_path)
    sift = np.asarray(s["train"][:20000], np.float32)
    sq = np.asarray(s["test"][:30], np.float32)
    g = h5py.File(glove_path)
    glove = np.asarray(g["train"][:20000], np.float32)
    glove /= np.linalg.norm(glove, axis=1, keepdims=True)
    gq = np.asarray(g["test"][:30], np.float32)
    gq /= np.linalg.norm(gq, axis=1, keepdims=True)
    quora = np.load(quora_npy)[:20000]
    qq = np.load(quora_npy.replace("_docs", "_queries"))[:30]
    out = {
        "sift20k": (sift, sift, sq),
        "glove20k": (glove, glove, gq),
        "text384_20k": (quora, quora, qq),
    }
    base = sift[:5000]
    dup = np.concatenate(
        [
            base,
            base[rng.integers(0, 5000, 5000)],
            base[rng.integers(0, 5000, 5000)] + rng.normal(0, 1e-3, (5000, 128)).astype(np.float32),
        ]
    )
    out["duplicates"] = (dup, dup, np.concatenate([sq[:20], dup[:10]]))
    fitd = sift[:10000]
    e = np.quantile(fitd, np.linspace(0, 1, 33), axis=0).T
    snap = fitd.copy()
    for j in range(128):
        snap[:, j] = e[j][np.abs(snap[:, j][:, None] - e[j][None, :]).argmin(1)]
    out["on_cell_edges"] = (snap, snap, np.concatenate([sq[:20], snap[:10]]))
    drift = np.concatenate([fitd, sift[10000:20000] * 1.6 + 25.0])
    out["drift"] = (fitd, drift, np.concatenate([sq[:20], drift[-10:], drift[-10:] * 1.3]))
    out["tiny_n5"] = (sift[:5], sift[:5], sq[:10])
    return out


def queries_extra(X, Q):
    far = Q[:3] * 10.0
    zero = np.zeros((1, X.shape[1]), np.float32)
    pts = X[rng.integers(0, len(X), 5)]
    return np.concatenate([Q, far, zero, pts]).astype(np.float32)


def masks(n):
    m = {"all": np.ones(n, bool)}
    m["s=0.1"] = rng.random(n) < 0.1
    m["s=0.002"] = rng.random(n) < 0.002
    for c in (0, 1, 9, 10, 11):
        mm = np.zeros(n, bool)
        mm[rng.choice(n, min(c, n), replace=False)] = True
        m[f"exactly {c}"] = mm
    deleted = rng.random(n) < 0.1
    m["10% deleted"] = ~deleted
    m["s=0.1 & 10% deleted"] = m["s=0.1"] & ~deleted
    return m


def main():
    sift, glove, quora = sys.argv[1], sys.argv[2], sys.argv[3]
    data = datasets(sift, glove, quora)
    caught = dict.fromkeys(MUTATIONS, 0)
    cases = dict.fromkeys(MUTATIONS, 0)
    where = {m: set() for m in MUTATIONS}
    for name, (fit, X, Q) in data.items():
        Qx = queries_extra(X, Q)
        ms = masks(len(X))
        for mut in MUTATIONS:
            idx = ProofIndex(fit, mut)
            idx.encode(X)
            for mask in ms.values():
                for q in Qx:
                    ids, dists, _ = idx.search(q, K, mask)
                    errs = check(X, mask, q, K, ids, dists)
                    cases[mut] += 1
                    if errs:
                        caught[mut] += 1
                        where[mut].add(name)
        print(f"{name:14s} done", flush=True)
    print("\nresult per implementation (violations / cases checked):")
    for mut in MUTATIONS:
        tag = "CORRECT" if mut == "none" else "fault"
        verdict = (
            ("PASS" if caught[mut] == 0 else "FAIL")
            if mut == "none"
            else ("caught" if caught[mut] else "NOT CAUGHT")
        )
        print(
            f"  {mut:13s} [{tag}] {caught[mut]:6d} / {cases[mut]:6d}  {verdict:10s} {sorted(where[mut])}"
        )


if __name__ == "__main__":
    main()
