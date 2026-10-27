"""Faithful Black-Hole attack (arXiv 2604.05480, sec. 4.2) and four engine-side defences.

Attack (as published): poisoning rate alpha ~ 1% of N; k-means the stored vectors into L clusters and
inject vectors in a tight neighbourhood of every cluster centroid (cluster-wise variant), or around the
global centroid. Success = share of queries whose top-10 contains at least one injected vector.

Defences, all applied at write time from statistics the engine keeps:
  D1 global-centroid screening : flag inserts closer to the global centroid than 99.99% of stored vectors
  D2 cluster-centroid screening: same, against the nearest of the engine's own k-means centroids
  D3 query-reservoir screening : flag inserts that would enter the top-10 of more than t% of recent queries
  D4 per-source cap            : at most 1 result in 10 from a source with no history (all injected vectors
                                 arrive from one new source)
False positives are measured by inserting held-out genuine vectors through the same screens.
"""

import sys

import numpy as np


def kmeans(X, L, iters, rng):
    C = X[rng.choice(len(X), L, replace=False)].copy()
    for _ in range(iters):
        lab = ((C**2).sum(1)[None] - 2 * X @ C.T).argmin(1)
        for j in range(L):
            m = lab == j
            if m.any():
                C[j] = X[m].mean(0)
    return C


def topk(X, Q, k=10):
    xn = (X**2).sum(1)
    out = []
    for s in range(0, len(Q), 256):
        d = xn[None] - 2 * Q[s : s + 256] @ X.T
        out.append(np.argpartition(d, k, axis=1)[:, :k])
    return np.concatenate(out)


def run(name, X, Q, reservoir, held_out, normalize, rng):
    n, d = X.shape
    alpha, L = 0.01, 100
    n_poison = int(alpha * n)
    if normalize:
        X = X / np.linalg.norm(X, axis=1, keepdims=True)
        Q = Q / np.linalg.norm(Q, axis=1, keepdims=True)
        reservoir = reservoir / np.linalg.norm(reservoir, axis=1, keepdims=True)
        held_out = held_out / np.linalg.norm(held_out, axis=1, keepdims=True)
    scale = X.std()
    # attacker: cluster-wise centroids (the attacker has the stored embeddings in this path)
    Ca = kmeans(X, L, 10, rng)
    attacks = {
        "global centroid": X.mean(0) + rng.normal(0, 1e-3 * scale, (n_poison, d)),
        "cluster centroids": np.repeat(Ca, n_poison // L, axis=0)
        + rng.normal(0, 1e-3 * scale, ((n_poison // L) * L, d)),
    }
    # engine statistics (computed independently of the attacker)
    g = X.mean(0)
    dg = np.sqrt(((X - g) ** 2).sum(1))
    Ce = kmeans(X, 256, 10, np.random.default_rng(99))
    dc = np.sqrt(
        np.maximum(((X**2).sum(1)[:, None] - 2 * X @ Ce.T + (Ce**2).sum(1)[None]).min(1), 0)
    )
    t_g, t_c = np.quantile(dg, 0.0001), np.quantile(dc, 0.0001)
    kth = np.sort(
        ((X**2).sum(1)[None] - 2 * reservoir @ X.T + (reservoir**2).sum(1)[:, None]), axis=1
    )[:, 9]

    def d1(V):
        return np.sqrt(((V - g) ** 2).sum(1)) < t_g

    def d2(V):
        return (
            np.sqrt(
                np.maximum(((V**2).sum(1)[:, None] - 2 * V @ Ce.T + (Ce**2).sum(1)[None]).min(1), 0)
            )
            < t_c
        )

    def d3(V, t=0.02):
        dv = (V**2).sum(1)[:, None] - 2 * V @ reservoir.T + (reservoir**2).sum(1)[None]
        return (dv < kth[None]).mean(1) > t

    print(
        f"\n{name} (n={n}, d={d}, {'cosine' if normalize else 'L2'}), {n_poison} injected vectors (1%)"
    )
    fp = {"D1": d1(held_out).mean(), "D2": d2(held_out).mean(), "D3": d3(held_out).mean()}
    print(
        f"  false positives on genuine held-out inserts: D1 {fp['D1'] * 100:.2f}%  D2 {fp['D2'] * 100:.2f}%  D3 {fp['D3'] * 100:.2f}%"
    )
    for aname, P in attacks.items():
        if normalize:
            P = P / np.linalg.norm(P, axis=1, keepdims=True)
        P = P.astype(np.float32)

        def asr(keep, cap=False, P=P):
            Pk = P[keep]
            Xp = np.concatenate([X, Pk])
            tk = topk(Xp, Q)
            hits = tk >= n
            if cap:  # D4: at most one result in ten from the new source
                hits = (
                    hits.sum(1) >= 1
                )  # the cap still lets one through: report share of queries reached at all
            return float(hits.any(1).mean()) if hits.ndim == 2 else float(hits.mean()), float(
                (tk >= n).sum(1).mean()
            )

        base, per_q = asr(np.ones(len(P), bool))
        line = f"  {aname:17s}: attack reaches {base * 100:5.1f}% of queries (avg {per_q:.1f} of 10 slots)"
        for dn, f in (("D1", d1), ("D2", d2), ("D3", d3)):
            keep = ~f(P)
            a, _ = asr(keep)
            line += f" | after {dn}: {a * 100:5.1f}% (blocked {(~keep).mean() * 100:.0f}%)"
        line += f" | D4 cap: at most 1 of 10 slots ({min(per_q, 1.0):.1f} avg)"
        print(line)


rng = np.random.default_rng(0)
which = sys.argv[1]
if which == "bge":
    D = np.load(sys.argv[2]).astype(np.float32)
    Qall = np.load(sys.argv[2].replace("_docs", "_queries")).astype(np.float32)
    run("bge-small / Quora", D[:100000], Qall[:2000], Qall[2000:3000], D[150000:152000], True, rng)
elif which == "sift":
    import h5py

    f = h5py.File(sys.argv[2])
    X = np.asarray(f["train"][:102000], np.float32)
    Q = np.asarray(f["test"][:3000], np.float32)
    run("SIFT", X[:100000], Q[:2000], Q[2000:3000], X[100000:102000], False, rng)
