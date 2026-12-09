# ruff: noqa
"""Hunt 2: property-based on fresh random data; certify, facades against brute force; python property_checks.py SEED TRIALS.

Run from the repository root: .venv/bin/python benchmarks/experiments/hunt/property_checks.py
"""

import pathlib
import sys
import tempfile
import time

import numpy as np

from annex import Database
from annex.compat import faiss as af
from annex.compat import hnswlib as ah

seed0 = int(sys.argv[1]) if len(sys.argv) > 1 else int(time.time()) % 100000
trials = int(sys.argv[2]) if len(sys.argv) > 2 else 120
print("seed base", seed0, "trials", trials)
bad = []


def brute(metric, X, q, k):
    if metric == "l2":
        d = ((X.astype(np.float64) - q.astype(np.float64)) ** 2).sum(1)
    else:
        Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
        qn = q / np.linalg.norm(q)
        d = (
            1.0 - Xn.astype(np.float64) @ qn.astype(np.float64)
            if metric == "cosine"
            else -(X.astype(np.float64) @ q.astype(np.float64))
        )
    return d


tmp = pathlib.Path(tempfile.mkdtemp())
for t in range(trials):
    rng = np.random.default_rng(seed0 * 1000 + t)
    metric = ["l2", "cosine", "dot"][t % 3]
    n = int(rng.integers(1, 400))
    dim = int(rng.integers(1, 40))
    k = int(rng.integers(1, 15))
    X = rng.standard_normal((n, dim)).astype(np.float32)
    if rng.random() < 0.3 and n > 3:  # duplicates and near-duplicates
        X[rng.integers(0, n, n // 3)] = X[0]
    if rng.random() < 0.2:  # wild scales
        X *= np.float32(10.0 ** rng.integers(-3, 4))
    if metric == "cosine":
        X[np.linalg.norm(X, axis=1) == 0] = 1.0
    q = rng.standard_normal(dim).astype(np.float32)
    if metric == "cosine" and not q.any():
        q[0] = 1
    with Database(tmp / f"t{seed0}-{t}") as db:
        c = db.create_collection("c", dim, metric=metric, index="flat")
        c.upsert_many(
            [
                {"id": f"d{i}", "vector": X[i], "metadata": {"g": int(i % 4), "v": float(i)}}
                for i in range(n)
            ]
        )
        live = set(range(n))
        # random mutations
        for i in rng.integers(0, n, n // 4):
            if rng.random() < 0.5 and int(i) in live and len(live) > 1:
                c.delete(f"d{int(i)}")
                live.discard(int(i))
            else:
                X[int(i)] = (
                    rng.standard_normal(dim).astype(np.float32)
                    if metric != "cosine"
                    else rng.standard_normal(dim).astype(np.float32) + 0.01
                )
                c.upsert(f"d{int(i)}", X[int(i)], {"g": int(i % 4), "v": float(i)})
                live.add(int(i))
        flt = None if rng.random() < 0.5 else {"g": int(rng.integers(0, 4))}
        scope = sorted(i for i in live if flt is None or i % 4 == flt["g"])
        res = c.search(q, k=k, filter=flt, certify=True)
        rep = c.verify(res.certificate, q)
        if not rep["ok"]:
            bad.append(
                (t, "verify failed", metric, n, dim, k, [x for x in rep["checks"] if not x[1]])
            )
            continue
        if not scope:
            if len(res) != 0:
                bad.append((t, "answer from an empty scope", metric))
            continue
        d = brute(metric, X[scope], q, k)
        want = np.sort(d)[: min(k, len(scope))]
        got = np.array(
            sorted(
                [
                    -h.score
                    if metric == "l2"
                    else (1 - h.score if metric == "cosine" else -h.score)
                    for h in res.hits
                ]
            )
        )
        tol = 1e-5 * (1 + np.abs(want))
        if len(got) != len(want) or (np.abs(got - want) > tol).any():
            bad.append((t, "answer differs from brute force", metric, n, dim, k, got[:3], want[:3]))
        # an old snapshot certificate survives later writes
        snap = c.snapshot()
        cert = c.search(q, k=k, filter=flt, snapshot=snap, certify=True).certificate
        c.upsert("zz-new", rng.standard_normal(dim).astype(np.float32) + 0.01, {"g": 0})
        if not c.verify(cert, q)["ok"]:
            bad.append((t, "snapshot certificate broke after a write", metric))
        snap.close()

# facade differential on fresh data
for t in range(max(20, trials // 4)):
    rng = np.random.default_rng(seed0 * 7000 + t)
    n = int(rng.integers(5, 300))
    dim = int(rng.integers(2, 30))
    k = int(rng.integers(1, min(10, n) + 1))
    X = rng.standard_normal((n, dim)).astype(np.float32)
    Q = rng.standard_normal((4, dim)).astype(np.float32)
    for space in ("l2", "ip", "cosine"):
        i = ah.Index(space, dim)
        i.init_index(n + 5)
        i.add_items(X, rng.permutation(n) + 100)
        i.set_ef(max(200, n))
        labels, dist = i.knn_query(Q, k)
        ids = np.array(i.get_ids_list())
        order_of = {
            int(lb): int(j) for j, lb in enumerate(rng.permutation(n) + 100)
        }  # not reused; compare via get_items
        for qi in range(4):
            vecs = i.get_items(labels[qi].astype(int).tolist())
            db_ = brute(
                "l2" if space == "l2" else ("dot" if space == "ip" else "cosine"), vecs, Q[qi], k
            )
            full = brute(
                "l2" if space == "l2" else ("dot" if space == "ip" else "cosine"),
                i.get_items(),
                Q[qi],
                k,
            )
            if abs(np.sort(full)[k - 1] - np.max(db_)) > 1e-4 * (1 + abs(np.max(db_))):
                bad.append(("hnswlib facade not exact at ef=n", space, n, dim, k))
    for cls in (af.IndexFlatL2, af.IndexFlatIP):
        f = cls(dim)
        f.add(X)
        D, I = f.search(Q, k)
        for qi in range(4):
            full = ((X - Q[qi]) ** 2).sum(1) if cls is af.IndexFlatL2 else -(X @ Q[qi])
            if not np.allclose(
                np.sort(full)[:k], D[qi] if cls is af.IndexFlatL2 else -D[qi], rtol=1e-4, atol=1e-4
            ):
                bad.append(("faiss facade differs", cls.__name__, n, dim, k))
print("problems:", len(bad))
for b in bad[:12]:
    print(" ", b)
