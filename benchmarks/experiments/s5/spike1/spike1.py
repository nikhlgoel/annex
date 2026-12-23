# ruff: noqa -- kept exactly as it ran: this file is the record of a measurement
"""Spike 1 (read-only): how often does ANNEX's layer-0 beam search reject a neighbour, and how often
would a deterministic lower bound from a quantised copy have let it skip the exact distance?

Nothing in the annex tree is modified: the graph is built with annex's own HNSWIndex, and the layer-0 loop is a
line-for-line copy of HNSWIndex._search_layer (src/annex/index/hnsw.py, lines 361-384) with counters added.
The copy is checked against the real _search_layer on every query.  The skip variant is checked for soundness
on every single evaluation (a skip is unsound if LB >= worst but the true distance < worst).
"""
from __future__ import annotations
import argparse, heapq, json, math, sys, time
import numpy as np
from annex.config import HNSWConfig
from annex.index.hnsw import HNSWIndex
from annex.index.space import ExactSpace
from annex.types import Metric


def load(name: str, n: int, nq: int, seed: int):
    rng = np.random.default_rng(seed)
    if name == "bge":
        z = np.load("/home/datan/lme-out/emb-bge-small.npz", allow_pickle=False)
        v = z["vecs"]
        pick = rng.choice(v.shape[0], size=n + nq, replace=False)
        x = np.ascontiguousarray(v[pick], dtype=np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        return x[:n], x[n:], Metric.COSINE
    if name == "clustered":
        x = np.fromfile("/home/datan/lme-out/clustered20k.f32", dtype=np.float32).reshape(-1, 128)
        pick = rng.permutation(x.shape[0])[: n + nq]
        x = np.ascontiguousarray(x[pick])
        return x[:n], x[n:], Metric.L2
    raise SystemExit(name)


def quantise(x: np.ndarray, bits: int):
    """Per-vector scaling + scalar quantisation (LVQ-style). Returns dequantised rows (f64) and the f64 error norm."""
    x64 = x.astype(np.float64)
    lo = x64.min(axis=1, keepdims=True)
    hi = x64.max(axis=1, keepdims=True)
    levels = (1 << bits) - 1
    step = np.where(hi > lo, (hi - lo) / levels, 1.0)
    code = np.rint((x64 - lo) / step)
    xh = lo + step * code
    err = np.sqrt(((x64 - xh) ** 2).sum(axis=1))
    return xh, err * (1.0 + 1e-9) + 1e-300  # round the radius up


def to_metric(l2_lb: np.ndarray, metric: Metric) -> np.ndarray:
    """Lower bound on the engine's distance from a lower bound on the Euclidean distance (unit rows for cosine)."""
    sq = l2_lb * l2_lb
    return sq if metric is Metric.L2 else 0.5 * sq


def layer0(idx: HNSWIndex, ctx, ep_dist: float, ep: int, ef: int, lb_fn=None):
    """Copy of HNSWIndex._search_layer for layer 0, allow=None, no deleted rows, with counters."""
    layer = idx._links[0]
    visited = {ep}
    candidates = [(ep_dist, ep)]
    results = [(-ep_dist, ep)]
    c = dict(evals=0, evals_notfull=0, rejected=0, skippable=0, skipped=0, unsound=0, expansions=0)
    while candidates:
        dist, node = heapq.heappop(candidates)
        if results and len(results) >= ef and dist > -results[0][0]:
            break
        nbs = layer.get(node)
        if not nbs:
            continue
        fresh = [n for n in nbs if n not in visited]
        if not fresh:
            continue
        c["expansions"] += 1
        visited.update(fresh)
        keys = np.fromiter(fresh, dtype=np.int64, count=len(fresh))
        dists = idx.space.distances_ctx(ctx, keys)
        lbs = lb_fn(keys) if lb_fn is not None else None
        worst = -results[0][0] if results else math.inf
        for i, (kk, dd) in enumerate(zip(keys.tolist(), dists.tolist(), strict=True)):
            c["evals"] += 1
            full = len(results) >= ef
            if not full:
                c["evals_notfull"] += 1
            if full and dd >= worst:
                c["rejected"] += 1
                if lbs is not None and lbs[i] * (1 - 1e-9) - 1e-12 >= worst:
                    c["skippable"] += 1
                continue
            if lbs is not None and full and lbs[i] * (1 - 1e-9) - 1e-12 >= worst:
                c["unsound"] += 1  # the bound said skip but the true distance was accepted
            heapq.heappush(candidates, (dd, kk))
            heapq.heappush(results, (-dd, kk))
            if len(results) > ef:
                heapq.heappop(results)
            worst = -results[0][0]
    return sorted((-d, k) for d, k in results), c


def run(name, n, nq, efs, seed, out):
    X, Q, metric = load(name, n, nq, seed)
    dim = X.shape[1]
    idx = HNSWIndex(ExactSpace(dim, metric), HNSWConfig(m=16, ef_construction=200, ef_search=64))
    t = time.time()
    for i in range(n):
        idx.add(i, X[i])
    build_s = time.time() - t
    print(f"[{name}] built n={n} dim={dim} levels={idx.max_level + 1} in {build_s:.0f}s", flush=True)
    variants = {"8bit-asym": (8, False), "8bit-sym": (8, True), "4bit-asym": (4, False)}
    quant = {v: quantise(X, b) for v, (b, _) in variants.items()}
    rows = []
    for ef in efs:
        agg = {v: dict(evals=0, evals_notfull=0, rejected=0, skippable=0, unsound=0, expansions=0) for v in variants}
        mismatch = 0
        for q in Q:
            q = np.ascontiguousarray(q, dtype=np.float32)
            ctx = idx.space.query_context(q)
            ep = idx._entry
            ep_dist = float(idx.space.distances_ctx(ctx, np.array([ep], dtype=np.int64))[0])
            for lv in range(idx._max_level, 0, -1):
                ep, ep_dist = idx._greedy_descend(ctx, ep, ep_dist, lv)
            ref = sorted(idx._search_layer(ctx, [(ep_dist, ep)], ef, 0, allow=None, skip_deleted=True))
            base, _ = layer0(idx, ctx, ep_dist, ep, ef)
            if base != ref:
                mismatch += 1
            q64 = q.astype(np.float64)
            for v, (bits, sym) in variants.items():
                xh, ex = quant[v]
                if sym:
                    qh, eq = quantise(q[None, :], bits)
                    qh, eq = qh[0], float(eq[0])
                else:
                    qh, eq = q64, 0.0

                def lb_fn(keys, xh=xh, ex=ex, qh=qh, eq=eq):
                    d = np.sqrt(((xh[keys] - qh) ** 2).sum(axis=1))
                    return to_metric(np.maximum(0.0, d - ex[keys] - eq), metric)

                res, c = layer0(idx, ctx, ep_dist, ep, ef, lb_fn)
                if res != ref:
                    mismatch += 1
                for k2 in agg[v]:
                    agg[v][k2] += c[k2]
        for v in variants:
            a = agg[v]
            e, r, s = a["evals"], a["rejected"], a["skippable"]
            row = dict(dataset=name, n=n, dim=dim, ef=ef, variant=v, queries=nq, evals=e,
                       evals_while_results_not_full=a["evals_notfull"], rejected=r, skippable_by_bound=s,
                       unsound=a["unsound"], reject_frac=r / e, skippable_frac_of_all=s / e,
                       skippable_frac_of_rejected=(s / r if r else 0.0),
                       modelled_bytes_ratio=0.25 * (1 if variants[v][0] == 8 else 0.5) + (1 - s / e),
                       mismatches_vs_real_search_layer=mismatch)
            rows.append(row)
            print(json.dumps(row), flush=True)
    out.write(json.dumps(dict(dataset=name, n=n, dim=dim, build_seconds=build_s, rows=rows)) + "\n")
    out.flush()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--queries", type=int, default=200)
    ap.add_argument("--ef", type=int, nargs="+", default=[32, 64, 128])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with open(a.out, "a") as f:
        run(a.dataset, a.n, a.queries, a.ef, a.seed, f)
