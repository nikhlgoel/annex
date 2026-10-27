"""Autotuner: choose plain scan or a progressive schedule for a collection, before any query runs.

1. Pseudo-queries: a query log if one exists, else held-out stored vectors.
2. Their true k-th distances over the full collection (one exact scan per pseudo-query, at build time).
3. For each candidate schedule, fit the representation on a sample (as prep.py does) and measure, on a
   random subsample, the fraction of vectors whose bound at each level does not exclude them.
4. Predict time with a cost model whose constants are fitted on measured runs (fit()).

    python autotune.py validate GRID_JSON   # leave-one-dataset-out validation against real runs
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

K = 10
M_TIGHTEN = 640
SAMPLE = 2048


def waterfill(var, budget, maxb):
    lo, hi = 1e-30, float(var.max()) * 4
    for _ in range(200):
        th = (lo * hi) ** 0.5
        b = np.clip(np.floor(0.5 * np.log2(var / th) + 0.5), 0, maxb)
        if b.sum() > budget:
            lo = th
        else:
            hi = th
    return np.clip(np.floor(0.5 * np.log2(var / hi) + 0.5), 0, maxb).astype(np.int64)


def survivor_fractions(X, pseudo, tau, schedule, m=12000, rng=None):
    """Fraction of vectors whose level-l lower bound is <= tau, per level (averaged over pseudo-queries)."""
    rng = rng or np.random.default_rng(0)
    n, d = X.shape
    budgets = [float(b) for b in schedule.split(",")]
    S = X[rng.choice(n, min(n, 50_000), replace=False)].astype(np.float64)
    mu = S.mean(0)
    if len(S) > 1 and d > 1:
        _, V = np.linalg.eigh(np.cov((S - mu).T))
        R = V[:, ::-1]
    else:
        R = np.eye(d)
    Ys = (S - mu) @ R
    var = Ys.var(0) + 1e-30
    bits = np.stack([waterfill(var, b * d, 4 if i == 0 else 8) for i, b in enumerate(budgets)])
    bits = np.maximum.accumulate(bits, axis=0)
    sub = X[rng.choice(n, min(n, m), replace=False)].astype(np.float64)
    Ysub = (sub - mu) @ R
    Yq = (pseudo.astype(np.float64) - mu) @ R
    fr = np.zeros(len(budgets))
    for li in range(len(budgets)):
        lo = np.empty_like(Ysub)
        hi = np.empty_like(Ysub)
        for j in range(d):
            c = 1 << int(bits[li, j])
            if c == 1:
                lo[:, j], hi[:, j] = -np.inf, np.inf
                continue
            e = np.quantile(Ys[:, j], np.linspace(0, 1, c + 1))
            e[0], e[-1] = -np.inf, np.inf
            idx = np.clip(np.searchsorted(e, Ysub[:, j], side="right") - 1, 0, c - 1)
            lo[:, j], hi[:, j] = e[idx], e[idx + 1]
        acc = 0.0
        for q, t in zip(Yq, tau, strict=True):
            g = q - np.clip(q, lo, hi)
            acc += float(((g * g).sum(1) <= t).mean())
        fr[li] = acc / len(Yq)
    return fr, bits.sum(1)


def features(n, d, frac, level_bits):
    """Cost-model features for a progressive run, from survivor fractions (predicted or measured)."""
    exact = min(n, M_TIGHTEN) + frac[-1] * n + min(n, SAMPLE)
    return np.array([1.0, n * level_bits[0] / 8.0, d * n * frac[:-1].sum(), d * exact, d * d])


def plain_features(n, d):
    return np.array([1.0, n * d])


def nnls(A, y):
    """Small non-negative least squares by projected gradient (avoids a scipy dependency)."""
    x = np.linalg.lstsq(A, y, rcond=None)[0].clip(0)
    L = np.linalg.norm(A, 2) ** 2
    for _ in range(20000):
        x = (x - A.T @ (A @ x - y) / L).clip(0)
    return x


def fit_cost(A, y):
    """Constants minimising RELATIVE error: decisions compare times within one size, so a 1 ms row must
    fit as well as a 200 ms row. (Fitting absolute ms gave 42% median error and up to 5.45x regret.)"""
    scale = np.abs(A).max(0)
    scale[scale == 0] = 1.0
    return nnls(A / scale / y[:, None], np.ones_like(y)) / scale


def tuner_inputs(row, cache):
    """Predicted survivor fractions for a grid row (cached per dataset/size/schedule)."""
    key = (row["dataset"], row["n"], row["schedule"])
    if key in cache:
        return cache[key]
    d_dir = Path(row["dir"])
    meta = json.loads((d_dir / "meta.json").read_text())
    n, d = meta["n"], meta["d"]
    X = np.fromfile(Path(row.get("vectors_dir", d_dir)) / "vectors.f32", dtype=np.float32).reshape(
        n, d
    )
    rng = np.random.default_rng(1)
    pseudo = X[rng.choice(n, 24, replace=False)]  # no query log: held-out stored vectors
    tau = np.array(
        [np.partition(((X - q) ** 2).sum(1), K)[K] for q in pseudo]
    )  # K+1-th: skip itself
    frac, lb = survivor_fractions(
        X, pseudo, tau, row["schedule"], m=8000 if d >= 1024 else 12000, rng=rng
    )
    cache[key] = (frac, lb)
    return frac, lb


def validate(grid_path):
    rows = json.loads(Path(grid_path).read_text())
    cache_path = Path(grid_path).with_name("tuner_cache.json")
    cache = {}
    if cache_path.exists():
        for k, v in json.loads(cache_path.read_text()).items():
            ds, n, sch = k.split("|")
            cache[(ds, int(n), sch)] = (np.array(v[0]), np.array(v[1]))
    for r in rows:
        frac, lb = tuner_inputs(r, cache)
        r["pred_frac"], r["level_bits"] = frac, lb
        r["meas_frac"] = (
            np.array(
                list(r["prog_refined"][1:]) + [max(0.0, r["prog_exact"] - min(r["n"], M_TIGHTEN))]
            )
            / r["n"]
        )
    cache_path.write_text(
        json.dumps(
            {f"{k[0]}|{k[1]}|{k[2]}": [v[0].tolist(), v[1].tolist()] for k, v in cache.items()}
        )
    )
    datasets = sorted({r["dataset"] for r in rows})
    regrets, correct, total, pred_err, strategy_ok = [], 0, 0, [], 0
    for held in datasets:
        train = [r for r in rows if r["dataset"] != held]
        test = [r for r in rows if r["dataset"] == held]
        A = np.stack([features(r["n"], r["d"], r["meas_frac"], r["level_bits"]) for r in train])
        cp = fit_cost(A, np.array([r["prog_mean_ms"] for r in train]))
        P = np.stack([plain_features(r["n"], r["d"]) for r in train])
        pp = fit_cost(P, np.array([r["plain_mean_ms"] for r in train]))
        for n in sorted({r["n"] for r in test}):
            cand = [r for r in test if r["n"] == n]
            preds = {
                r["schedule"]: float(features(r["n"], r["d"], r["pred_frac"], r["level_bits"]) @ cp)
                for r in cand
            }
            preds["plain"] = float(plain_features(n, cand[0]["d"]) @ pp)
            actual = {r["schedule"]: r["prog_mean_ms"] for r in cand}
            actual["plain"] = cand[0]["plain_mean_ms"]
            pick = min(preds, key=preds.get)
            best = min(actual, key=actual.get)
            regrets.append(actual[pick] / actual[best])
            correct += pick == best
            strategy_ok += (pick == "plain") == (best == "plain")
            total += 1
            pred_err += [abs(preds[s] - actual[s]) / actual[s] for s in actual]
            print(
                f"{held:10s} n={n:>7}: picked {pick:8s} ({actual[pick]:7.2f} ms) best {best:8s} ({actual[best]:7.2f} ms) "
                f"regret {actual[pick] / actual[best]:.2f}x | plain {actual['plain']:.2f} ms"
            )
    r = np.array(regrets)
    print(
        f"\nplain-vs-progressive decided right: {strategy_ok}/{total}; exact-best picks: {correct}/{total}; regret median {np.median(r):.2f}x, mean {r.mean():.2f}x, max {r.max():.2f}x; "
        f"within 20% of best: {(r <= 1.2).mean() * 100:.0f}%; median |predicted - actual| time error {np.median(pred_err) * 100:.0f}%"
    )
    fe = [np.abs(r["pred_frac"][0] - r["meas_frac"][0]) for r in rows]
    print(
        f"pass-1 survivor fraction: median abs error {np.median(fe):.4f} (predicted from pseudo-queries vs measured on real queries)"
    )


if __name__ == "__main__":
    if sys.argv[1] == "validate":
        validate(sys.argv[2])
