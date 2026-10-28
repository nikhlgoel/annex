"""Generative stress test of the proof pipeline (prep.py -> Rust proofscan -> independent verifier).

Each scenario draws a data family, a scale, a dimension, a size and a filter, writes it, runs the full
pipeline, then checks (1) every answer with the independent float64 verifier, (2) every bound the
engine used with its own self-check, (3) that nothing crashed. Each scenario also draws what is asked
(from its own generator, so the data for a seed never changes): the 10 nearest, another k, a radius,
or the largest inner products with a k or a minimum score. Failures are kept with their seed so they
can be replayed.

    python fuzz.py --scenarios 200 --out DIR
"""

from __future__ import annotations

import argparse
import contextlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PS = HERE.parent / "proofscan"
PY = sys.executable
FAMILIES = (
    "gaussian",
    "anisotropic",
    "heavy_tailed",
    "sparse",
    "integer_grid",
    "low_rank_exact",
    "low_rank_noisy",
    "tight_clusters",
    "duplicates",
    "constant",
    "huge_offset_tiny_spread",
    "mixed_scales",
    "tiny_scale",
    "huge_scale_near_duplicate_queries",
    "normalized",
    "one_hot",
)


def make(family: str, n: int, d: int, rng: np.random.Generator):
    """Return (X, Q) as float32."""
    g = lambda *s: rng.standard_normal(s)  # noqa: E731
    if family == "gaussian":
        X = g(n, d)
    elif family == "anisotropic":
        X = g(n, d) * np.exp(-np.arange(d) / max(1, d / 8))
    elif family == "heavy_tailed":
        X = rng.standard_t(1.5, (n, d))
    elif family == "sparse":
        X = g(n, d) * (rng.random((n, d)) < 0.05)
    elif family == "integer_grid":
        X = rng.integers(0, 4, (n, d)).astype(float)
    elif family == "low_rank_exact":
        X = g(n, 3) @ g(3, d)
    elif family == "low_rank_noisy":
        X = g(n, 3) @ g(3, d) + 1e-4 * g(n, d)
    elif family == "tight_clusters":
        C = g(8, d) * 10
        X = C[rng.integers(0, 8, n)] + 1e-3 * g(n, d)
    elif family == "duplicates":
        B = g(max(1, n // 20), d)
        X = B[rng.integers(0, len(B), n)]
    elif family == "constant":
        X = np.ones((n, d)) * 3.0
    elif family == "huge_offset_tiny_spread":
        X = 1e6 + g(n, d) * 1e-2
    elif family == "mixed_scales":
        X = g(n, d) * (10.0 ** rng.uniform(-6, 6, d))
    elif family == "tiny_scale":
        X = g(n, d) * 1e-20
    elif family == "huge_scale_near_duplicate_queries":
        X = g(n, d) * 1e6
    elif family == "normalized":
        X = g(n, d)
        X /= np.linalg.norm(X, axis=1, keepdims=True)
    elif family == "one_hot":
        X = np.eye(d)[rng.integers(0, d, n)]
    else:
        raise ValueError(family)
    nq = 20
    kind = rng.integers(0, 4)
    if family == "huge_scale_near_duplicate_queries" or kind == 0:
        Q = X[rng.integers(0, n, nq)] + rng.standard_normal((nq, d)) * (
            np.abs(X).mean() * 1e-7 + 1e-30
        )
    elif kind == 1:
        Q = X[rng.integers(0, n, nq)]  # exact data points: distance 0 ties
    elif kind == 2:
        Q = (X[rng.integers(0, n, nq)] * 3 + 5 * X.std()) if X.std() > 0 else X[:nq] + 1
    else:
        Q = X[rng.integers(0, n, nq)] + rng.standard_normal((nq, d)) * (X.std() + 1e-30) * 0.3
    if family == "normalized":
        Q /= np.linalg.norm(Q, axis=1, keepdims=True) + 1e-30
    return X.astype(np.float32), Q.astype(np.float32)


def draw_ask(X, Q, rng: np.random.Generator) -> tuple[dict, list[str]]:
    """The query settings for a scenario (proofscan env) and the matching verifier flags."""
    kind = rng.choice(["k10", "k", "radius", "ip_k", "ip_min"], p=[0.3, 0.2, 0.2, 0.15, 0.15])
    n = len(X)
    k = str(int(rng.choice([1, 2, max(1, n - 1), n, n + 3, 100, 1000])))
    x64, q64 = X.astype(np.float64), Q[0].astype(np.float64)
    quant = float(rng.choice([0.0, 0.001, 0.01, 0.5, 1.0]))
    if kind == "k10":
        return {}, []
    if kind == "k":
        return {"PS_K": k}, ["--k", k]
    if kind == "radius":
        r2 = repr(float(np.quantile(((x64 - q64) ** 2).sum(1), quant)))
        return {"PS_RADIUS": r2}, [f"--radius={r2}"]
    bounds = str(rng.choice(["l2", "native"]))  # distance-derived or native score bounds
    if kind == "ip_k":
        return {"PS_METRIC": "ip", "PS_K": k, "PS_IP_BOUNDS": bounds}, ["--metric", "ip", "--k", k]
    m = repr(float(np.quantile(x64 @ q64, 1.0 - quant)))
    ask = {"PS_METRIC": "ip", "PS_MIN_IP": m, "PS_IP_BOUNDS": bounds}
    return ask, ["--metric", "ip", f"--min-ip={m}"]


def run(cmd, timeout=900):
    t = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return p, time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in range(args.scenarios):
        seed = args.seed * 100000 + s
        rng = np.random.default_rng(seed)
        family = FAMILIES[s % len(FAMILIES)]
        d = int(rng.choice([1, 2, 3, 5, 8, 16, 33, 64, 128, 384, 1024, 2048]))
        n = int(rng.choice([1, 5, 9, 10, 11, 37, 500, 3000, 20000]))
        if d >= 1024:
            n = min(n, 3000)
        levels = rng.choice(["1,2,3,4", "2,3,4,6", "3,4,5,7", "4,5,6,8"])
        X, Q = make(family, n, d, rng)
        sd = out / f"s{seed}"
        sd.mkdir(exist_ok=True)
        np.save(sd / "x_docs.npy", X)
        np.save(sd / "x_queries.npy", Q)
        row = {
            "seed": seed,
            "family": family,
            "n": n,
            "d": d,
            "levels": str(levels),
            "status": "ok",
        }
        p, _ = run(
            [
                PY,
                str(PS / "prep.py"),
                "--data",
                str(sd / "x_docs.npy"),
                "--kind",
                "npy",
                "--n",
                str(n),
                "--queries",
                str(len(Q)),
                "--levels",
                str(levels),
                "--out",
                str(sd / "ps"),
            ]
        )
        if p.returncode:
            row["status"] = "prep_crash"
            row["error"] = p.stderr.strip().splitlines()[-1][:200] if p.stderr else "?"
            rows.append(row)
            print(json.dumps(row), flush=True)
            continue
        mask_arg = "all"
        if rng.random() < 0.4 and n > 1:
            meta = json.loads((sd / "ps" / "meta.json").read_text())
            m = np.zeros((meta["npad"] // 64 + 2) * 64, dtype=np.uint8)
            m[:n] = rng.random(n) < rng.choice([0.5, 0.05, 0.0])
            np.packbits(m, bitorder="little").tofile(sd / "mask.u64")
            mask_arg = str(sd / "mask.u64")
            row["mask"] = float(m[:n].mean())
        ask, flags = draw_ask(X, Q, np.random.default_rng([seed, 1]))
        row["ask"] = ask
        env = {"PS_CHECK_BOUNDS": "1", "PATH": "/usr/bin:/bin", **ask}
        (sd / "res.txt").unlink(missing_ok=True)  # never verify a stale result
        t = time.time()
        p = subprocess.run(
            [
                str(PS / "target/release/proofscan"),
                str(sd / "ps"),
                mask_arg,
                str(sd / "res.txt"),
                "2",
            ],
            capture_output=True,
            text=True,
            timeout=900,
            env=env,
        )
        row["engine_s"] = round(time.time() - t, 2)
        if p.returncode or not (sd / "res.txt").exists():
            row["status"] = "engine_crash"
            row["error"] = (p.stderr.strip().splitlines() or ["?"])[-1][:200]
            rows.append(row)
            print(json.dumps(row), flush=True)
            continue
        bc = [ln for ln in p.stderr.splitlines() if ln.startswith("bound self-check")]
        if bc:
            v = int(bc[-1].split(":")[1].split("violations")[0])
            row["bound_violations"] = v
            if v:
                row["status"] = "INVALID_BOUNDS"
        p2, _ = run(
            [PY, str(PS / "verify_run.py"), str(sd / "ps"), mask_arg, str(sd / "res.txt"), *flags]
        )
        if p2.returncode:
            row["status"] = "verifier_crash"
            row["error"] = (p2.stderr.strip().splitlines() or ["?"])[-1][:200]
        else:
            res = json.loads(p2.stdout.strip().splitlines()[-1])
            row["violations"] = res["violations"]
            if res["violations"]:
                row["status"] = "WRONG_ANSWERS"
                row["detail"] = [ln for ln in p2.stdout.splitlines() if ln.startswith("query")][:3]
        with contextlib.suppress(Exception):
            row["perf"] = json.loads(p.stdout.strip().splitlines()[-1])["p50_ms"]
        rows.append(row)
        print(json.dumps(row), flush=True)
    (out / "summary.json").write_text(json.dumps(rows, indent=1))
    from collections import Counter

    print("\nSTATUS COUNTS:", dict(Counter(r["status"] for r in rows)))


if __name__ == "__main__":
    main()
