"""Large k, range and inner-product queries in the prototype: exactness, bit-identity, cost.

    python kr_suite.py [--metric ip] <out.json> <dataset dir> [<dataset dir> ...]

Dataset dirs are prepared by prep.py; masks written by masks.py are used when present. For each
dataset, mask and ask (k = 1, 10, 100, 1000; radius at the median 10th, 100th and 1000th nearest
distance; radius 0; a radius that holds every vector; the 10 nearest within the median 10th
distance) the progressive search runs with each x86 kernel and the plain scan runs once. With
--metric ip the same asks use the inner product: largest scores, and a minimum score (PS_MIN_IP) at
the median 10th, 100th and 1000th best, above every score, and below every score. Checks:

  * the independent verifier (audit/verify.py) passes every answer;
  * every kernel and the plain scan return the same answers, bit for bit;
  * the progressive work counters agree across kernels;
  * the checks can fail: with every bound inflated 1.5 times (PS_FAULT=inflate:1.5) the bound
    self-check must report violations and the verifier must reject wrong answers, on every dataset;
    and the verifier must reject every non-empty answer after one result is dropped and, separately,
    after one distance is changed by 0.1%.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from verify_run import number  # noqa: E402

BIN = HERE / "target/release/proofscan"
KERNELS = ("avx512", "avx2", "scalar")
MASKS = ("mask_uniform_0.1.u64", "mask_regional_far_0.01.u64", "mask_exactly_7.u64")


def kth_medians(ddir: Path, metric: str, ks=(10, 100, 1000)) -> dict:
    meta = json.loads((ddir / "meta.json").read_text())
    X = (
        np.fromfile(ddir / "vectors.f32", dtype=np.float32)
        .reshape(meta["n"], meta["d"])
        .astype(np.float64)
    )
    Q = (
        np.fromfile(ddir / "queries.f32", dtype=np.float32)
        .reshape(-1, meta["d"])
        .astype(np.float64)
    )
    if metric == "ip":
        S = -np.sort(-(Q @ X.T), axis=1)
        out = {k: float(np.median(S[:, k - 1])) for k in ks}
        out["none"] = float(S.max() + abs(S.max()) + 1)
        out["all"] = float(S.min() - abs(S.min()) - 1)
        return out
    D = np.sort(((X**2).sum(1)[None, :] - 2 * Q @ X.T + (Q**2).sum(1)[:, None]), axis=1)
    out = {k: float(np.median(D[:, k - 1])) for k in ks}
    out["all"] = float(D[:, -1].max() * 2 + 1)
    return out


def asks(r: dict, metric: str) -> list[tuple[str, dict]]:
    if metric == "ip":
        ip = {"PS_METRIC": "ip"}
        return [
            ("ip_k1", {**ip, "PS_K": "1"}),
            ("ip_k10", ip),
            ("ip_k100", {**ip, "PS_K": "100"}),
            ("ip_k1000", {**ip, "PS_K": "1000"}),
            ("ip_min_med10", {**ip, "PS_MIN_IP": repr(r[10])}),
            ("ip_min_med100", {**ip, "PS_MIN_IP": repr(r[100])}),
            ("ip_min_med1000", {**ip, "PS_MIN_IP": repr(r[1000])}),
            ("ip_min_none", {**ip, "PS_MIN_IP": repr(r["none"])}),
            ("ip_min_all", {**ip, "PS_MIN_IP": repr(r["all"])}),
            ("ip_k10_min_med10", {**ip, "PS_K": "10", "PS_MIN_IP": repr(r[10])}),
        ]
    return [
        ("k1", {"PS_K": "1"}),
        ("k10", {}),
        ("k100", {"PS_K": "100"}),
        ("k1000", {"PS_K": "1000"}),
        ("r_med10", {"PS_RADIUS": repr(r[10])}),
        ("r_med100", {"PS_RADIUS": repr(r[100])}),
        ("r_med1000", {"PS_RADIUS": repr(r[1000])}),
        ("r_zero", {"PS_RADIUS": "0"}),
        ("r_all", {"PS_RADIUS": repr(r["all"])}),
        ("k10_r_med10", {"PS_K": "10", "PS_RADIUS": repr(r[10])}),
    ]


def run(
    ddir: Path, mask: str, out: Path, extra: dict, threads=4, stderr: list | None = None
) -> dict:
    out.unlink(missing_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("PS_")}
    env.update(PS_HEX="1", **extra)
    p = subprocess.run(
        [str(BIN), str(ddir), mask, str(out), str(threads)], env=env, capture_output=True, text=True
    )
    if p.returncode:
        raise SystemExit(f"{ddir.name} {extra}: exit {p.returncode}\n{p.stderr}")
    if stderr is not None:
        stderr.append(p.stderr)
    return json.loads(p.stdout)


def mutate(src: Path, dst: Path, how: str) -> int:
    """Write a copy of a result file with each non-empty answer damaged; return how many."""
    out, damaged = [], 0
    for line in src.read_text().splitlines():
        parts = line.split("|")[0].split()
        cnt = int(parts[0])
        pairs = [(parts[1 + 2 * i], parts[2 + 2 * i]) for i in range(cnt)]
        if pairs:
            damaged += 1
            if how == "drop":
                pairs = pairs[:-1]
            else:
                pid, val = pairs[0]
                pairs[0] = (pid, repr(number(val) * 1.001 if number(val) else 1e-3))
        out.append(" ".join([str(len(pairs))] + [f"{i} {v}" for i, v in pairs]))
    dst.write_text("\n".join(out) + "\n")
    return damaged


def answers(path: Path) -> list[str]:
    return [line.split("|")[0].strip() for line in path.read_text().splitlines()]


def counters(path: Path) -> list[str]:
    return [line.split("|")[1].strip() for line in path.read_text().splitlines()]


def verify(ddir: Path, mask: str, res: Path, extra: dict) -> dict:
    cmd = [sys.executable, str(HERE / "verify_run.py"), str(ddir), mask, str(res)]
    if "PS_K" in extra:
        cmd += ["--k", extra["PS_K"]]
    if "PS_RADIUS" in extra:
        cmd.append(f"--radius={extra['PS_RADIUS']}")
    if extra.get("PS_METRIC") == "ip":
        cmd += ["--metric", "ip"]
    if "PS_MIN_IP" in extra:
        cmd.append(f"--min-ip={extra['PS_MIN_IP']}")
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode:
        raise SystemExit(f"verifier crashed: {p.stderr}")
    return json.loads(p.stdout.strip().splitlines()[-1])


def main(out_json: Path, dirs: list[Path], metric: str, ip_bounds: str | None = None) -> int:
    report, failures = {}, 0
    for ddir in dirs:
        r = kth_medians(ddir, metric)
        masks = ["all"] + [str(ddir / m) for m in MASKS if (ddir / m).exists()]
        rows, fault_caught, fault_wrong, sensitive = [], 0, 0, True
        for mask in masks:
            for name, extra in asks(r, metric):
                if ip_bounds:
                    extra = {**extra, "PS_IP_BOUNDS": ip_bounds}
                tmp = ddir / "kr"
                tmp.mkdir(exist_ok=True)
                res = {kern: tmp / f"{name}_{kern}.txt" for kern in KERNELS}
                summ = {
                    kern: run(ddir, mask, res[kern], {**extra, "PS_KERNEL": kern})
                    for kern in KERNELS
                }
                plain = run(ddir, mask, tmp / f"{name}_plain.txt", {**extra, "PS_MODE": "plain"})
                ref = answers(res[KERNELS[0]])
                same_answers = (
                    all(answers(res[k]) == ref for k in KERNELS)
                    and answers(tmp / f"{name}_plain.txt") == ref
                )
                same_work = all(counters(res[k]) == counters(res[KERNELS[0]]) for k in KERNELS)
                v = verify(ddir, mask, res[KERNELS[0]], extra)
                err: list[str] = []
                fx = {**extra, "PS_FAULT": "inflate:1.5", "PS_CHECK_BOUNDS": "1"}
                run(ddir, mask, tmp / f"{name}_fault.txt", fx, stderr=err)
                self_check = int(err[0].split("bound self-check:")[1].split()[0])
                wrong = verify(ddir, mask, tmp / f"{name}_fault.txt", extra)["violations"]
                fault_wrong += wrong
                caught = {}
                for how in ("drop", "distance"):
                    want = mutate(res[KERNELS[0]], tmp / f"{name}_{how}.txt", how)
                    got = verify(ddir, mask, tmp / f"{name}_{how}.txt", extra)["violations"]
                    caught[how] = [got, want]
                    sensitive &= got == want
                fault_caught += self_check
                ok = (
                    same_answers
                    and same_work
                    and v["violations"] == 0
                    and v["checked"] == summ[KERNELS[0]]["queries"]
                )
                failures += not ok
                rows.append(
                    {
                        "mask": Path(mask).stem if mask != "all" else "all",
                        "ask": name,
                        "ok": ok,
                        "violations": v["violations"],
                        "bit_identical": same_answers,
                        "work_identical": same_work,
                        "mean_results": summ[KERNELS[0]]["results"],
                        "pass1_survivors": summ[KERNELS[0]]["pass1_survivors"],
                        "exact_per_query": summ[KERNELS[0]]["exact"],
                        "mean_ms": {k: summ[k]["mean_ms"] for k in KERNELS}
                        | {"plain": plain["mean_ms"]},
                        "self_check_violations_under_fault": self_check,
                        "wrong_answers_under_fault": wrong,
                        "mutants_rejected": caught,
                    }
                )
                print(
                    ddir.name,
                    rows[-1]["mask"],
                    name,
                    "ok" if ok else "FAIL",
                    rows[-1]["mean_results"],
                    flush=True,
                )
        failures += fault_caught == 0 or fault_wrong == 0
        failures += not sensitive
        report[ddir.name] = {
            "radii": r,
            "self_check_violations_under_fault": fault_caught,
            "wrong_answers_under_fault": fault_wrong,
            "every_mutant_rejected": sensitive,
            "rows": rows,
        }
    out_json.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({"datasets": len(dirs), "failures": failures}))
    return 1 if failures else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", choices=("l2", "ip"), default="l2")
    ap.add_argument("--ip-bounds", choices=("l2", "native"), default=None)
    ap.add_argument("out", type=Path)
    ap.add_argument("dirs", type=Path, nargs="+")
    a = ap.parse_args()
    raise SystemExit(main(a.out, a.dirs, a.metric, a.ip_bounds))
