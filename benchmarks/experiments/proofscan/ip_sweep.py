"""Where native score bounds beat distance-derived ones: inner product against the spread of vector
lengths, at scale. Calibrates IP_NATIVE_CV in src/main.rs.

    python ip_sweep.py <out.json> <dataset dir> [...] [--repeats 3] [--verify 20]

Per dataset and k in (10, 100): PS_IP_BOUNDS=l2, PS_IP_BOUNDS=native and the plain scan, interleaved
over --repeats rounds (median mean_ms reported). The three must return bit-identical answers, and
the independent verifier checks the first --verify queries.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BIN = HERE / "target/release/proofscan"
MODES = {
    "l2": {"PS_IP_BOUNDS": "l2"},
    "native": {"PS_IP_BOUNDS": "native"},
    "plain": {"PS_MODE": "plain"},
}


def run(ddir: Path, out: Path, extra: dict) -> dict:
    out.unlink(missing_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("PS_")}
    env.update(PS_HEX="1", PS_METRIC="ip", **extra)
    p = subprocess.run(
        [str(BIN), str(ddir), "all", str(out), "4"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(p.stdout)


def answers(path: Path) -> list[str]:
    return [line.split("|")[0].strip() for line in path.read_text().splitlines()]


def norm_cv(ddir: Path) -> float:
    meta = json.loads((ddir / "meta.json").read_text())
    X = np.fromfile(ddir / "vectors.f32", dtype=np.float32).reshape(meta["n"], meta["d"])
    n = np.linalg.norm(X.astype(np.float64), axis=1)
    return float(n.std() / n.mean())


def main(out_json: Path, dirs: list[Path], repeats: int, verify: int) -> int:
    report, failures = {}, 0
    for ddir in dirs:
        tmp = ddir / "ipsweep"
        tmp.mkdir(exist_ok=True)
        entry = {"cv": round(norm_cv(ddir), 4), "k": {}}
        for k in (10, 100):
            times = {m: [] for m in MODES}
            work = {}
            for _ in range(repeats):
                for mode, extra in MODES.items():
                    s = run(ddir, tmp / f"k{k}_{mode}.txt", {**extra, "PS_K": str(k)})
                    times[mode].append(s["mean_ms"])
                    work[mode] = {"pass1_survivors": s["pass1_survivors"], "exact": s["exact"]}
            ref = answers(tmp / f"k{k}_plain.txt")
            same = all(answers(tmp / f"k{k}_{m}.txt") == ref for m in MODES)
            cmd = [
                sys.executable,
                str(HERE / "verify_run.py"),
                str(ddir),
                "all",
                str(tmp / f"k{k}_native.txt"),
                str(verify),
                "--metric",
                "ip",
                "--k",
                str(k),
            ]
            v = json.loads(
                subprocess.run(cmd, capture_output=True, text=True, check=True)
                .stdout.strip()
                .splitlines()[-1]
            )
            ok = same and v["violations"] == 0
            failures += not ok
            med = {m: round(statistics.median(t), 3) for m, t in times.items()}
            entry["k"][k] = {"ok": ok, "median_ms": med, "work": work, "verifier": v}
            print(ddir.name, entry["cv"], k, med, "ok" if ok else "FAIL", flush=True)
        report[ddir.name] = entry
    out_json.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({"datasets": len(dirs), "failures": failures}))
    return 1 if failures else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("dirs", type=Path, nargs="+")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--verify", type=int, default=20)
    a = ap.parse_args()
    raise SystemExit(main(a.out, a.dirs, a.repeats, a.verify))
