"""First-pass kernel timing: each kernel at 1 and 4 threads, for one or more builds, interleaved.

    python kernel_bench.py <out.json> <dataset dir> label=binary [label=binary ...] [--repeats 5]

Runs the 10-nearest query set with every kernel the machine has (avx512, avx2, scalar), in rounds so
that slow drift on a shared machine hits every build alike, and reports the median over rounds of
the first-pass-plus-tightening time and of the total. Every run must return the same answers and
work counters, bit for bit.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
from pathlib import Path

KERNELS = ("avx512", "avx2", "scalar")


def run(binary: str, ddir: Path, out: Path, kernel: str, threads: int) -> dict:
    out.unlink(missing_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("PS_")}
    env.update(PS_HEX="1", PS_KERNEL=kernel)
    p = subprocess.run(
        [binary, str(ddir), "all", str(out), str(threads)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(p.stdout)


def main(out_json: Path, ddir: Path, builds: dict[str, str], repeats: int) -> int:
    tmp = ddir / "kbench"
    tmp.mkdir(exist_ok=True)
    times: dict[str, dict[str, list]] = {}
    ref, mismatches = None, []
    for r in range(repeats):
        for label, binary in builds.items():
            for kern in KERNELS:
                for t in (1, 4):
                    key = f"{kern}_t{t}"
                    res = tmp / f"{label}_{key}.txt"
                    s = run(binary, ddir, res, kern, t)
                    slot = times.setdefault(label, {}).setdefault(key, [])
                    slot.append((s["pass1_tighten_ms"], s["mean_ms"]))
                    body = res.read_text()
                    if ref is None:
                        ref = body
                    elif body != ref:
                        mismatches.append(f"{label} {key} round {r}")
        print("round", r + 1, "done", flush=True)
    report = {
        "dataset": ddir.name,
        "repeats": repeats,
        "mismatches": mismatches,
        "median_ms": {
            label: {
                key: {
                    "pass1_tighten": round(statistics.median(v[0] for v in vals), 3),
                    "total": round(statistics.median(v[1] for v in vals), 3),
                }
                for key, vals in per.items()
            }
            for label, per in times.items()
        },
    }
    out_json.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report["median_ms"]), "mismatches", len(mismatches))
    return 1 if mismatches else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("data", type=Path)
    ap.add_argument("builds", nargs="+", help="label=path/to/proofscan")
    ap.add_argument("--repeats", type=int, default=5)
    a = ap.parse_args()
    raise SystemExit(main(a.out, a.data, dict(b.split("=", 1) for b in a.builds), a.repeats))
