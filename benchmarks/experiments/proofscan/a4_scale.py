"""Phase A4 at scale: first-pass kernels, large k, range and inner product on 100k-1M vectors.

    python a4_scale.py <out.json> <dataset dir> [<dataset dir> ...]

Per dataset (prepared by prep.py), 4 threads unless stated:
  * kernels: the 10 nearest with each x86 kernel at 1 and 4 threads; answers and work counters must
    be bit-identical, timings are reported;
  * asks: k = 1, 10, 100, 1000; every vector within the median 10th and 100th nearest distance; the
    10 and 100 largest inner products. Progressive search and plain scan must agree bit for bit and
    the independent verifier must pass the first --verify queries;
  * ablation: the 10 largest inner products without the norm group (PS_NORM_GROUP=off).
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BIN = HERE / "target/release/proofscan"


def run(ddir: Path, out: Path, extra: dict, threads: int = 4) -> dict:
    out.unlink(missing_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("PS_")}
    env.update(PS_HEX="1", **extra)
    p = subprocess.run(
        [str(BIN), str(ddir), "all", str(out), str(threads)],
        env=env,
        capture_output=True,
        text=True,
    )
    if p.returncode:
        raise SystemExit(f"{ddir.name} {extra}: exit {p.returncode}\n{p.stderr}")
    return json.loads(p.stdout)


def answers(path: Path) -> list[str]:
    return [line.split("|")[0].strip() for line in path.read_text().splitlines()]


def counters(path: Path) -> list[str]:
    return [line.split("|")[1].strip() for line in path.read_text().splitlines()]


def kth(path: Path, k: int) -> list[float]:
    out = []
    for line in path.read_text().splitlines():
        tok = line.split("|")[0].split()
        out.append(struct.unpack(">d", bytes.fromhex(tok[2 * k]))[0])
    return out


def verify(ddir: Path, res: Path, extra: dict, limit: int) -> dict:
    cmd = [sys.executable, str(HERE / "verify_run.py"), str(ddir), "all", str(res), str(limit)]
    for key, flag in (("PS_K", "--k"), ("PS_RADIUS", "--radius"), ("PS_METRIC", "--metric")):
        if key in extra:
            cmd += [flag, extra[key]]
    p = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(p.stdout.strip().splitlines()[-1])


def keep(s: dict) -> dict:
    keys = (
        "mean_ms",
        "p50_ms",
        "p99_ms",
        "pass1_tighten_ms",
        "pass1_survivors",
        "exact",
        "results",
    )
    return {k: s[k] for k in keys}


def main(out_json: Path, dirs: list[Path], limit: int) -> int:
    report, failures = {}, 0
    for ddir in dirs:
        tmp = ddir / "a4"
        tmp.mkdir(exist_ok=True)
        entry: dict = {"kernels": {}, "asks": {}}
        ref = None
        for kern in ("avx512", "avx2", "scalar"):
            for t in (1, 4):
                res = tmp / f"kern_{kern}_t{t}.txt"
                s = run(ddir, res, {"PS_KERNEL": kern}, t)
                same = ref is None or (answers(res), counters(res)) == ref
                ref = ref or (answers(res), counters(res))
                failures += not same
                entry["kernels"][f"{kern}_t{t}"] = keep(s) | {"identical": same}
                print(ddir.name, kern, t, s["pass1_tighten_ms"], s["mean_ms"], same, flush=True)
        run(ddir, tmp / "plain_k100.txt", {"PS_MODE": "plain", "PS_K": "100"})
        med = {}
        for k in (10, 100):
            vals = sorted(kth(tmp / "plain_k100.txt", k))
            med[k] = vals[len(vals) // 2]
        asks = {
            "k1": {"PS_K": "1"},
            "k10": {},
            "k100": {"PS_K": "100"},
            "k1000": {"PS_K": "1000"},
            "r_med10": {"PS_RADIUS": repr(med[10])},
            "r_med100": {"PS_RADIUS": repr(med[100])},
            "ip_k10": {"PS_METRIC": "ip"},
            "ip_k100": {"PS_METRIC": "ip", "PS_K": "100"},
        }
        for name, extra in asks.items():
            prog = run(ddir, tmp / f"{name}_prog.txt", extra)
            plain = run(ddir, tmp / f"{name}_plain.txt", {**extra, "PS_MODE": "plain"})
            same = answers(tmp / f"{name}_prog.txt") == answers(tmp / f"{name}_plain.txt")
            v = verify(ddir, tmp / f"{name}_prog.txt", extra, limit)
            ok = same and v["violations"] == 0 and not v.get("publisher_gt_mismatches")
            failures += not ok
            entry["asks"][name] = {
                "ok": ok,
                "prog": keep(prog),
                "plain": keep(plain),
                "speedup": round(plain["mean_ms"] / prog["mean_ms"], 2),
                "verifier": v,
            }
            print(
                ddir.name,
                name,
                "ok" if ok else "FAIL",
                prog["mean_ms"],
                plain["mean_ms"],
                flush=True,
            )
        off = run(ddir, tmp / "ip_k10_nogroup.txt", {"PS_METRIC": "ip", "PS_NORM_GROUP": "off"})
        same = answers(tmp / "ip_k10_nogroup.txt") == answers(tmp / "ip_k10_prog.txt")
        failures += not same
        entry["ip_k10_without_norm_group"] = keep(off) | {"identical": same}
        report[ddir.name] = entry
    out_json.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({"datasets": len(dirs), "failures": failures}))
    return 1 if failures else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("dirs", type=Path, nargs="+")
    ap.add_argument("--verify", type=int, default=50, help="queries to verify per ask")
    a = ap.parse_args()
    raise SystemExit(main(a.out, a.dirs, a.verify))
