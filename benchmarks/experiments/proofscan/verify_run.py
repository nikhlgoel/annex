"""Verify a proofscan result file with the independent verifier and, when available,
the dataset publisher's own ground truth (ann-benchmarks `neighbors`).

Pass --k, --radius, --metric and --min-ip with the values the run used (PS_K, PS_RADIUS,
PS_METRIC, PS_MIN_IP); --k 0 means no limit."""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "audit"))
from verify import check, check_ip, max_norm  # noqa: E402


def number(tok: str) -> float:
    """A distance as printed by proofscan: decimal, or the f64 bit pattern in hex (PS_HEX)."""
    if len(tok) == 16 and all(c in "0123456789abcdef" for c in tok):
        return struct.unpack(">d", bytes.fromhex(tok))[0]
    return float(tok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("mask")
    ap.add_argument("result")
    ap.add_argument("limit", type=int, nargs="?", default=10**9)
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--radius", type=float, default=None)
    ap.add_argument("--metric", choices=("l2", "ip"), default="l2")
    ap.add_argument("--min-ip", type=float, default=None)
    args = ap.parse_args()
    d_dir, mask_path, res_path, limit = args.data, args.mask, args.result, args.limit
    bounded = args.radius is not None or args.min_ip is not None
    k = (None if bounded else 10) if args.k is None else (args.k or None)
    meta = json.loads((d_dir / "meta.json").read_text())
    n, d = meta["n"], meta["d"]
    X = np.fromfile(d_dir / "vectors.f32", dtype=np.float32).reshape(n, d)
    Q = np.fromfile(d_dir / "queries.f32", dtype=np.float32).reshape(-1, d)
    if mask_path == "all":
        elig = np.ones(n, bool)
    else:
        bits = np.unpackbits(np.fromfile(mask_path, dtype=np.uint8), bitorder="little")
        elig = bits[:n].astype(bool)
    gt = (
        np.fromfile(d_dir / "gt10.i32", dtype=np.int32).reshape(-1, 10)
        if meta.get("has_gt")
        and mask_path == "all"
        and k == 10
        and not bounded
        and args.metric == "l2"
        else None
    )
    xmax = max_norm(X) if args.metric == "ip" else None
    lines = Path(res_path).read_text().splitlines()
    if len(lines) != len(Q):
        raise SystemExit(f"result file has {len(lines)} answers for {len(Q)} queries")
    bad, third_party_mismatch, checked = 0, 0, 0
    for qi, line in enumerate(lines[:limit]):
        parts = line.split()
        cnt = int(parts[0])
        ids = [int(parts[1 + 2 * i]) for i in range(cnt)]
        dists = [number(parts[2 + 2 * i]) for i in range(cnt)]
        if args.metric == "ip":
            errs = check_ip(X, elig, Q[qi], k, ids, dists, args.min_ip, xmax)
        else:
            errs = check(X, elig, Q[qi], k, ids, dists, args.radius)
        checked += 1
        if errs:
            bad += 1
            print(f"query {qi}: {errs}")
        if gt is not None:
            q = Q[qi].astype(np.float64)
            gd = np.sort(((X[gt[qi]].astype(np.float64) - q) ** 2).sum(1))
            od = np.sort(np.asarray(dists))
            if not np.allclose(gd, od, rtol=1e-6, atol=1e-9):
                third_party_mismatch += 1
                print(f"query {qi}: differs from publisher ground truth {gd[-1]} vs {od[-1]}")
    print(
        json.dumps(
            {
                "checked": checked,
                "violations": bad,
                "publisher_gt_mismatches": third_party_mismatch if gt is not None else None,
            }
        )
    )


if __name__ == "__main__":
    main()
