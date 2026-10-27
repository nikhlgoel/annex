"""Verify a proofscan result file with the independent verifier and, when available,
the dataset publisher's own ground truth (ann-benchmarks `neighbors`)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "audit"))
from verify import check  # noqa: E402


def main():
    d_dir, mask_path, res_path = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    limit = int(sys.argv[4]) if len(sys.argv) > 4 else 10**9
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
        if meta.get("has_gt") and mask_path == "all"
        else None
    )
    lines = Path(res_path).read_text().splitlines()
    if len(lines) != len(Q):
        raise SystemExit(f"result file has {len(lines)} answers for {len(Q)} queries")
    bad, third_party_mismatch, checked = 0, 0, 0
    for qi, line in enumerate(lines[:limit]):
        parts = line.split()
        cnt = int(parts[0])
        ids = [int(parts[1 + 2 * i]) for i in range(cnt)]
        dists = [float(parts[2 + 2 * i]) for i in range(cnt)]
        errs = check(X, elig, Q[qi], 10, ids, dists)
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
