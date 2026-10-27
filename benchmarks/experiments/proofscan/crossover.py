"""Where does the progressive proof beat a plain canonical scan? Sweep collection size per dataset."""

import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable
S = Path(sys.argv[1])
cases = [
    (
        "sift-128",
        "hdf5-l2",
        str(S / "data/sift-128-euclidean.hdf5"),
        "2,3,4,6",
        (10_000, 30_000, 100_000, 300_000, 1_000_000),
        None,
    ),
    (
        "bge-384",
        "npy",
        str(S / "emb/quora_docs.npy"),
        "1,2,3,4",
        (10_000, 30_000, 100_000, 200_000),
        None,
    ),
    (
        "oai-1536",
        "parquet",
        str(S / "data/oai"),
        "3,4,5,7",
        (10_000, 30_000, 100_000, 150_000),
        1536,
    ),
]
rows = []
for name, kind, data, levels, sizes, dims in cases:
    for n in sizes:
        out = S / "xover" / f"{name}_{n}"
        cmd = [
            PY,
            str(HERE / "prep.py"),
            "--data",
            data,
            "--kind",
            kind,
            "--n",
            str(n),
            "--queries",
            "100",
            "--levels",
            levels,
            "--out",
            str(out),
        ]
        if dims:
            cmd += ["--dims", str(dims)]
        subprocess.run(cmd, check=True, capture_output=True)
        r = {}
        for mode in ("progressive", "plain"):
            env = dict(os.environ, PS_MODE=mode)
            p = subprocess.run(
                [
                    str(HERE / "target/release/proofscan"),
                    str(out),
                    "all",
                    str(out / f"res_{mode}.txt"),
                    "4",
                ],
                capture_output=True,
                text=True,
                env=env,
                check=True,
            )
            r[mode] = json.loads(p.stdout.strip().splitlines()[-1])
        row = {
            "dataset": name,
            "n": n,
            "progressive_p50_ms": r["progressive"]["p50_ms"],
            "plain_p50_ms": r["plain"]["p50_ms"],
            "speedup": round(r["plain"]["p50_ms"] / r["progressive"]["p50_ms"], 2),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
(S / "xover" / "crossover.json").write_text(json.dumps(rows, indent=1))
