"""Ground truth for the autotuner: real runs over datasets x sizes x schedules, plus the plain scan.

Each (dataset, size) is prepared once per schedule; 50 evaluation queries (the first 50 test queries).
Per-stage times, survivors per level and exact counts are recorded for fitting and validating the
cost model."""

import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PS = HERE.parent / "proofscan"
PY = sys.executable
S = Path(sys.argv[1])
OUT = S / "grid"
SCHEDULES = ("1,2,3,4", "2,3,4,6", "3,4,5,7", "4,5,6,8")
DATASETS = [
    (
        "sift-128",
        "hdf5-l2",
        S / "data/sift-128-euclidean.hdf5",
        (10_000, 30_000, 100_000, 300_000),
        None,
    ),
    (
        "glove-100",
        "hdf5-angular",
        S / "data/glove-100-angular.hdf5",
        (10_000, 30_000, 100_000, 300_000),
        None,
    ),
    (
        "deep-96",
        "hdf5-angular",
        S / "data/deep-image-96-angular.hdf5",
        (10_000, 30_000, 100_000, 300_000),
        None,
    ),
    ("bge-384", "npy", S / "emb/quora_docs.npy", (10_000, 30_000, 100_000, 200_000), None),
    ("oai-1536", "parquet", S / "data/oai", (10_000, 30_000, 100_000, 150_000), 1536),
]


def run_engine(d, mode):
    env = dict(os.environ, PS_MODE=mode)
    p = subprocess.run(
        [str(PS / "target/release/proofscan"), str(d), "all", str(d / f"res_{mode}.txt"), "4"],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    return json.loads(p.stdout.strip().splitlines()[-1])


done_path = OUT / "grid.json"
rows = json.loads(done_path.read_text()) if done_path.exists() else []
done = {(r["dataset"], r["n"], r["schedule"]) for r in rows}
for name, kind, path, sizes, dims in DATASETS:
    for n in sizes:
        plain_done = next((r for r in rows if r["dataset"] == name and r["n"] == n), None)
        plain_done = (
            {"p50_ms": plain_done["plain_p50_ms"], "mean_ms": plain_done["plain_mean_ms"]}
            if plain_done
            else None
        )
        keep_dir = None
        for sch in SCHEDULES:
            if (name, n, sch) in done:
                continue
            d = OUT / f"{name}_{n}_{sch.replace(',', '')}"
            cmd = [
                PY,
                str(PS / "prep.py"),
                "--data",
                str(path),
                "--kind",
                kind,
                "--n",
                str(n),
                "--queries",
                "150",
                "--levels",
                sch,
                "--out",
                str(d),
            ]
            if dims:
                cmd += ["--dims", str(dims)]
            subprocess.run(cmd, check=True, capture_output=True)
            r = run_engine(d, "progressive")
            row = {
                "dataset": name,
                "n": n,
                "schedule": sch,
                "d": r["d"],
                **{f"prog_{k}": v for k, v in r.items()},
            }
            if plain_done is None:
                plain_done = run_engine(d, "plain")
            row["plain_p50_ms"] = plain_done["p50_ms"]
            row["plain_mean_ms"] = plain_done["mean_ms"]
            # keep one copy of the vectors per (dataset, n) for the tuner; drop the rest to save disk
            if keep_dir is None:
                keep_dir = d
            else:
                for f in ("vectors.f32", "codes.u8", "pass1.u8"):
                    (d / f).unlink(missing_ok=True)
            for f in d.glob("res_*.txt"):
                f.unlink()
            row["dir"] = str(d)
            row["vectors_dir"] = str(keep_dir)
            rows.append(row)
            print(
                json.dumps(
                    {
                        k: row[k]
                        for k in (
                            "dataset",
                            "n",
                            "schedule",
                            "prog_mean_ms",
                            "plain_mean_ms",
                            "prog_pass1_survivors",
                        )
                    }
                ),
                flush=True,
            )
        (OUT / "grid.json").write_text(json.dumps(rows, indent=1))
