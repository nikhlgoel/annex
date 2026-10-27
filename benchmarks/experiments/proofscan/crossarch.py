"""Cross-architecture determinism and representation independence, compared bit for bit.

Every answer is printed as (id, IEEE-754 bits of its exact distance), plus the run's work counters.
Rules checked:
  same representation, any machine and first-pass kernel (x86 AVX-512, AVX2, scalar; aarch64 NEON,
  scalar; wasm32), any thread count:
      identical answers AND identical work counters (the proof itself is reproducible)
  any representation (schedule) and the plain scan: identical answers (R1, representation independence)

Builds: native x86_64, aarch64-unknown-linux-gnu (run under qemu-aarch64-static), wasm32-wasip1 (run
under Node's built-in WASI, one thread).

    python crossarch.py <scratch dir>
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable

DATASETS = (  # name, prep args
    (
        "sift20k",
        [
            "--kind",
            "hdf5",
            "--data",
            "{S}/data/sift-128-euclidean.hdf5",
            "--n",
            "20000",
            "--queries",
            "40",
        ],
    ),
    (
        "bge20k",
        ["--kind", "npy", "--data", "{S}/emb/quora_docs.npy", "--n", "20000", "--queries", "40"],
    ),
    (
        "cancel_d256",
        [
            "--kind",
            "npy",
            "--data",
            "{S}/numatk/cancel_rank1_d256_docs.npy",
            "--n",
            "4000",
            "--queries",
            "40",
        ],
    ),
    (
        "mixed_d512",
        [
            "--kind",
            "npy",
            "--data",
            "{S}/numatk/mixed_1e8_1e-6_d512_docs.npy",
            "--n",
            "4000",
            "--queries",
            "40",
        ],
    ),
)
SCHEDULES = ("1,2,3,4", "4,5,6,8")

WASI_RUNNER = """
import { readFile } from 'node:fs/promises';
import { WASI } from 'node:wasi';
const [wasmPath, host, ...args] = process.argv.slice(2);
const env = { PS_HEX: '1' };
if (process.env.PS_MODE) env.PS_MODE = process.env.PS_MODE;
const wasi = new WASI({ version: 'preview1', args: ['proofscan', ...args], env, preopens: { '/w': host } });
const mod = await WebAssembly.compile(await readFile(wasmPath));
wasi.start(await WebAssembly.instantiate(mod, wasi.getImportObject()));
"""


def build():
    env = dict(os.environ)
    subprocess.run(
        ["cargo", "build", "--release", "-q"],
        cwd=HERE,
        check=True,
        env=dict(env, RUSTFLAGS="-C target-cpu=native"),
    )
    subprocess.run(
        ["cargo", "build", "--release", "-q", "--target", "aarch64-unknown-linux-gnu"],
        cwd=HERE,
        check=True,
        env=dict(env, CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER="aarch64-linux-gnu-gcc"),
    )
    subprocess.run(
        ["cargo", "build", "--release", "-q", "--target", "wasm32-wasip1"],
        cwd=HERE,
        check=True,
        env=env,
    )
    return {
        "x86": HERE / "target/release/proofscan",
        "arm": HERE / "target/aarch64-unknown-linux-gnu/release/proofscan",
        "wasm": HERE / "target/wasm32-wasip1/release/proofscan.wasm",
    }


def run(variant, bins, ddir: Path, root: Path, out: Path):
    arch, mode, threads, kernel = variant
    env = dict(os.environ, PS_HEX="1")
    for k in ("PS_SCALAR", "PS_MODE", "PS_KERNEL"):
        env.pop(k, None)
    if mode == "plain":
        env["PS_MODE"] = "plain"
    if kernel:
        env["PS_KERNEL"] = kernel
    if arch == "x86":
        cmd = [str(bins["x86"]), str(ddir), "all", str(out), str(threads)]
    elif arch == "arm":
        cmd = [
            "qemu-aarch64-static",
            "-L",
            "/usr/aarch64-linux-gnu",
            str(bins["arm"]),
            str(ddir),
            "all",
            str(out),
            str(threads),
        ]
    else:
        rel = lambda p: "/w/" + p.relative_to(root).as_posix()  # noqa: E731
        # Node 22.22 segfaults when a GC runs inside a WASI call made as a V8 fast API call (seen once wasm
        # memory passes ~30 MB: uvwasi_path_open -> external-memory pressure -> GC walks the wasm frame)
        cmd = [
            "node",
            "--no-warnings",
            "--no-turbo-fast-api-calls",
            str(root / "wasi_runner.mjs"),
            str(bins["wasm"]),
            str(root),
            rel(ddir),
            "all",
            rel(out),
            "1",
        ]
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
    if p.returncode or not out.exists():
        return None, p.stderr[-400:]
    return out.read_text().splitlines(), ""


def main(S: Path) -> int:
    root = S / "xarch"
    root.mkdir(exist_ok=True)
    (root / "wasi_runner.mjs").write_text(WASI_RUNNER)
    bins = build()
    variants = [  # (machine, strategy, threads, first-pass kernel; None = the machine's best)
        ("x86", "prog", 4, "avx512"),
        ("x86", "prog", 1, "avx512"),
        ("x86", "prog", 4, "avx2"),
        ("x86", "prog", 1, "avx2"),
        ("x86", "prog", 1, "scalar"),
        ("arm", "prog", 1, "neon"),
        ("arm", "prog", 1, "scalar"),
        ("wasm", "prog", 1, None),
        ("x86", "plain", 4, None),
        ("arm", "plain", 1, None),
        ("wasm", "plain", 1, None),
    ]
    report = {}
    for name, args in DATASETS:
        answers = {}  # (schedule, variant) -> answer lines
        for sch in SCHEDULES:
            ddir = root / f"{name}_{sch.replace(',', '')}"
            if not (ddir / "meta.json").exists():
                a = [x.format(S=S) for x in args]
                subprocess.run(
                    [PY, str(HERE / "prep.py"), *a, "--levels", sch, "--out", str(ddir)],
                    check=True,
                    capture_output=True,
                )
            for v in variants:
                if v[1] == "plain" and sch != SCHEDULES[0]:
                    continue  # the plain scan does not read the representation
                lines, err = run(
                    v,
                    bins,
                    ddir,
                    root,
                    ddir / f"res_{v[0]}_{v[1]}_t{v[2]}_{v[3] or 'default'}.txt",
                )
                answers[(sch, v)] = lines
                if lines is None:
                    print(f"{name} {sch} {v}: FAILED {err}")
        ok = {k: v for k, v in answers.items() if v is not None}
        res_only = {k: [ln.split(" | ")[0] for ln in v] for k, v in ok.items()}
        ref_key = (SCHEDULES[0], variants[0])
        ref = res_only[ref_key]
        answer_mismatch = [f"{k[0]} {k[1]}" for k, v in res_only.items() if v != ref]
        work_mismatch = []
        for sch in SCHEDULES:
            prog = {k: v for k, v in ok.items() if k[0] == sch and k[1][1] == "prog"}
            base = prog.get((sch, variants[0]))
            work_mismatch += [f"{k[0]} {k[1]}" for k, v in prog.items() if v != base]
        report[name] = {
            "runs": len(ok),
            "failed": len(answers) - len(ok),
            "queries": len(ref),
            "answer_mismatches": answer_mismatch,
            "work_counter_mismatches": work_mismatch,
        }
        print(name, json.dumps(report[name]), flush=True)
    (HERE / "crossarch-results.json").write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1])))
