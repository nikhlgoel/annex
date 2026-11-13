"""Cross-architecture determinism and representation independence, compared bit for bit.

Every answer is printed as (id, IEEE-754 bits of its exact distance), plus the run's work counters.
Rules checked:
  same representation, any machine and first-pass kernel (x86 AVX-512, AVX2, scalar; aarch64 NEON,
  scalar; wasm32), any thread count:
      identical answers AND identical work counters (the proof itself is reproducible)
  any representation (schedule) and the plain scan: identical answers (R1, representation independence)

Builds: native x86_64, aarch64-unknown-linux-gnu (run under qemu-aarch64-static), wasm32-wasip1 (run
under Node's built-in WASI, one thread).

    python crossarch.py <scratch dir> [--ask LABEL ...]

Asks (default: the 10 nearest): k1000; range_med10 (every vector within the median 10th nearest
distance of the default answers); ip_k10 and ip_k100 (largest inner products, bounds chosen
automatically); ip_native_k10 and ip_native_k100 (the same with native score bounds forced). Results
for asks other than the default go to crossarch-asks-results.json.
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
TARGET = Path(os.environ.get("CARGO_TARGET_DIR", HERE / "target"))  # builds land here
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
for (const [k, v] of Object.entries(process.env)) if (k.startsWith('PS_')) env[k] = v;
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
        "x86": TARGET / "release/proofscan",
        "arm": TARGET / "aarch64-unknown-linux-gnu/release/proofscan",
        "wasm": TARGET / "wasm32-wasip1/release/proofscan.wasm",
    }


ASKS = {
    "default": lambda ddir: {},
    "k1000": lambda ddir: {"PS_K": "1000"},
    "range_med10": lambda ddir: {"PS_RADIUS": repr(median_kth(ddir, 10))},
    "ip_k10": lambda ddir: {"PS_METRIC": "ip"},
    "ip_k100": lambda ddir: {"PS_METRIC": "ip", "PS_K": "100"},
    "ip_native_k10": lambda ddir: {"PS_METRIC": "ip", "PS_IP_BOUNDS": "native"},
    "ip_native_k100": lambda ddir: {"PS_METRIC": "ip", "PS_IP_BOUNDS": "native", "PS_K": "100"},
}


def median_kth(ddir: Path, k: int) -> float:
    """Median over queries of the k-th distance in the default x86 answers."""
    vals = []
    for line in (ddir / "res_x86_prog_t4_avx512.txt").read_text().splitlines():
        tok = line.split(" | ")[0].split()
        vals.append(struct.unpack(">d", bytes.fromhex(tok[2 * k]))[0])
    return sorted(vals)[len(vals) // 2]


def run(variant, bins, ddir: Path, root: Path, out: Path, ask: dict):
    arch, mode, threads, kernel = variant
    env = {k: v for k, v in os.environ.items() if not k.startswith("PS_")}
    env.update(PS_HEX="1", **ask)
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


def main(S: Path, asks: list[str]) -> int:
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
    reports = {}
    for label in asks:
        reports[label] = check(S, root, bins, variants, label)
    if asks == ["default"]:
        (HERE / "crossarch-results.json").write_text(
            json.dumps(reports["default"], indent=2) + "\n"
        )
    else:
        (HERE / "crossarch-asks-results.json").write_text(json.dumps(reports, indent=2) + "\n")
    return 0


def check(S: Path, root: Path, bins, variants, label: str) -> dict:
    report = {}
    for name, args in DATASETS:
        ask = None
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
            if ask is None:
                ask = ASKS[label](ddir)  # from the first schedule, so every run asks the same
            tag = "" if label == "default" else f"_{label}"
            for v in variants:
                if v[1] == "plain" and sch != SCHEDULES[0]:
                    continue  # the plain scan does not read the representation
                lines, err = run(
                    v,
                    bins,
                    ddir,
                    root,
                    ddir / f"res_{v[0]}_{v[1]}_t{v[2]}_{v[3] or 'default'}{tag}.txt",
                    ask,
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
        if label != "default":  # the shared answer must also be correct
            first = root / f"{name}_{SCHEDULES[0].replace(',', '')}"
            flags = {"PS_K": "--k", "PS_RADIUS": "--radius", "PS_METRIC": "--metric"}
            cmd = [PY, str(HERE / "verify_run.py"), str(first), "all"]
            cmd.append(str(first / f"res_x86_prog_t4_avx512_{label}.txt"))
            for key, flag in flags.items():
                if key in ask:
                    cmd += [flag, ask[key]]
            out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
            report[name]["verifier"] = json.loads(out.strip().splitlines()[-1])
        print(label, name, json.dumps(report[name]), flush=True)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("scratch", type=Path)
    ap.add_argument("--ask", action="append", choices=sorted(ASKS))
    a = ap.parse_args()
    raise SystemExit(main(a.scratch, a.ask or ["default"]))
