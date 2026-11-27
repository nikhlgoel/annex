"""Kernel timing in ns per vector: fast pass per instruction set, NumPy, canonical, end to end.

    python benchmarks/experiments/perf/kernel_bench.py --out benchmarks/experiments/perf/kernel-bench-results.json

The machine's timings drift by tens of percent between runs, so no variant is ever timed in one
block: every variant lives in a long-lived worker process (the instruction set of the native
kernel is fixed per process by ``ANNEX_KERNEL_ISA``, and the NumPy fallback needs a process
without the extension), and the parent asks the workers for one timing each, in turn, round after
round (A, B, C, A, B, C, ...).  Medians over the rounds are reported.

Variants, per (n, d, metric):

``fast[<isa>]``    native ``fast_scan`` forced to that instruction set
``fast[numpy]``    the NumPy fast pass (blocked ``einsum``)
``blas[old]``      what the engine ran before: ``data @ query`` (dot) or diff + einsum (L2)
``canon[rust]``    native canonical gather of 2000 random rows
``canon[numpy]``   NumPy canonical gather (``cumsum``) of the same rows
``topk[rust]``     end-to-end ``exact_topk`` (fast pass, bound, canonical re-score), k = 10
``topk[numpy]``    the same on the NumPy fallback
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

CASES = [(20_000, 128), (200_000, 128), (20_000, 768), (20_000, 1536)]
METRICS = ["l2", "dot"]
GATHER_ROWS = 2000
K = 10


# ------------------------------------------------------------------------------------ worker
def _worker(mode: str) -> None:
    import numpy as np

    if mode == "numpy":
        sys.modules["annex_kernel"] = None  # force the fallback
    from annex import kernel
    from annex.types import Metric

    if mode == "numpy":
        assert not kernel.HAS_NATIVE
    else:
        assert kernel.HAS_NATIVE and kernel.info()["isa"] == mode, kernel.info()

    state: dict = {}

    def prepare(n: int, d: int, metric: str) -> None:
        rng = np.random.default_rng(n * 31 + d)
        data = np.ascontiguousarray(rng.normal(size=(n, d)).astype(np.float32))
        if metric == "dot":
            data /= np.linalg.norm(data, axis=1, keepdims=True)
        state.update(
            data=data,
            query=np.ascontiguousarray(data[7] + 0.01),
            norms=kernel.row_norms(data),
            keys=np.sort(rng.choice(n, GATHER_ROWS, replace=False)).astype(np.int64),
            metric=Metric(metric),
        )

    def fn_for(variant: str):
        data, query, keys, metric = state["data"], state["query"], state["keys"], state["metric"]
        if variant.startswith("fast"):
            if mode == "numpy":
                return lambda: kernel._fast_scan_numpy(data, query, metric), len(data)  # noqa: SLF001
            return lambda: kernel.fast_scan(data, query, metric), len(data)
        if variant == "blas[old]":

            def old():
                if metric is Metric.L2:
                    diff = data - query
                    return np.einsum("ij,ij->i", diff, diff, dtype=np.float32)
                return data @ query

            return old, len(data)
        if variant.startswith("canon"):
            if mode == "numpy":
                return lambda: kernel._canon_rows_numpy(data[keys], query, metric), keys.size  # noqa: SLF001
            return lambda: kernel.canon_gather(data, keys, query, metric), keys.size
        if variant.startswith("topk"):
            return lambda: kernel.exact_topk(data, state["norms"], query, metric, K), len(data)
        raise ValueError(variant)

    for line in sys.stdin:
        cmd = json.loads(line)
        if cmd["op"] == "prepare":
            prepare(*cmd["case"])
            print(json.dumps({"ok": True}), flush=True)
        elif cmd["op"] == "time":
            fn, count = fn_for(cmd["variant"])
            fn()
            samples = []
            for _ in range(cmd["reps"]):
                t0 = time.perf_counter_ns()
                fn()
                samples.append(time.perf_counter_ns() - t0)
            extra = {}
            if cmd["variant"].startswith("topk"):
                extra["candidates"] = kernel.info()["canonical_candidates_last"]
            print(
                json.dumps({"ns_per_vec": statistics.median(samples) / count, **extra}), flush=True
            )
        elif cmd["op"] == "quit":
            return


# ------------------------------------------------------------------------------------ parent
class Worker:
    def __init__(self, label: str, mode: str, native_path: str | None) -> None:
        env = dict(os.environ)
        if mode != "numpy":
            env["ANNEX_KERNEL_ISA"] = mode
            if native_path:
                env["PYTHONPATH"] = os.pathsep.join(
                    filter(None, [native_path, env.get("PYTHONPATH")])
                )
        self.label = label
        self.proc = subprocess.Popen(
            [sys.executable, __file__, "--worker", mode],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            env=env,
        )

    def ask(self, **cmd):
        assert self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(json.dumps(cmd) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"worker {self.label} died")
        return json.loads(line)

    def close(self) -> None:
        assert self.proc.stdin
        self.proc.stdin.write(json.dumps({"op": "quit"}) + "\n")
        self.proc.stdin.flush()
        self.proc.wait(timeout=30)


def _isas(native_path: str | None) -> list[str]:
    env = dict(os.environ)
    if native_path:
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [native_path, env.get("PYTHONPATH")]))
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            "import annex_kernel as k; print(' '.join(k.available_isa_names()))",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.split()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--native-path", default=os.environ.get("ANNEX_KERNEL_TEST_PATH"))
    ap.add_argument("--quick", action="store_true", help="only the first case, three rounds")
    args = ap.parse_args()
    if args.worker:
        _worker(args.worker)
        return 0

    isas = _isas(args.native_path)
    workers = {"numpy": Worker("numpy", "numpy", None)}
    for isa in isas:
        workers[isa] = Worker(isa, isa, args.native_path)
    best = isas[-1]
    plan: list[tuple[str, str, str]] = []  # (variant, worker, label)
    for isa in isas:
        plan.append((f"fast[{isa}]", isa, "fast"))
    plan += [
        ("fast[numpy]", "numpy", "fast"),
        ("blas[old]", "numpy", "blas[old]"),
        ("canon[rust]", best, "canon"),
        ("canon[numpy]", "numpy", "canon"),
        ("topk[rust]", best, "topk"),
        ("topk[numpy]", "numpy", "topk"),
    ]
    cases = CASES[:1] if args.quick else CASES
    rounds = 3 if args.quick else args.rounds
    results: dict = {}
    try:
        for n, d in cases:
            for metric in METRICS:
                key = f"{metric} {n}x{d}"
                for w in workers.values():
                    w.ask(op="prepare", case=[n, d, metric])
                reps = max(5, min(60, int(3e7 / (n * d))))
                samples: dict[str, list[float]] = {name: [] for name, _, _ in plan}
                cand: list[int] = []
                for _ in range(rounds):  # A, B, C, ..., A, B, C, ...
                    for name, worker, kind in plan:
                        reply = workers[worker].ask(op="time", variant=kind, reps=reps)
                        samples[name].append(reply["ns_per_vec"])
                        if "candidates" in reply and name == "topk[rust]":
                            cand.append(reply["candidates"])
                results[key] = {
                    name: {
                        "median_ns_per_vec": round(statistics.median(v), 2),
                        "rounds": [round(x, 2) for x in v],
                    }
                    for name, v in samples.items()
                }
                results[key]["topk_candidates"] = cand[-1] if cand else None
                row = "  ".join(
                    f"{k}={v['median_ns_per_vec']:.1f}"
                    for k, v in results[key].items()
                    if isinstance(v, dict)
                )
                print(f"{key:<16} {row}", flush=True)
    finally:
        for w in workers.values():
            w.close()
    doc = {
        "machine": {"platform": platform.platform(), "cpus": os.cpu_count(), "isas": isas},
        "rounds": rounds,
        "unit": "median ns per vector over interleaved rounds (canon: per gathered row)",
        "cases": results,
    }
    if args.out:
        args.out.write_text(json.dumps(doc, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
