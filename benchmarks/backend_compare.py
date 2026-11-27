"""A/B the NumPy and native backends on the operations Annex actually performs.

    python benchmarks/backend_compare.py --n 50000 --dim 128

Prints one row per operation with the median of `--repeat` interleaved timings. Requires
``annex-kernel`` to be installed for the native column; without it the script
says so and reports the NumPy column only.
"""

from __future__ import annotations

import argparse
import statistics
import time
from collections.abc import Callable

import numpy as np

from annex import kernel
from annex.types import Metric
from annex.util.math import l2_normalize


def timed_pair(
    a: Callable[[], object], b: Callable[[], object], repeat: int
) -> tuple[float, float]:
    """Median microseconds per call of ``a`` and ``b``, interleaved (A, B, A, B, ...) so that
    machine drift hits both alike."""
    a()
    b()
    sa: list[float] = []
    sb: list[float] = []
    for _ in range(repeat):
        for fn, out in ((a, sa), (b, sb)):
            start = time.perf_counter()
            fn()
            out.append((time.perf_counter() - start) * 1e6)
    return statistics.median(sa), statistics.median(sb)


def main() -> int:
    parser = argparse.ArgumentParser(description="Annex backend comparison")
    parser.add_argument("--n", type=int, default=50_000)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--repeat", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    data = np.ascontiguousarray(l2_normalize(rng.normal(size=(args.n, args.dim)).astype("float32")))
    query = np.ascontiguousarray(data[7])
    metric = Metric.COSINE

    print(f"\nAnnex backend comparison - n={args.n} dim={args.dim} metric={metric.value}")
    print(
        f"native backend: {'annex-kernel ' + str(kernel.NATIVE_VERSION) if kernel.HAS_NATIVE else 'NOT INSTALLED'}\n"
    )
    print(f"{'operation':<34}{'numpy':>12}{'rust':>12}{'speedup':>10}")
    print("-" * 68)

    def row(label: str, np_fn, rs_fn) -> None:
        if not kernel.HAS_NATIVE:
            np_us = timed_pair(np_fn, np_fn, args.repeat)[0]
            print(f"{label:<34}{np_us:>10.1f}us{'-':>12}{'-':>10}")
            return
        np_us, rs_us = timed_pair(np_fn, rs_fn, args.repeat)
        print(f"{label:<34}{np_us:>10.1f}us{rs_us:>10.1f}us{np_us / rs_us:>9.2f}x")

    tag = kernel.metric_tag(metric)
    for n_keys in (8, 32, 256, 4096):
        keys = rng.choice(args.n, min(n_keys, args.n), replace=False).astype(np.int64)
        row(
            f"canonical gather {n_keys} rows",
            lambda k=keys: kernel._canon_rows_numpy(data[k], query, metric),  # noqa: SLF001
            lambda k=keys: kernel._native.canon_gather(  # noqa: SLF001
                data, k.astype(np.uint32), query, tag
            ),
        )

    row(
        f"fast scan all {args.n} rows",
        lambda: kernel._fast_rows(query, data, metric),  # noqa: SLF001
        lambda: kernel._native.fast_scan(data, query, tag),  # noqa: SLF001
    )

    dists = kernel._fast_rows(query, data, metric)  # noqa: SLF001
    for k in (10, 100):
        row(
            f"top-{k} of {args.n}",
            lambda k=k: dists[np.argpartition(dists, k - 1)[:k]],
            lambda k=k: kernel._native.select(dists, k),  # noqa: SLF001
        )

    print(
        "\nReading: both columns give the same canonical results (the fast pass is only\n"
        "an estimate that annex.kernel.exact_topk bounds and re-scores), so the native\n"
        "backend changes latency, never answers.  Timings are interleaved A/B medians."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
