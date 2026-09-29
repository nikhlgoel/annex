"""A/B the NumPy and native backends on the operations Annex actually performs.

    python benchmarks/backend_compare.py --n 50000 --dim 128

Prints one row per operation with the median of `--repeat` timings. Requires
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


def timed(fn: Callable[[], object], repeat: int) -> float:
    """Median microseconds per call."""
    fn()
    samples = []
    for _ in range(repeat):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1e6)
    return statistics.median(samples)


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
        np_us = timed(np_fn, args.repeat)
        if not kernel.HAS_NATIVE:
            print(f"{label:<34}{np_us:>10.1f}us{'-':>12}{'-':>10}")
            return
        rs_us = timed(rs_fn, args.repeat)
        print(f"{label:<34}{np_us:>10.1f}us{rs_us:>10.1f}us{np_us / rs_us:>9.2f}x")

    for n_keys in (8, 16, 32, 64, 256, 4096):
        keys = rng.choice(args.n, min(n_keys, args.n), replace=False).astype(np.int64)
        row(
            f"gather {n_keys} rows",
            lambda k=keys: kernel._numpy_distances(query, data[k], metric),  # noqa: SLF001
            lambda k=keys: kernel._native.gather(  # noqa: SLF001
                data, k.astype(np.uint32), query, kernel.metric_tag(metric)
            ),
        )

    row(
        f"scan all {args.n} rows",
        lambda: kernel._numpy_distances(query, data, metric),  # noqa: SLF001
        lambda: kernel.native_scan(data, query, metric),
    )

    dists = kernel.scan(data, query, metric)
    for k in (10, 100):
        row(
            f"top-{k} of {args.n}",
            lambda k=k: dists[np.argpartition(dists, k - 1)[:k]],
            lambda k=k: kernel._native.select(dists, k),  # noqa: SLF001
        )

    print(
        "\nReading: the native gather wins for the small neighbour sets an HNSW\n"
        "expansion produces and loses to BLAS past ~64 rows, which is exactly\n"
        f"why annex.kernel routes gathers natively only up to {kernel.NATIVE_GATHER_MAX} keys."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
