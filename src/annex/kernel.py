"""Optional native acceleration.

Annex runs on NumPy alone.  When the ``annex-kernel`` extension module (a small
Rust crate, see ``kernel/``) is installed, three hot operations are routed to it
instead:

===============  =========================================================
``gather``       distances from a query to a *small* scattered set of rows
``select``       the ``k`` smallest distances
===============  =========================================================

Which operations get routed there was decided by measurement, not by
assumption - and the measurement said something counter-intuitive:

* **NumPy wins the dense scan.** ``data @ query`` over 50k x 128 is a BLAS
  ``sgemv``: multi-threaded, hand-tuned AVX. The scalar Rust loop is ~12x
  slower. So ``scan`` stays in NumPy, and the Rust ``scan`` exists only for the
  WASM build that powers the website demo.
* **Rust wins the small gather.** For the 16-32 neighbours an HNSW expansion
  actually touches, ``data[keys] @ query`` spends most of its time allocating
  and filling a temporary; the kernel is 2-3x faster there and falls behind
  again past ~64 keys. Hence :data:`NATIVE_GATHER_MAX`.
* **Rust wins top-k.** A bounded ``O(n log k)`` selection beats
  ``argpartition`` + ``argsort`` by ~2.8x on 50k candidates.

The two backends are required to be *numerically interchangeable*: the test
suite runs the same assertions against both, so enabling the extension can
change latency but never results.

``python -m annex.kernel`` prints which backend is active and a quick
side-by-side timing.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .types import Metric

try:  # pragma: no cover - import path depends on whether the wheel is installed
    import annex_kernel as _native

    HAS_NATIVE = True
    NATIVE_VERSION: str | None = getattr(_native, "__version__", None)
except ImportError:  # pragma: no cover - the pure-Python path
    _native = None
    HAS_NATIVE = False
    NATIVE_VERSION = None

#: Name of the active backend, for stats payloads and the CLI.
BACKEND = "rust" if HAS_NATIVE else "numpy"

#: Above this many candidates BLAS wins and the gather path stays in NumPy.
#: The crossover was measured, not guessed - see ``docs/BENCHMARKS.md``.
NATIVE_GATHER_MAX = 48

_TAGS = {Metric.L2: 0, Metric.COSINE: 1, Metric.DOT: 2}


def metric_tag(metric: Metric) -> int:
    """Integer tag the native kernel uses for a metric."""
    return _TAGS[metric]


def gather(data: np.ndarray, keys: np.ndarray, query: np.ndarray, metric: Metric) -> np.ndarray:
    """Distances from ``query`` to ``data[keys]``.

    Falls back to NumPy for small key sets, where the cost of crossing the FFI
    boundary and widening ``keys`` to ``uint32`` exceeds the saving.
    """
    if keys.size == 0:
        return np.empty(0, dtype=np.float32)
    if HAS_NATIVE and keys.size <= NATIVE_GATHER_MAX:
        return _native.gather(
            data, np.ascontiguousarray(keys, dtype=np.uint32), query, metric_tag(metric)
        )
    return _numpy_distances(query, data[keys], metric)


def scan(data: np.ndarray, query: np.ndarray, metric: Metric) -> np.ndarray:
    """Distances from ``query`` to every row of ``data``.

    Deliberately always NumPy: this reduces to a BLAS ``sgemv``, which the
    scalar kernel cannot match.  Kept as a named function so the exact-scan path
    has one obvious home and the decision is visible rather than implicit.
    """
    if data.shape[0] == 0:
        return np.empty(0, dtype=np.float32)
    return _numpy_distances(query, data, metric)


def native_scan(data: np.ndarray, query: np.ndarray, metric: Metric) -> np.ndarray:
    """Force the native scan.  Used only by the backend comparison benchmark."""
    if not HAS_NATIVE:  # pragma: no cover - depends on the install
        raise RuntimeError("annex-kernel is not installed")
    return _native.scan(np.ascontiguousarray(data), query, metric_tag(metric))


def select(dists: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """The ``k`` smallest distances, ascending, as ``(positions, values)``."""
    k = min(k, dists.size)
    if k <= 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
    if HAS_NATIVE:
        idx, val = _native.select(np.ascontiguousarray(dists, dtype=np.float32), k)
        return idx.astype(np.int64, copy=False), val
    part = np.argpartition(dists, k - 1)[:k]
    order = part[np.argsort(dists[part], kind="stable")]
    return order, dists[order]


def _numpy_distances(query: np.ndarray, rows: np.ndarray, metric: Metric) -> np.ndarray:
    if metric is Metric.L2:
        diff = rows - query
        return np.einsum("ij,ij->i", diff, diff, dtype=np.float32)
    inner = rows @ query
    if metric is Metric.COSINE:
        return (1.0 - inner).astype(np.float32, copy=False)
    return (-inner).astype(np.float32, copy=False)


def info() -> dict[str, object]:
    """Backend description, included in ``Collection.stats()``."""
    return {
        "backend": BACKEND,
        "native_available": HAS_NATIVE,
        "native_version": NATIVE_VERSION,
        "gather_max_keys": NATIVE_GATHER_MAX,
        "accelerated": ["gather", "select"] if HAS_NATIVE else [],
    }


def _demo() -> None:  # pragma: no cover - operator convenience
    import time

    rng = np.random.default_rng(0)
    data = np.ascontiguousarray(rng.normal(size=(50_000, 128)).astype(np.float32))
    query = np.ascontiguousarray(data[7])
    print(f"backend: {BACKEND}  (native available: {HAS_NATIVE}, version {NATIVE_VERSION})")

    keys = rng.choice(data.shape[0], 24, replace=False).astype(np.int64)
    for label, fn in (
        ("numpy", lambda: _numpy_distances(query, data[keys], Metric.COSINE)),
        ("active", lambda: gather(data, keys, query, Metric.COSINE)),
    ):
        fn()
        start = time.perf_counter()
        for _ in range(2000):
            fn()
        print(
            f"  gather 24 of 50k [{label:>6}]  {(time.perf_counter() - start) / 2000 * 1e6:6.1f} us"
        )

    dists = scan(data, query, Metric.COSINE)
    selectors: tuple[tuple[str, Callable[[], object]], ...] = (
        ("numpy", lambda: np.argpartition(dists, 9)[:10]),
        ("active", lambda: select(dists, 10)),
    )
    for label, run in selectors:
        run()
        start = time.perf_counter()
        for _ in range(50):
            run()
        print(
            f"  top-10 of 50k    [{label:>6}]  {(time.perf_counter() - start) / 50 * 1000:6.2f} ms"
        )


if __name__ == "__main__":  # pragma: no cover
    _demo()
