"""The native kernel against the pure-Python path, on this machine (``annex kernel --bench``).

The two must give the same answers, so the benchmark is also a check of that: every distance, every neighbour list and
every search result of the one is compared bit for bit with the other. Timings alternate between the two, query by query,
so that drift of the machine hits both alike.
"""

from __future__ import annotations

import contextlib
import functools
import statistics
import time
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np

from .. import kernel
from ..config import HNSWConfig
from ..index.hnsw import HNSWIndex
from ..index.hnsw_native import NativeHNSWIndex
from ..index.space import ExactSpace
from ..types import Metric
from ..util.math import l2_normalize


@contextlib.contextmanager
def pure_python() -> Iterator[None]:
    """Run the block on the NumPy path, as if the extension were not installed. The switch is process-wide; a search in
    another thread meanwhile returns the same answer, only slower."""
    before = kernel.HAS_NATIVE
    kernel.HAS_NATIVE = False
    try:
        yield
    finally:
        kernel.HAS_NATIVE = before


def _timed(fn: Callable[[], Any]) -> tuple[float, Any]:
    start = time.perf_counter()
    out = fn()
    return (time.perf_counter() - start) * 1e3, out


def _bits(found: list[tuple[int, float]]) -> tuple[list[int], bytes]:
    return [int(key) for key, _ in found], np.array(
        [d for _, d in found], dtype=np.float64
    ).tobytes()


def _graph(index: HNSWIndex | NativeHNSWIndex, n: int) -> list[list[list[int]]]:
    """Every neighbour list of every node, level by level."""
    return [
        [list(index.neighbors(key, level)) for level in range(index.levels_of(key) + 1)]
        for key in range(n)
    ]


def compare(
    *, n: int, graph_rows: int, dim: int, queries: int, k: int, metric: Metric, seed: int = 0
) -> dict[str, Any]:
    """Time exact search over ``n`` rows, and graph build and search over the first ``graph_rows`` of them, on random
    unit vectors with and without the extension. The graph is smaller because building it in Python is slow.

    Returns ``rows`` (``operation``, ``python_ms``, ``native_ms``: searches are medians per query, the build one total;
    ``native_ms`` is ``None`` with no kernel to run), ``checked`` (what was compared) and ``differences`` (empty:
    identical; ``None``: nothing to compare with).
    """
    graph_rows = min(graph_rows, n)
    rng = np.random.default_rng(seed)
    data = np.ascontiguousarray(l2_normalize(rng.normal(size=(n, dim)).astype(np.float32)))
    probes = np.ascontiguousarray(l2_normalize(rng.normal(size=(queries, dim)).astype(np.float32)))
    native = kernel.HAS_NATIVE
    graph = native and kernel.HAS_NATIVE_GRAPH
    differences: list[str] = []
    checked: list[str] = []
    rows: list[dict[str, Any]] = []

    def row(operation: str, python: list[float], rust: list[float]) -> None:
        rows.append(
            {
                "operation": operation,
                "python_ms": statistics.median(python),
                "native_ms": statistics.median(rust) if rust else None,
            }
        )

    def alternate(
        operation: str, python: Callable[[np.ndarray], Any], rust: Callable | None
    ) -> None:
        """``python`` then ``rust`` for every query, timed and compared."""
        slow: list[float] = []
        fast: list[float] = []
        wrong = 0
        for q in probes:
            with pure_python():
                ms, a = _timed(functools.partial(python, q))
            slow.append(ms)
            if rust is not None:
                ms, b = _timed(functools.partial(rust, q))
                fast.append(ms)
                wrong += _bits(a) != _bits(b)
        row(operation, slow, fast)
        if rust is not None:
            checked.append(f"{queries} {operation.split(',')[0]} results")
            if wrong:
                differences.append(
                    f"{operation.split(',')[0]}: {wrong} of {queries} queries differ"
                )

    with pure_python():
        norms = kernel.row_norms(data)
    if native and kernel.row_norms(data).tobytes() != norms.tobytes():
        differences.append("row norms differ")

    def exact(q: np.ndarray) -> list[tuple[int, float]]:
        keys, dists = kernel.exact_topk(data, norms, q, metric, k)
        return list(zip(keys.tolist(), dists.tolist(), strict=True))

    alternate(f"exact search, {n} rows", exact, exact if native else None)

    def build(cls: type[HNSWIndex] | type[NativeHNSWIndex]) -> HNSWIndex | NativeHNSWIndex:
        index = cls(ExactSpace(dim, metric, capacity=graph_rows), HNSWConfig())
        for key in range(graph_rows):
            index.add(key, data[key])
        return index

    with pure_python():
        python_ms, reference = _timed(lambda: build(HNSWIndex))
    if graph:
        native_ms, built = _timed(lambda: build(NativeHNSWIndex))
        row(f"graph build, {graph_rows} rows", [python_ms], [native_ms])
        checked.append("every neighbour list")
        if (reference.entry_point, _graph(reference, graph_rows)) != (
            built.entry_point,
            _graph(built, graph_rows),
        ):
            differences.append("graph build: the neighbour lists differ")
    else:
        row(f"graph build, {graph_rows} rows", [python_ms], [])
    alternate(
        f"graph search, {graph_rows} rows",
        lambda q: reference.search(q, k),
        (lambda q: built.search(q, k)) if graph else None,
    )
    return {"rows": rows, "checked": checked, "differences": differences if native else None}
