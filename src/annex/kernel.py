"""Distance kernels: one canonical score, found by a fast pass that is checked, not trusted.

Every score the engine returns is the **canonical** value, defined once and computed identically
on every backend, CPU, instruction set and thread count:

* squared L2: ``sum_i (f64(x_i) - f64(q_i))**2``, accumulated *sequentially* in index order in f64;
* inner product: ``sum_i f64(x_i) * f64(q_i)`` in the same way (the f32 products are exact in f64);
* the distance is the squared L2, ``-dot`` (DOT) or ``1 - dot`` (COSINE; vectors are normalised at
  insert, as before).

Computing that for every row would be slow, so a search is two-stage: a **fast pass** (any
arithmetic: BLAS-free NumPy ``einsum``, or the Rust AVX-512/AVX2/NEON kernels, f32, reassociated,
fused) estimates every distance; a *rigorous* error bound turns the estimates into a candidate set
that provably contains the true top-k; the candidates are re-scored canonically and ordered by
``(canonical distance, key)``.  The estimates never reach a caller, so installing the extension
changes latency and nothing else.

Error bounds (``u = 2**-24``, ``gamma_n = n u / (1 - n u)``, and the same with ``2**-53`` for f64):

* L2: the fast value ``f`` of any summation order, with or without FMA, satisfies
  ``|f - true| <= gamma32(d + 2) * true`` unless an operation underflows; the canonical value is
  within ``gamma64(d + 3) * true`` of the real one.  ``g = 2 gamma32(d+2) + 4 gamma64(d+3)`` and
  ``a = d 2**-100`` (an absolute allowance that swallows underflow) are used.
* DOT / COSINE: ``|p - true| <= gamma32(d) |x| |q|``, so each row gets
  ``e = (2 gamma32(d) + 4 gamma64(d+3)) |x| |q| + d 2**-100``, with ``|x|`` the row's canonical
  norm kept next to the vectors (``+inf`` when unknown, which makes the row always a candidate).
  Cosine adds ``2**-23 |dist|`` for the f32 rounding of ``1 - p``.
* A non-finite fast value makes its row a candidate unconditionally.

``annex kernel`` (or ``python -m annex.kernel``) prints the active backend.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .types import Metric

#: The native extension must be at least this version: older ones lack the canonical kernels.
MIN_NATIVE_VERSION = (0, 2, 0)

_NATIVE_REASON: str | None = None
#: the text of the error when an installed extension would not import; kept out of :func:`info`, which ``stats()`` reports,
#: because it can name paths on this machine
NATIVE_ERROR: str | None = None
try:  # pragma: no cover - import path depends on whether the wheel is installed
    import annex_kernel as _native

    NATIVE_VERSION: str | None = getattr(_native, "__version__", None)
    try:
        _have = tuple(int(p) for p in (NATIVE_VERSION or "0").split(".")[:3])
    except ValueError:
        _have = (0,)
    if _have < MIN_NATIVE_VERSION:
        _NATIVE_REASON = (
            f"annex-kernel {NATIVE_VERSION} is older than "
            f"{'.'.join(map(str, MIN_NATIVE_VERSION))}; using NumPy"
        )
        _native = None
    HAS_NATIVE = _native is not None
except ImportError as exc:  # pragma: no cover - the pure-Python path
    _native = None
    HAS_NATIVE = False
    NATIVE_VERSION = None
    if isinstance(exc, ModuleNotFoundError) and exc.name == "annex_kernel":
        _NATIVE_REASON = "annex-kernel is not installed; using NumPy"
    else:
        _NATIVE_REASON = (
            f"annex-kernel is installed but did not load ({type(exc).__name__}); using NumPy"
        )
        NATIVE_ERROR = str(exc)

#: The native HNSW graph (ADR 0009): annex-kernel 0.3.0 and later. ``None`` when the extension is
#: missing or older, in which case the Python graph is used.
HnswGraph: Any = getattr(_native, "HnswGraph", None)
HAS_NATIVE_GRAPH = HnswGraph is not None
#: The bulk build of that graph (``add_batch``: planned batches on every core): annex-kernel 0.4.0 and later.
HAS_BULK_BUILD = HnswGraph is not None and hasattr(HnswGraph, "add_batch")
#: Many searches in one call on the kernel's threads (``search_batch``: one lock, one release of the GIL): the kernel
#: of L30/S2 and later.
HAS_BATCH_SEARCH = HnswGraph is not None and hasattr(HnswGraph, "search_batch")
#: The same call answering with flat arrays (``search_batch_flat``): no Python object per hit.
HAS_FLAT_BATCH = HnswGraph is not None and hasattr(HnswGraph, "search_batch_flat")

#: The bound and the candidate selection of an exact search in one kernel call (:func:`_candidates_native`); older
#: extensions estimate only, and NumPy does the rest.
HAS_CANDIDATES = hasattr(_native, "exact_candidates")
#: A graph whose layer 0 is always connected and that has one node per distinct vector: the kernel of L44/L53 and later.
#: An older one still works, without that promise; its graph is then not the one the Python index builds.
HAS_SPANNING_TREE = HnswGraph is not None and hasattr(HnswGraph, "parent_of")

#: a graph can be written out as arrays and read back (``dump`` and ``load``)
HAS_SAVED_GRAPH = HnswGraph is not None and hasattr(HnswGraph, "load")

#: The native graph also walks the codes of a product-quantised space (``search_rows``, and ``pq`` arrays in its writes).
HAS_PQ_GRAPH = HnswGraph is not None and hasattr(HnswGraph, "search_rows")

#: Name of the active backend, for stats payloads and the CLI.
BACKEND = "rust" if HAS_NATIVE else "numpy"

#: Rows per block of the NumPy fast pass (keeps the temporaries in cache).
FAST_BLOCK = 4096
#: Elements per block of the NumPy canonical pass (bounds its float64 temporaries).
_CANON_BLOCK_ELEMS = 1 << 21

_U32 = 2.0**-24
_U64 = 2.0**-53
_FLOOR = 2.0**-100

_TAGS = {Metric.L2: 0, Metric.COSINE: 1, Metric.DOT: 2}

#: Candidates the last ``exact_topk`` re-scored canonically (for tests and ``info()``).
canonical_candidates_last = 0


def metric_tag(metric: Metric) -> int:
    """Integer tag the native kernel uses for a metric."""
    return _TAGS[metric]


def _gamma(n: int, u: float) -> float:
    t = n * u
    return t / (1.0 - t)


def l2_bound(dim: int) -> tuple[float, float]:
    """``(g, a)``: ``|fast - canonical| <= g * canonical + a`` for squared L2 on ``dim`` terms."""
    return 2.0 * _gamma(dim + 2, _U32) + 4.0 * _gamma(dim + 3, _U64), dim * _FLOOR


def dot_bound(dim: int) -> tuple[float, float]:
    """``(g, a)``: ``|fast - canonical| <= g |x| |q| + a`` for inner products on ``dim`` terms."""
    return 2.0 * _gamma(dim, _U32) + 4.0 * _gamma(dim + 3, _U64), dim * _FLOOR


# ---------------------------------------------------------------------------------------------
# fast pass
# ---------------------------------------------------------------------------------------------
def _fast_rows(query: np.ndarray, rows: np.ndarray, metric: Metric) -> np.ndarray:
    """NumPy fast distances for a block of rows (f32, any summation order)."""
    with np.errstate(
        over="ignore", invalid="ignore"
    ):  # overflow is handled: such rows are candidates
        if metric is Metric.L2:
            diff = rows - query
            return np.einsum("ij,ij->i", diff, diff, dtype=np.float32)
        inner = np.einsum("ij,j->i", rows, query)  # deliberately not ``rows @ query``
        return (1.0 - inner) if metric is Metric.COSINE else -inner


def _fast_scan_numpy(data: np.ndarray, query: np.ndarray, metric: Metric) -> np.ndarray:
    out = np.empty(data.shape[0], dtype=np.float32)
    for lo in range(0, data.shape[0], FAST_BLOCK):
        out[lo : lo + FAST_BLOCK] = _fast_rows(query, data[lo : lo + FAST_BLOCK], metric)
    return out


def fast_scan(data: np.ndarray, query: np.ndarray, metric: Metric) -> np.ndarray:
    """Fast f32 distances from ``query`` to every row of the C-contiguous ``data``.

    Estimates only: within the documented bound of the canonical value, bits unspecified.
    """
    if data.shape[0] == 0:
        return np.empty(0, dtype=np.float32)
    if HAS_NATIVE:
        return _native.fast_scan(data, query, metric_tag(metric))
    return _fast_scan_numpy(data, query, metric)


def fast_gather(
    data: np.ndarray, keys: np.ndarray, query: np.ndarray, metric: Metric
) -> np.ndarray:
    """Fast f32 distances from ``query`` to ``data[keys]`` (see :func:`fast_scan`)."""
    if keys.size == 0:
        return np.empty(0, dtype=np.float32)
    if HAS_NATIVE:
        return _native.fast_gather(
            data, np.ascontiguousarray(keys, dtype=np.uint32), query, metric_tag(metric)
        )
    out = np.empty(keys.size, dtype=np.float32)
    for lo in range(0, keys.size, FAST_BLOCK):
        out[lo : lo + FAST_BLOCK] = _fast_rows(query, data[keys[lo : lo + FAST_BLOCK]], metric)
    return out


# ---------------------------------------------------------------------------------------------
# canonical
# ---------------------------------------------------------------------------------------------
def _canon_rows_numpy(rows: np.ndarray, query: np.ndarray, metric: Metric) -> np.ndarray:
    """Canonical distances in NumPy, to one ``query`` or row by row to a matrix of them.  ``cumsum``
    is strictly sequential along its axis, unlike ``sum`` / ``add.reduce`` / ``einsum`` (pairwise or
    unspecified), so it is the only reduction allowed here.  ``+ 0.0`` turns a ``-0.0`` sum into
    ``+0.0``, as the Rust loop (which starts from ``+0.0``) produces."""
    n, dim = rows.shape
    out = np.empty(n, dtype=np.float64)
    step = max(1, _CANON_BLOCK_ELEMS // max(dim, 1))
    for lo in range(0, n, step):
        block = rows[lo : lo + step]
        other = query if query.ndim == 1 else query[lo : lo + step]
        if metric is Metric.L2:
            x = np.subtract(block, other, dtype=np.float64)
            np.multiply(x, x, out=x)
        else:
            x = np.multiply(block, other, dtype=np.float64)
        total = x.cumsum(axis=1)[:, -1] + 0.0
        if metric is Metric.L2:
            out[lo : lo + step] = total
        else:
            out[lo : lo + step] = 1.0 - total if metric is Metric.COSINE else -total
    return out


def canon_gather(
    data: np.ndarray, keys: np.ndarray, query: np.ndarray, metric: Metric
) -> np.ndarray:
    """Canonical f64 distances from ``query`` to ``data[keys]``."""
    if keys.size == 0:
        return np.empty(0, dtype=np.float64)
    if HAS_NATIVE:
        return _native.canon_gather(
            data, np.ascontiguousarray(keys, dtype=np.uint32), query, metric_tag(metric)
        )
    return _canon_rows_numpy(data[keys], query, metric)


def canon_rows(rows: np.ndarray, query: np.ndarray, metric: Metric) -> np.ndarray:
    """Canonical f64 distances from ``query`` to every row of ``rows`` (any f32 matrix)."""
    if rows.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    if HAS_NATIVE:
        rows = np.ascontiguousarray(rows, dtype=np.float32)
        everything = np.arange(rows.shape[0], dtype=np.uint32)
        return _native.canon_gather(rows, everything, query, metric_tag(metric))
    return _canon_rows_numpy(rows, query, metric)


def pairs_at_least(
    data: np.ndarray, a: np.ndarray, b: np.ndarray, limits: np.ndarray, metric: Metric
) -> np.ndarray:
    """``canonical distance(data[a[i]], data[b[j]]) >= limits[i]``, a boolean matrix, for every ``i`` and ``j``.

    A fast pass that is checked, like the scan's: one f64 matrix product (``einsum``, so no BLAS threads) estimates every
    distance, and only the pairs within the error bound of their limit are computed canonically. With ``s = |x|^2 +
    |y|^2`` the estimate and the canonical value differ by less than ``8 gamma64(d+4) (s + 1)`` for every metric."""
    x = data[a].astype(np.float64)
    y = data[b].astype(np.float64)
    with np.errstate(over="ignore", invalid="ignore"):  # a non-finite estimate is left unsure
        size = np.einsum("ik,ik->i", x, x)[:, None] + np.einsum("ik,ik->i", y, y)
        fast = np.einsum("ik,jk->ij", x, y)
        if metric is Metric.L2:
            fast = size - 2.0 * fast
        else:
            fast = 1.0 - fast if metric is Metric.COSINE else -fast
        margin = 8.0 * _gamma(data.shape[1] + 4, _U64) * (size + 1.0)
        out = fast - margin >= limits[:, None]
        unsure = ~out & ~(fast + margin < limits[:, None])
    if unsure.any():
        i, j = np.nonzero(unsure)
        out[i, j] = _canon_rows_numpy(data[b[j]], data[a[i]], metric) >= limits[i]
    return out


def row_norms(data: np.ndarray) -> np.ndarray:
    """Canonical f64 norms ``sqrt(canonical dot(x, x))`` of every row of ``data``."""
    if data.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    if HAS_NATIVE:
        return _native.row_norms(np.ascontiguousarray(data, dtype=np.float32))
    out = np.empty(data.shape[0], dtype=np.float64)
    step = max(1, _CANON_BLOCK_ELEMS // max(data.shape[1], 1))
    for lo in range(0, data.shape[0], step):
        x = data[lo : lo + step].astype(np.float64)
        np.multiply(x, x, out=x)
        out[lo : lo + step] = np.sqrt(np.cumsum(x, axis=1)[:, -1] + 0.0)
    return out


def canon_pair(a: np.ndarray, b: np.ndarray, metric: Metric) -> float:
    """Canonical distance between two single vectors."""
    return float(canon_rows(a.reshape(1, -1), b, metric)[0])


# ---------------------------------------------------------------------------------------------
# two-stage exact top-k
# ---------------------------------------------------------------------------------------------
def _kth(values: np.ndarray, k: int) -> float:
    """The ``k``-th smallest value (1-based); NaN sorts last."""
    return float(np.partition(values, k - 1)[k - 1])


def _round_up_f32(x: float) -> np.float32:
    """The smallest float32 that is ``>= x`` (``+inf`` when ``x`` exceeds the float32 range)."""
    with np.errstate(over="ignore"):
        y = np.float32(x)
    if float(y) < x:
        y = np.nextafter(y, np.float32(np.inf))
    return y


def _candidates(
    fast: np.ndarray,
    norms: np.ndarray | None,
    qnorm: float,
    metric: Metric,
    k: int,
    dim: int,
    info: dict | None = None,
) -> np.ndarray | None:
    """Positions that may be among the ``k`` nearest (``None``: every position).

    Sound by the bounds in the module docstring: every row whose canonical distance is among
    the ``k`` smallest is returned. ``info``, when given, receives the numbers the proof rests on:
    the bound constants ``g`` and ``a`` and the ``threshold`` (L2: the largest fast value kept;
    DOT and COSINE: the k-th smallest upper limit, a row is kept when its lower limit is not above it).
    """
    if metric is Metric.L2:
        g, a = l2_bound(dim)
        kth = _kth(fast, k)
        if not np.isfinite(kth):
            return None
        limit = _round_up_f32((kth * (1.0 + g) + 2.0 * a) / (1.0 - g) * (1.0 + 2.0**-50))
        if not np.isfinite(limit):
            return None
        if info is not None:
            info.update(g=g, a=a, threshold=float(limit))
        hit = fast <= limit
        bad = ~np.isfinite(fast)
        if bad.any():
            hit |= bad
        return np.flatnonzero(hit)
    assert norms is not None
    g, a = dot_bound(dim)
    dist = fast.astype(np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        err = np.where(np.isfinite(norms), g * norms * qnorm + a, np.inf)
        if metric is Metric.COSINE:
            err = err + 2.0**-23 * np.abs(dist)
        upper = dist + err
        tau = _kth(upper, k)
        if not np.isfinite(tau):
            return None
        if info is not None:
            info.update(g=g, a=a, threshold=float(tau))
        hit = (dist - err) <= tau
    bad = ~np.isfinite(dist)
    if bad.any():
        hit |= bad
    return np.flatnonzero(hit)


def _candidates_native(
    data: np.ndarray,
    norms: np.ndarray,
    query: np.ndarray,
    qnorm: float,
    metric: Metric,
    k: int,
    keys: np.ndarray | None,
    info: dict | None = None,
) -> np.ndarray | None:
    """:func:`_candidates` over the fast values of ``data`` (or of ``data[keys]``), computed, bounded and selected in one
    kernel call: the same positions and the same ``info``."""
    l2 = metric is Metric.L2
    g, a = l2_bound(data.shape[1]) if l2 else dot_bound(data.shape[1])
    found = _native.exact_candidates(
        data,
        None if keys is None else np.ascontiguousarray(keys, dtype=np.uint32),
        query,
        None if l2 else np.ascontiguousarray(norms, dtype=np.float64),
        metric_tag(metric),
        k,
        g,
        a,
        qnorm,
    )
    if found is None:
        return None
    positions, threshold = found
    if info is not None:
        info.update(g=g, a=a, threshold=threshold)
    return positions.astype(np.int64)


def exact_topk(
    data: np.ndarray,
    norms: np.ndarray,
    query: np.ndarray,
    metric: Metric,
    k: int,
    keys: np.ndarray | None = None,
    count: int | None = None,
    proof: dict | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """The ``k`` nearest rows by canonical distance, as ``(keys, distances)`` ordered by
    ``(distance, key)``.

    ``keys`` are the rows to search (ascending and distinct is not required, but ties are broken
    by key value); ``None`` means rows ``0..count-1`` through the contiguous-slice path (no copy).
    ``norms`` holds the canonical row norms (``+inf`` where unknown); only DOT and COSINE read it.
    ``proof``, when given, is filled with what the answer rests on (see :func:`annex.certify.build_certificate`).
    """
    global canonical_candidates_last
    n = int(count if count is not None else data.shape[0]) if keys is None else int(keys.size)
    k = min(int(k), n)
    if k <= 0 or n == 0:
        canonical_candidates_last = 0
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    query = np.ascontiguousarray(query, dtype=np.float32)
    dim = int(data.shape[1])
    pos: np.ndarray | None = None
    info: dict | None = {} if proof is not None else None
    if n > k:
        qnorm = float(row_norms(query.reshape(1, -1))[0]) if metric is not Metric.L2 else 0.0
        if HAS_NATIVE and HAS_CANDIDATES:
            rows, row_bounds = (data[:n], norms[:n]) if keys is None else (data, norms)
            pos = _candidates_native(rows, row_bounds, query, qnorm, metric, k, keys, info)
        else:
            if keys is None:
                fast = fast_scan(data[:n], query, metric)
                sel_norms = norms[:n] if metric is not Metric.L2 else None
            else:
                fast = fast_gather(data, keys, query, metric)
                sel_norms = norms[keys] if metric is not Metric.L2 else None
            pos = _candidates(fast, sel_norms, qnorm, metric, k, dim, info)
    if keys is None:
        cand = np.arange(n, dtype=np.int64) if pos is None else pos
    else:
        cand = keys.astype(np.int64, copy=False) if pos is None else keys[pos].astype(np.int64)
    canonical_candidates_last = int(cand.size)
    dists = canon_gather(data, cand, query, metric)
    order = np.lexsort((cand, dists))[:k]
    if proof is not None:
        assert info is not None
        proof.update(info)
        proof.update(
            rows=n,
            candidates=int(cand.size),
            method="fast_pass_with_bound" if pos is not None else "every_row_canonical",
            bytes_per_row=dim * 4,
        )
    return cand[order], dists[order]


def rank_canonical(keys: np.ndarray, dists: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """The ``k`` smallest canonical ``dists`` as ``(keys, dists)`` ordered by ``(dist, key)``."""
    order = np.lexsort((keys, dists))[:k]
    return keys[order], dists[order]


# ---------------------------------------------------------------------------------------------
# selection and description
# ---------------------------------------------------------------------------------------------
def select(dists: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """The ``k`` smallest distances, ascending, as ``(positions, values)``; ties by position."""
    k = min(k, dists.size)
    if k <= 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=dists.dtype)
    if HAS_NATIVE and dists.dtype == np.float32:
        idx, val = _native.select(np.ascontiguousarray(dists), k)
        return idx.astype(np.int64, copy=False), val
    part = np.argpartition(dists, k - 1)[:k]
    order = part[np.argsort(dists[part], kind="stable")]
    return order, dists[order]


def info() -> dict[str, object]:
    """Backend description, included in ``Collection.stats()``."""
    return {
        "backend": BACKEND,
        "native_available": HAS_NATIVE,
        "native_version": NATIVE_VERSION,
        "native_reason": _NATIVE_REASON,
        "isa": _native.isa() if HAS_NATIVE else None,
        "native_graph": HAS_NATIVE_GRAPH,
        "canonical_candidates_last": canonical_candidates_last,
        "accelerated": (
            ["fast_scan", "fast_gather", "canon_gather", "row_norms", "select"]
            + (["exact_candidates"] if HAS_CANDIDATES else [])
            if HAS_NATIVE
            else []
        ),
    }


if __name__ == "__main__":  # pragma: no cover
    print(info())
