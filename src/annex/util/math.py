"""Vectorised distance kernels.

All index implementations funnel through these helpers so that metric semantics
(especially the *lower-is-better distance* vs *higher-is-better score*
convention) are defined in exactly one place.

Convention
----------
* ``distance_*`` returns a value where **smaller means more similar**.
* ``score_from_distance`` converts that into the user-facing score where
  **larger means more similar**, and for cosine lands in ``[-1, 1]``.
"""

from __future__ import annotations

import numpy as np

from ..errors import SchemaError
from ..types import Metric

#: the smallest norm :func:`l2_normalize` divides by; a shorter vector comes out short of unit
#: length, so ingest refuses it (see :func:`check_normalizable`), using this same constant
NORM_FLOOR = 1e-12


def l2_normalize(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Return ``x`` scaled to unit L2 norm along ``axis`` (zero-safe)."""
    norm = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(norm, NORM_FLOOR)


def checked_norm(vec: np.ndarray) -> np.ndarray:
    """Refuse a vector :func:`l2_normalize` cannot bring to unit length; otherwise return its norm.

    A norm below :data:`NORM_FLOOR` (zero included) is divided by the floor and stays short; a
    norm that overflows (huge components: their squares pass float32's range) divides it to zeros.
    The norm is computed exactly as the normaliser computes it, so the two cannot disagree, and it is
    returned as the normaliser's own array (the vector's dtype, one element kept along the axis) so
    that a caller can divide by it without a second pass over the vector and without changing the
    result's dtype: a Python or float64 scalar here would promote a float32 vector to float64.
    """
    if not vec.any():
        raise SchemaError("a zero vector has no direction: cosine similarity is undefined for it")
    with np.errstate(over="ignore", under="ignore"):
        norm = np.linalg.norm(vec, axis=-1, keepdims=True)
    value = float(norm[0])
    if not value >= NORM_FLOOR:
        raise SchemaError(
            f"a vector this short (norm {value:.3g}, below {NORM_FLOOR:g}) cannot be scaled to unit "
            "length: its direction is lost to rounding"
        )
    if not np.isfinite(value):
        raise SchemaError("a vector this long cannot be scaled to unit length: its norm overflows")
    return norm


def check_normalizable(vec: np.ndarray) -> None:
    """Refuse a vector :func:`l2_normalize` cannot bring to unit length (see :func:`checked_norm`)."""
    checked_norm(vec)


def normalize_checked(vec: np.ndarray, norm: np.ndarray) -> np.ndarray:
    """:func:`l2_normalize` of a vector whose :func:`checked_norm` the caller already has: the same division,
    bit for bit, without computing the norm again."""
    return vec / np.maximum(norm, NORM_FLOOR)


def validate_vector(vec, dim: int, dtype: str = "float32") -> np.ndarray:
    """Coerce ``vec`` into a contiguous 1-D array of ``dim`` elements."""
    try:
        arr = np.asarray(vec, dtype=dtype)
    except (TypeError, ValueError) as exc:  # a string, a ragged list, None: the caller's input
        raise SchemaError(f"a vector must be a list of numbers: {exc}") from exc
    if arr.ndim == 2 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 1:  # never flatten: a (2, 8) batch is not a 16-d vector
        raise SchemaError(f"expected a 1-D vector of dim {dim}, got shape {arr.shape}")
    if arr.shape[0] != dim:
        raise SchemaError(f"expected vector of dim {dim}, got {arr.shape[0]}")
    if not np.isfinite(arr).all():
        raise SchemaError("vector contains NaN or Inf")
    return np.ascontiguousarray(arr)


def coerce_vectors(vecs, dim: int, dtype: str = "float32") -> np.ndarray:
    """Coerce a batch into a contiguous ``(n, dim)`` matrix."""
    try:
        arr = np.asarray(vecs, dtype=dtype)
    except (TypeError, ValueError) as exc:
        raise SchemaError(f"vectors must be lists of numbers: {exc}") from exc
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or arr.shape[1] != dim:
        raise SchemaError(f"expected matrix of shape (n, {dim}), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise SchemaError("vector batch contains NaN or Inf")
    return np.ascontiguousarray(arr)


def distance_matrix(query: np.ndarray, data: np.ndarray, metric: Metric) -> np.ndarray:
    """Distances from one query vector to every row of ``data``.

    For cosine and dot metrics vectors are assumed pre-normalised where the
    collection requires it; the engine enforces that at ingest time.
    """
    if data.size == 0:
        return np.empty(0, dtype=np.float32)
    if metric is Metric.L2:
        diff = data - query
        return np.einsum("ij,ij->i", diff, diff, dtype=np.float32)
    inner = data @ query
    if metric is Metric.COSINE:
        return (1.0 - inner).astype(np.float32, copy=False)
    return (-inner).astype(np.float32, copy=False)  # DOT


def distance_pair(a: np.ndarray, b: np.ndarray, metric: Metric) -> float:
    """Distance between two single vectors."""
    if metric is Metric.L2:
        d = a - b
        return float(d @ d)
    inner = float(a @ b)
    return 1.0 - inner if metric is Metric.COSINE else -inner


def scores_from_distances(pairs: list[tuple[int, float]], metric: Metric) -> list[float]:
    """:func:`score_from_distance` of every ``(key, distance)`` pair, without a call per hit."""
    if metric is Metric.COSINE:
        return [float(1.0 - d) for _, d in pairs]
    return [float(-d) for _, d in pairs]


def score_from_distance(dist: float | np.ndarray, metric: Metric):
    """Convert an engine-internal distance into a user-facing similarity score."""
    if metric is Metric.L2:
        return -dist  # keep it monotone; callers may sqrt for display
    if metric is Metric.COSINE:
        return 1.0 - dist
    return -dist  # DOT: distance was -inner


def prepare_for_metric(mat: np.ndarray, metric: Metric) -> np.ndarray:
    """Apply the ingest-time transform a metric requires."""
    return l2_normalize(mat) if metric.normalizes else mat
