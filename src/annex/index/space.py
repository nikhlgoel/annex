"""Vector spaces: the storage + distance backend an index sits on top of.

Separating *how vectors are stored* from *how the search graph is traversed*
means the HNSW implementation is written once and reused verbatim for the exact
and the product-quantised variants.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np

from .. import kernel
from ..config import PQConfig
from ..errors import IndexError_
from ..types import Metric
from .pq import ProductQuantizer

_GROWTH = 1.6
#: candidates a neighbour selection puts in one ``pairs_at_least`` call, where one call is cheaper than many
_PAIRS_BLOCK = 32
#: an insert measures its row against every stored row in one call while that is at most this many float32s: the walk's
#: many small calls cost more than the rows it would not have looked at
_TABLE_ELEMS = 1 << 19


class VectorSpace(ABC):
    """Growable, dense storage addressed by internal key == row index."""

    #: how many candidates to put in one ``pairs_at_least`` call: 1 where that call is a loop anyway
    pairs_block = 1

    def __init__(self, dim: int, metric: Metric, capacity: int = 1024) -> None:
        self.dim = dim
        self.metric = metric
        self._capacity = max(capacity, 1)
        self._count = 0

    @property
    def count(self) -> int:
        return self._count

    def _ensure(self, key: int) -> None:
        if key < 0:
            raise IndexError_("keys must be non-negative")
        if key + 1 > self._capacity:
            new_cap = max(int(self._capacity * _GROWTH) + 1, key + 1)
            self._grow(new_cap)
            self._capacity = new_cap
        self._count = max(self._count, key + 1)

    @abstractmethod
    def _grow(self, new_cap: int) -> None: ...

    @abstractmethod
    def set(self, key: int, vector: np.ndarray) -> None:
        """Store ``vector`` at ``key``."""

    @abstractmethod
    def distances(self, query: np.ndarray, keys: np.ndarray) -> np.ndarray:
        """Distances from a full-precision query to each of ``keys``."""

    @abstractmethod
    def distance_between(self, a: int, b: int) -> float:
        """Distance between two stored vectors."""

    def distances_among(self, a: int, keys: Sequence[int]) -> np.ndarray:
        """``distance_between(a, key)`` for each of ``keys``, in one call where the space can."""
        return np.array([self.distance_between(a, int(k)) for k in keys], dtype=np.float64)

    def pairs_at_least(
        self, a: Sequence[int], b: Sequence[int], limits: Sequence[float]
    ) -> np.ndarray:
        """``distance_between(a[i], b[j]) >= limits[i]`` as a boolean matrix, in one call where the space can."""
        return np.array(
            [
                [self.distance_between(i, j) >= limit for j in b]
                for i, limit in zip(a, limits, strict=True)
            ],
            dtype=bool,
        )

    @abstractmethod
    def query_context(self, query: np.ndarray):
        """Return an opaque per-query object reused across ``distances_ctx``."""

    def insert_context(self, vector: np.ndarray):
        """The ``distances_ctx`` context of a walk that inserts ``vector``."""
        return self.query_context(vector)

    @abstractmethod
    def distances_ctx(self, ctx, keys: np.ndarray) -> np.ndarray:
        """Distances using a prepared context (avoids re-building ADC tables)."""

    @abstractmethod
    def get(self, key: int) -> np.ndarray:
        """The stored vector for ``key`` (reconstructed, if only codes are kept)."""

    @abstractmethod
    def exact_distances(self, query: np.ndarray, keys: np.ndarray) -> np.ndarray:
        """Canonical (float64) distances to ``keys``: the value every returned score derives from."""

    def exact_topk(
        self,
        query: np.ndarray,
        k: int,
        keys: np.ndarray | None = None,
        count: int | None = None,
    ) -> list[tuple[int, float]]:
        """The ``k`` nearest of ``keys`` (strictly ascending; ``None``: rows ``0..count-1``) as
        ``(key, canonical distance)`` ordered by ``(distance, key)``."""
        if keys is None:
            keys = np.arange(self._count if count is None else count, dtype=np.int64)
        if keys.size == 0 or k <= 0:
            return []
        query = np.ascontiguousarray(query, dtype=np.float32)
        ranked, dists = kernel.rank_canonical(keys, self.exact_distances(query, keys), k)
        return list(zip(ranked.tolist(), dists.tolist(), strict=True))

    @abstractmethod
    def wipe(self, key: int) -> None:
        """Overwrite everything stored for ``key`` (erasure)."""

    def memory_bytes(self) -> int:
        return 0


class ExactSpace(VectorSpace):
    """Full-precision ``float32`` storage; every returned distance is the canonical one.

    Next to the matrix lives one canonical float64 norm per row (``+inf`` where unknown), written
    with the row, zeroed on erasure and carried into every rebuilt space: the dot-product error
    bound of :mod:`annex.kernel` needs it to decide which rows the fast pass may discard.
    """

    pairs_block = _PAIRS_BLOCK

    def __init__(self, dim: int, metric: Metric, capacity: int = 1024) -> None:
        super().__init__(dim, metric, capacity)
        self._data = np.zeros((self._capacity, dim), dtype=np.float32)
        self._norms = np.full(self._capacity, np.inf, dtype=np.float64)

    def _grow(self, new_cap: int) -> None:
        buf = np.zeros((new_cap, self.dim), dtype=np.float32)
        buf[: self._data.shape[0]] = self._data
        self._data = buf
        norms = np.full(new_cap, np.inf, dtype=np.float64)
        norms[: self._norms.shape[0]] = self._norms
        self._norms = norms

    @property
    def data(self) -> np.ndarray:
        return self._data[: self._count]

    def set(self, key: int, vector: np.ndarray) -> None:
        self._ensure(key)
        self._data[key] = vector
        self._norms[key] = kernel.row_norms(self._data[key : key + 1])[0]

    def set_many(self, keys: np.ndarray, matrix: np.ndarray) -> None:
        """Store the rows of ``matrix`` at ``keys``, with the same canonical norms ``set`` would write."""
        if len(keys) == 0:
            return
        self._ensure(int(np.max(keys)))
        self._data[keys] = matrix
        self._norms[keys] = kernel.row_norms(np.ascontiguousarray(self._data[keys]))

    def get(self, key: int) -> np.ndarray:
        return self._data[key]

    def wipe(self, key: int) -> None:
        if key < self._data.shape[0]:
            self._data[key] = 0.0
            self._norms[key] = 0.0

    def distances(self, query: np.ndarray, keys: np.ndarray) -> np.ndarray:
        """Canonical distances to a scattered set of rows.

        Graph traversal uses these too (not the fast pass): the walk, and so the graph an index
        builds, then cannot depend on the CPU or on whether the extension is installed.
        """
        return kernel.canon_gather(self._data, keys, query, self.metric)

    def distance_between(self, a: int, b: int) -> float:
        return kernel.canon_pair(self._data[a], self._data[b], self.metric)

    def distances_among(self, a: int, keys: Sequence[int]) -> np.ndarray:
        return kernel.canon_gather(
            self._data, np.asarray(keys, dtype=np.int64), self._data[a], self.metric
        )

    def pairs_at_least(
        self, a: Sequence[int], b: Sequence[int], limits: Sequence[float]
    ) -> np.ndarray:
        return kernel.pairs_at_least(
            self._data,
            np.asarray(a, dtype=np.int64),
            np.asarray(b, dtype=np.int64),
            np.asarray(limits, dtype=np.float64),
            self.metric,
        )

    def exact_distances(self, query: np.ndarray, keys: np.ndarray) -> np.ndarray:
        return self.distances(query, keys)

    def exact_topk(
        self,
        query: np.ndarray,
        k: int,
        keys: np.ndarray | None = None,
        count: int | None = None,
        proof: dict | None = None,
    ) -> list[tuple[int, float]]:
        """Two-stage exact top-k (see :func:`annex.kernel.exact_topk`).

        ``keys`` must be strictly ascending: ending at ``size - 1`` then means it is exactly
        ``0..size-1``, so every row is searched and a view replaces the fancy-index copy.
        """
        if keys is not None and keys.size and int(keys[-1]) == keys.size - 1:
            size = int(keys.size)
            keys, count = None, size
        ranked, dists = kernel.exact_topk(
            self._data,
            self._norms,
            query,
            self.metric,
            k,
            keys,
            self._count if count is None else count,
            proof,
        )
        return list(zip(ranked.tolist(), dists.tolist(), strict=True))

    def query_context(self, query: np.ndarray):
        return np.ascontiguousarray(query, dtype=np.float32)

    def insert_context(self, vector: np.ndarray):
        if self._count * self.dim > _TABLE_ELEMS:
            return self.query_context(vector)
        return kernel.canon_rows(self._data[: self._count], self.query_context(vector), self.metric)

    def distances_ctx(self, ctx, keys: np.ndarray) -> np.ndarray:
        if ctx.dtype == np.float64:  # the table of ``insert_context``, by key; a query is float32
            return ctx[keys]
        return self.distances(ctx, keys)

    def memory_bytes(self) -> int:
        return int(self._data.nbytes + self._norms.nbytes)


class PQSpace(VectorSpace):
    """Product-quantised storage: ``m`` bytes per vector.

    Optionally keeps the full-precision vectors around for *reranking*; the
    collection turns this on when exact top-k ordering matters more than RAM.
    """

    def __init__(
        self,
        dim: int,
        metric: Metric,
        config: PQConfig,
        *,
        capacity: int = 1024,
        keep_originals: bool = True,
    ) -> None:
        super().__init__(dim, metric, capacity)
        self.pq = ProductQuantizer(dim=dim, config=config, metric=metric)
        self._codes = np.zeros((self._capacity, config.subvectors), dtype=np.uint8)
        self.keep_originals = keep_originals
        # without ``keep_originals`` they are held until the quantiser is trained: there are no codes before
        self._raw: np.ndarray | None = np.zeros((self._capacity, dim), dtype=np.float32)
        self._pending: dict[int, np.ndarray] = {}
        self.pairs_block = _PAIRS_BLOCK if keep_originals else 1

    # -- lifecycle -----------------------------------------------------
    @property
    def is_trained(self) -> bool:
        return self.pq.is_trained

    def train(self, sample: np.ndarray) -> None:
        self.pq.train(sample)
        if self._pending:
            keys = np.fromiter(self._pending.keys(), dtype=np.int64)
            mat = np.stack([self._pending[int(k)] for k in keys])
            self._codes[keys] = self.pq.encode(mat)
            self._pending.clear()
        if not self.keep_originals:
            self._raw = None

    def _grow(self, new_cap: int) -> None:
        codes = np.zeros((new_cap, self.pq.m), dtype=np.uint8)
        codes[: self._codes.shape[0]] = self._codes
        self._codes = codes
        if self._raw is not None:
            raw = np.zeros((new_cap, self.dim), dtype=np.float32)
            raw[: self._raw.shape[0]] = self._raw
            self._raw = raw

    def wipe(self, key: int) -> None:
        if key < self._codes.shape[0]:
            self._codes[key] = 0
            if self._raw is not None:
                self._raw[key] = 0.0
        self._pending.pop(key, None)

    def set(self, key: int, vector: np.ndarray) -> None:
        self._ensure(key)
        if self._raw is not None:
            self._raw[key] = vector
        if self.pq.is_trained:
            self._codes[key] = self.pq.encode(vector.reshape(1, -1))[0]
        else:
            self._pending[key] = np.array(vector, dtype=np.float32, copy=True)

    def _full(self, keys) -> np.ndarray | None:
        """The full-precision rows for ``keys``, or ``None`` if only codes remain."""
        raw = self._raw  # read once: training, under a search, may drop it
        return None if raw is None else raw[keys]

    def graph_arrays(self, table: np.ndarray | None = None) -> tuple[np.ndarray, tuple | None]:
        """What the native graph reads in place of this space: the full-precision rows (none, if only codes remain), and
        once the quantiser is trained ``(codes, table, codebooks, symmetric tables)``, the last two if only codes remain.
        ``table`` is the ADC table of the vector a walk goes with."""
        raw, count = self._raw, self._count
        rows = np.empty((0, self.dim), dtype=np.float32) if raw is None else raw[:count]
        if not self.pq.is_trained:
            return rows, None
        books = self.pq.codebooks if raw is None else None
        pairs = self.pq.symmetric_tables() if raw is None else None
        return rows, (self._codes[:count], table, books, pairs)

    # -- distances -----------------------------------------------------
    def query_context(self, query: np.ndarray):
        if not self.pq.is_trained:
            return ("exact", np.ascontiguousarray(query, dtype=np.float32))
        table, const = self.pq.distance_table(query)
        return ("adc", table, const)

    def distances_ctx(self, ctx, keys: np.ndarray) -> np.ndarray:
        if len(keys) == 0:
            return np.empty(0, dtype=np.float32)
        if ctx[0] == "exact":
            rows = self._full(keys)
            if (
                rows is None
            ):  # trained since this query began; the collection runs such a search again
                raise IndexError_(
                    "PQ space was trained while this query ran and keeps no originals"
                )
            return kernel.canon_rows(rows, ctx[1], self.metric)
        return self.pq.adc(ctx[1], ctx[2], self._codes[keys])

    def distances(self, query: np.ndarray, keys: np.ndarray) -> np.ndarray:
        return self.distances_ctx(self.query_context(query), keys)

    def exact_distances(self, query: np.ndarray, keys: np.ndarray) -> np.ndarray:
        """Canonical distances to the stored (or, without originals, reconstructed) vectors: the
        rerank stage and every score the index returns."""
        query = np.ascontiguousarray(query, dtype=np.float32)
        rows = self._full(keys)
        if rows is None:
            rows = self.pq.decode(self._codes[keys])
        return kernel.canon_rows(rows, query, self.metric)

    def get(self, key: int) -> np.ndarray:
        full = self._full([key])
        return self.pq.decode(self._codes[key : key + 1])[0] if full is None else full[0]

    def distance_between(self, a: int, b: int) -> float:
        full = self._full([a, b])
        if full is not None:
            return kernel.canon_pair(full[0], full[1], self.metric)
        return self.pq.sdc(self._codes[a], self._codes[b])

    def distances_among(self, a: int, keys: Sequence[int]) -> np.ndarray:
        rows = np.asarray(keys, dtype=np.int64)
        if self._raw is not None:
            return kernel.canon_gather(self._raw, rows, self._raw[a], self.metric)
        return self.pq.sdc_many(self._codes[a], self._codes[rows])

    def distances_to(self, keys: np.ndarray, b: int) -> np.ndarray:
        """``distance_between(key, b)`` for each of ``keys``."""
        if self._raw is None:
            return self.pq.sdc_many(self._codes[keys], self._codes[b])
        return self.distances_among(b, keys.tolist())  # full-precision distances are symmetric

    def pairs_at_least(
        self, a: Sequence[int], b: Sequence[int], limits: Sequence[float]
    ) -> np.ndarray:
        if self._raw is None:
            return super().pairs_at_least(a, b, limits)
        return kernel.pairs_at_least(
            self._raw,
            np.asarray(a, dtype=np.int64),
            np.asarray(b, dtype=np.int64),
            np.asarray(limits, dtype=np.float64),
            self.metric,
        )

    def memory_bytes(self) -> int:
        total = int(self._codes.nbytes)
        if self._raw is not None:
            total += int(self._raw.nbytes)
        return total

    def code_bytes(self) -> int:
        """Memory the compressed representation alone would need."""
        return int(self._codes.nbytes)

    def compression_ratio(self) -> float:
        """How much smaller the codes are than full-precision vectors."""
        return (self.dim * 4) / max(self.pq.m, 1)
