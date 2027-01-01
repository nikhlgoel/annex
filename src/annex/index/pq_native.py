"""The product-quantised HNSW index with its graph in the Rust kernel.

:class:`NativePQIndex` builds the graph that :class:`~annex.index.hnsw.HNSWIndex` builds over a
:class:`~annex.index.space.PQSpace`, neighbour list for neighbour list, and gives the same answers. The codes and the
distance tables are still made by NumPy, from the same calls: a matrix product differs in its last bits from one BLAS to
another, so a kernel that made its own would build another graph. The kernel adds up table entries and walks.
"""

from __future__ import annotations

import numpy as np

from .. import kernel
from ..config import HNSWConfig
from ..errors import IndexError_
from .base import Predicate, VectorIndex
from .hnsw import FILTER_MODES
from .hnsw_native import NativeHNSWIndex
from .saved import SavedGraph
from .space import PQSpace


class NativePQIndex(NativeHNSWIndex):
    """Graph-based ANN index over a :class:`PQSpace`, with the graph in the Rust kernel."""

    space: PQSpace  # type: ignore[assignment]

    #: the reference adds to a quantised space one key at a time
    bulk_build = False
    add_many = VectorIndex.add_many  # type: ignore[assignment]
    search_batch = VectorIndex.search_batch
    search_batch_flat = VectorIndex.search_batch_flat

    def __init__(
        self, space: PQSpace, config: HNSWConfig | None = None, *, rerank_factor: int = 8
    ) -> None:
        super().__init__(space, config, rerank_factor=rerank_factor)  # type: ignore[arg-type]

    def _enable_codes(self) -> bool:
        return False  # the 8-bit copy is of full-precision rows

    def _arrays(self, vector: np.ndarray) -> tuple[np.ndarray, tuple | None]:
        """The arrays of the space for a walk with ``vector``."""
        ctx = self.space.query_context(vector)
        return self.space.graph_arrays(ctx[1] if ctx[0] == "adc" else None)

    def add(self, key: int, vector: np.ndarray) -> None:
        vector = np.ascontiguousarray(vector, dtype=np.float32)
        if vector.shape != (self.space.dim,):
            raise ValueError(f"a vector must have shape ({self.space.dim},), not {vector.shape}")
        self.space.set(key, vector)
        rows, pq = self._arrays(vector)
        self._graph.add(rows, key, self._random_level(), pq)

    def relink(self, key: int) -> None:
        rows, pq = self._arrays(self.space.get(key))
        self._graph.relink(rows, key, self._random_level(), pq)

    def purge(self, key: int) -> None:
        rows, pq = self.space.graph_arrays()
        try:
            self._graph.purge(rows, key, pq)
        except KeyError:
            raise IndexError_(f"unknown key {key}") from None
        self.space.wipe(key)

    def load(
        self, saved: SavedGraph, gone: np.ndarray, vectors: np.ndarray, *, threads: int = 0
    ) -> None:
        raise IndexError_("a saved graph is loaded into an empty index with exact vectors")

    def search(
        self,
        query: np.ndarray,
        k: int,
        *,
        ef: int | None = None,
        allow: Predicate | None = None,
        filter_mode: str = "traverse",
    ) -> list[tuple[int, float]]:
        if filter_mode not in FILTER_MODES:
            raise ValueError(f"filter_mode must be one of {FILTER_MODES}, got {filter_mode!r}")
        if k <= 0 or self._graph.entry_point is None:
            return []
        query = np.ascontiguousarray(query, dtype=np.float32)
        ef = max(ef or self.cfg.ef_search, k)
        fetch = k * self.rerank_factor
        mask = getattr(allow, "mask", None) if allow is not None else None
        test = None if mask is not None else allow
        acorn = filter_mode == "acorn" and allow is not None

        def walk() -> np.ndarray:
            rows, pq = self._arrays(query)
            return self._graph.search_rows(rows, query, k, fetch, ef, test, mask, acorn, pq)

        keys = self._with_fresh_rows(walk).astype(np.int64)
        if not keys.size:
            return []
        ranked, exact = kernel.rank_canonical(keys, self.space.exact_distances(query, keys), k)
        return list(zip(ranked.tolist(), exact.tolist(), strict=True))
