"""An HNSW index whose graph lives in the Rust kernel (ADR 0009).

:class:`NativeHNSWIndex` has the interface of :class:`annex.index.hnsw.HNSWIndex` and builds the same
graph, neighbour list for neighbour list: the native graph is a port of the Python one, which stays in
the tree as the specification and as the oracle of ``tests/test_native_graph.py``. What changes is the
cost. ``add``, ``search``, ``remove`` and ``purge`` each cross into Rust once, instead of making hundreds
of tiny kernel calls from Python loops.

What stays in Python is everything that is database semantics: the vector storage and its growth
(:class:`~annex.index.space.ExactSpace`), the level draw (the same ``random.Random(seed)`` stream, so no
Mersenne Twister is reimplemented), and the visibility predicate. For the common unfiltered search the
predicate is a boolean mask (``allow.mask``) and the search never calls back into Python; any other
predicate is called for each candidate that could be returned.

Only exact (``float32``) spaces are supported; product-quantised spaces keep the Python graph.
"""

from __future__ import annotations

import math
import os
import random

import numpy as np

from .. import kernel
from ..config import HNSWConfig
from ..errors import IndexError_
from .base import Predicate, VectorIndex
from .hnsw import BATCH_MAX, BATCH_SHARE, FILTER_MODES
from .space import ExactSpace


class NativeHNSWIndex(VectorIndex):
    """Graph-based ANN index over an :class:`ExactSpace`, with the graph in the Rust kernel."""

    space: ExactSpace

    def __init__(
        self,
        space: ExactSpace,
        config: HNSWConfig | None = None,
        *,
        rerank_factor: int = 8,
    ) -> None:
        if not kernel.HAS_NATIVE_GRAPH:
            raise IndexError_(
                "the installed annex-kernel has no native graph (needs 0.3.0 or later)"
            )
        self.space = space
        self.cfg = config or HNSWConfig()
        self.metric = space.metric
        self.rerank_factor = max(
            1, rerank_factor
        )  # parity with HNSWIndex; exact spaces never rerank
        self._rng = random.Random(self.cfg.seed)
        self._mL = self.cfg.level_multiplier or (1.0 / math.log(max(self.cfg.m, 2)))
        self._graph = kernel.HnswGraph(
            space.dim,
            kernel.metric_tag(space.metric),
            self.cfg.m,
            self.cfg.m_max0,
            self.cfg.ef_construction,
        )

    # ------------------------------------------------------------------ properties
    @property
    def size(self) -> int:
        return int(self._graph.size)

    @property
    def entry_point(self) -> int | None:
        return self._graph.entry_point

    @property
    def max_level(self) -> int:
        return int(self._graph.max_level)

    def levels_of(self, key: int) -> int:
        return int(self._graph.level_of(key))  # KeyError for an unknown key, as the dict lookup did

    def neighbors(self, key: int, level: int = 0) -> list[int]:
        return list(self._graph.neighbors(key, level))

    # ------------------------------------------------------------------ construction
    def _random_level(self) -> int:
        return int(-math.log(max(self._rng.random(), 1e-12)) * self._mL)

    def add(self, key: int, vector: np.ndarray) -> None:
        vector = np.ascontiguousarray(vector, dtype=np.float32)
        self.space.set(key, vector)
        self._graph.add(self.space.data, key, self._random_level())

    #: ``add_many`` plans its batches on every core (a kernel older than 0.4.0 has no bulk build: ``add_many`` then adds one by one)
    bulk_build = kernel.HAS_BULK_BUILD

    def add_many(
        self,
        keys,
        vectors,
        *,
        threads: int = 0,
        share: int = BATCH_SHARE,
        max_batch: int = BATCH_MAX,
    ) -> None:
        """Insert many vectors in batches planned on ``threads`` threads (0: ``ANNEX_BUILD_THREADS``, else every core).

        The graph is the one the reference ``HNSWIndex.add_many`` builds, and it is the same for every number of threads
        (see ``Graph::add_batch`` in the kernel). It is not the graph ``add`` makes one key at a time; it is as good
        (RESULTS R51). A batch of one point is ``add``.
        """
        n = len(keys)
        if n == 0:
            return
        if not self.bulk_build:
            super().add_many(keys, vectors)
            return
        keys = np.ascontiguousarray(keys, dtype=np.uint32)
        matrix = np.ascontiguousarray(vectors, dtype=np.float32).reshape(n, -1)
        if threads == 0:
            threads = int(os.environ.get("ANNEX_BUILD_THREADS", "0") or 0)
        levels = np.fromiter((self._random_level() for _ in range(n)), dtype=np.uint64, count=n)
        self.space.set_many(keys.astype(np.int64), matrix)
        try:
            self._graph.add_batch(self.space.data, keys, levels, threads, share, max_batch)
        except ValueError as exc:
            raise IndexError_(str(exc)) from None

    def remove(self, key: int) -> None:
        try:
            self._graph.remove(key)
        except KeyError:
            raise IndexError_(f"unknown key {key}") from None

    def purge(self, key: int) -> None:
        """Remove ``key`` from the graph, reconnect what pointed at it, and wipe its vector."""
        try:
            self._graph.purge(self.space.data, key)
        except KeyError:
            raise IndexError_(f"unknown key {key}") from None
        self.space.wipe(key)

    # ------------------------------------------------------------------ search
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
        mask = getattr(allow, "mask", None) if allow is not None else None
        # The matrix is looked at before the graph's lock is taken. A writer that gets in between can have added a key whose
        # row this view does not hold; the graph says so before it does any work, and a fresh view has the row.
        for attempt in range(16):
            try:
                found = self._graph.search(
                    self.space.data,
                    query,
                    k,
                    ef,
                    None if mask is not None else allow,
                    mask,
                    filter_mode == "acorn" and allow is not None,
                )
                break
            except IndexError as exc:
                if "outside the matrix" not in str(exc) or attempt == 15:
                    raise
        return [(int(key), float(d)) for key, d in found]

    # ------------------------------------------------------------------
    def stats(self) -> dict:
        total, nodes = self._graph.degree_sum_l0()
        return {
            "type": "hnsw",
            "size": self.size,
            "nodes": int(self._graph.nodes),
            "deleted": int(self._graph.deleted),
            "levels": self.max_level + 1,
            "avg_degree_l0": (total / nodes) if nodes else 0.0,
            "distance_calls": int(self._graph.distance_calls),
            "memory_bytes": self.space.memory_bytes(),
            "ef_search": self.cfg.ef_search,
            "m": self.cfg.m,
            "native_graph": True,
        }
