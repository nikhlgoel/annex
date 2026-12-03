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
import random

import numpy as np

from .. import kernel
from ..config import HNSWConfig
from ..errors import IndexError_
from .base import Predicate, VectorIndex
from .hnsw import FILTER_MODES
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
        found = self._graph.search(
            self.space.data,
            query,
            k,
            ef,
            None if mask is not None else allow,
            mask,
            filter_mode == "acorn" and allow is not None,
        )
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
