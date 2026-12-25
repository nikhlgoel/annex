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

import contextlib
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
        self._codes = self._enable_codes()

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

    def node_of(self, key: int) -> int:
        """The node that carries row ``key``: ``key`` itself, unless the row is a copy (``KeyError`` if there is none)."""
        if not kernel.HAS_SPANNING_TREE:  # every row is a node
            self._graph.level_of(key)
            return key
        return int(self._graph.node_of(key))

    def parent_of(self, key: int) -> int | None:
        """The parent, in the layer-0 tree, of the node that carries ``key``; ``None`` for the root."""
        return self._graph.parent_of(key)

    def levels_of(self, key: int) -> int:
        return int(self._graph.level_of(key))  # KeyError for an unknown key, as the dict lookup did

    def neighbors(self, key: int, level: int = 0) -> list[int]:
        return list(self._graph.neighbors(key, level))

    # ------------------------------------------------------------------ construction
    def _random_level(self) -> int:
        return int(-math.log(max(self._rng.random(), 1e-12)) * self._mL)

    def _enable_codes(self) -> bool:
        """S5, opt-in with ``ANNEX_S5=1`` and a kernel built with the ``s5`` feature: keep an 8-bit copy of the vectors so
        the walk can skip exact distances that cannot change the answer. Results are identical with it on or off."""
        if os.environ.get("ANNEX_S5") != "1" or not hasattr(self._graph, "forget_code"):
            return False
        return bool(self._graph.enable_codes(self.space.data))

    @contextlib.contextmanager
    def _writing_rows(self):
        """A write that did not finish may leave a row whose code no longer matches it, and a stale code drops true
        neighbours without any error: stop using the codes."""
        try:
            yield
        except BaseException:
            self._drop_codes()
            raise

    def _drop_codes(self) -> None:
        if self._codes:
            self._codes = False
            self._graph.disable_codes()  # works on a broken graph too, so the original error is what is raised

    def add(self, key: int, vector: np.ndarray) -> None:
        vector = np.asarray(vector, dtype=np.float32)
        if vector.shape != (
            self.space.dim,
        ):  # numpy would copy a single value across the whole row
            raise ValueError(f"a vector must have shape ({self.space.dim},), not {vector.shape}")
        vector = np.ascontiguousarray(vector)
        with self._writing_rows():
            if (
                self._codes
            ):  # the old code must not describe the new row, even before the graph is told
                self._graph.forget_code(key)
            self.space.set(key, vector)
            self._graph.add(self.space.data, key, self._random_level())

    def relink(self, key: int) -> None:
        """Insert ``key``'s node again from the vector already stored (the kernel detaches a node it already holds).

        The vector store is never written."""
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
        matrix = np.ascontiguousarray(vectors, dtype=np.float32)
        if matrix.size != n * self.space.dim:
            raise ValueError(
                f"{n} vectors must have shape ({n}, {self.space.dim}), not {matrix.shape}"
            )
        matrix = matrix.reshape(n, self.space.dim)
        if threads == 0:
            threads = int(os.environ.get("ANNEX_BUILD_THREADS", "0") or 0)
        levels = np.fromiter((self._random_level() for _ in range(n)), dtype=np.uint64, count=n)
        try:
            with self._writing_rows():
                if self._codes:
                    for key in keys:
                        self._graph.forget_code(int(key))
                self.space.set_many(keys.astype(np.int64), matrix)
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
        except KeyError:  # no node; the kernel has wiped the key's code all the same
            raise IndexError_(f"unknown key {key}") from None
        except BaseException:  # the graph may still hold the key, so no code of it may stay
            self._drop_codes()
            raise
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

    def search_batch(
        self,
        queries: np.ndarray,
        k: int,
        *,
        ef: int | None = None,
        allow: Predicate | None = None,
        filter_mode: str = "traverse",
        threads: int = 0,
    ) -> list[list[tuple[int, float]]]:
        """:meth:`search` for each row of ``queries``, in one kernel call on ``threads`` threads (0: every core, at most
        one per query): one lock and one release of the GIL for the whole batch. Row ``i`` is ``search(queries[i], ...)``
        bit for bit. A callable ``allow`` without a mask needs the GIL for every candidate, so it is searched row by row.
        """
        if filter_mode not in FILTER_MODES:
            raise ValueError(f"filter_mode must be one of {FILTER_MODES}, got {filter_mode!r}")
        queries = np.ascontiguousarray(queries, dtype=np.float32).reshape(-1, self.space.dim)
        mask = getattr(allow, "mask", None) if allow is not None else None
        if not kernel.HAS_BATCH_SEARCH or (allow is not None and mask is None):
            return super().search_batch(queries, k, ef=ef, allow=allow, filter_mode=filter_mode)
        if k <= 0 or self._graph.entry_point is None:
            return [[] for _ in range(len(queries))]
        ef = max(ef or self.cfg.ef_search, k)
        acorn = filter_mode == "acorn" and allow is not None
        # a writer can add a row this view of the matrix lacks: see ``search``
        for attempt in range(16):
            try:
                found = self._graph.search_batch(
                    self.space.data, queries, k, ef, mask, acorn, threads
                )
                break
            except IndexError as exc:
                if "outside the matrix" not in str(exc) or attempt == 15:
                    raise
        return [[(int(key), float(d)) for key, d in row] for row in found]

    # ------------------------------------------------------------------
    def stats(self) -> dict:
        total, nodes = self._graph.degree_sum_l0()
        return {
            "type": "hnsw",
            "size": self.size,
            "nodes": int(self._graph.nodes),
            "copies": int(self._graph.copies) if kernel.HAS_SPANNING_TREE else 0,
            "deleted": int(self._graph.deleted),
            "levels": self.max_level + 1,
            "avg_degree_l0": (total / nodes) if nodes else 0.0,
            "distance_calls": int(self._graph.distance_calls),
            "memory_bytes": self.space.memory_bytes(),
            "ef_search": self.cfg.ef_search,
            "m": self.cfg.m,
            "native_graph": True,
            "traversal_codes": self._codes,
            "codes_skipped": int(self._graph.codes_skipped) if self._codes else 0,
        }
