"""Index interface.

Keys are *dense internal ids* assigned by the owning collection (0, 1, 2, ...).
Densification is what lets the whole engine use plain ``numpy`` row indexing
instead of Python dict lookups on the hot path.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    from .space import VectorSpace

Predicate = Callable[[int], bool]


class VectorIndex(ABC):
    """Approximate or exact nearest-neighbour index over dense internal keys."""

    #: storage backend holding the vectors this index navigates
    space: VectorSpace

    @abstractmethod
    def add(self, key: int, vector: np.ndarray) -> None:
        """Insert (or replace) the vector stored under ``key``."""

    #: whether :meth:`add_many` builds in bulk (one planned batch at a time, on every core) rather than one key at a time
    bulk_build = False

    def add_many(self, keys, vectors, *, threads: int = 0) -> None:
        """Insert ``vectors[i]`` under ``keys[i]``. An index with no bulk build adds them one at a time, in order."""
        for key, vector in zip(keys, vectors, strict=True):
            self.add(int(key), vector)

    @abstractmethod
    def remove(self, key: int) -> None:
        """Soft-delete ``key``; it must stop appearing in results."""

    def purge(self, key: int) -> None:
        """Erase ``key``: stop returning it and overwrite its stored vector."""
        self.remove(key)
        self.space.wipe(key)

    @abstractmethod
    def search(
        self,
        query: np.ndarray,
        k: int,
        *,
        ef: int | None = None,
        allow: Predicate | None = None,
        filter_mode: str = "traverse",
    ) -> list[tuple[int, float]]:
        """Return up to ``k`` ``(key, distance)`` pairs, best (smallest) first.

        ``filter_mode`` only matters to graph indexes: ``"traverse"`` walks every
        node and filters the results, ``"acorn"`` computes distances only for nodes
        that pass ``allow``.  Exhaustive indexes ignore it.
        """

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
        """:meth:`search` for each row of ``queries``: row ``i`` of the answer is ``search(queries[i], k, ...)``.

        ``threads`` lets an index run the rows at once (0: as it sees fit); the answer does not depend on it. This one
        runs them one after another.
        """
        return [self.search(q, k, ef=ef, allow=allow, filter_mode=filter_mode) for q in queries]

    def search_batch_flat(
        self,
        queries: np.ndarray,
        k: int,
        *,
        ef: int | None = None,
        allow: Predicate | None = None,
        filter_mode: str = "traverse",
        threads: int = 0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """:meth:`search_batch` as ``(keys, distances, counts)``: the hits of every row one after another, and how many
        each row has."""
        rows = self.search_batch(
            queries, k, ef=ef, allow=allow, filter_mode=filter_mode, threads=threads
        )
        return (
            np.array([key for row in rows for key, _ in row], dtype=np.uint32),
            np.array([d for row in rows for _, d in row], dtype=np.float64),
            np.array([len(row) for row in rows], dtype=np.uint32),
        )

    @property
    @abstractmethod
    def size(self) -> int:
        """Number of live vectors."""

    def __len__(self) -> int:
        return self.size

    def stats(self) -> dict:
        return {"type": type(self).__name__, "size": self.size}
