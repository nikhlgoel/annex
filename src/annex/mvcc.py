"""Multi-version concurrency control.

Annex never mutates a stored vector in place.  An update allocates a **new
internal key** and marks the previous one dead at the committing sequence
number::

    key 7  doc="a"  born=3  dead=9      <- old version, still readable at snap<9
    key 12 doc="a"  born=9  dead=inf    <- current version

A *snapshot* is just an integer sequence number.  A version is visible to a
reader at snapshot ``s`` iff ``born <= s < dead``.  Because visibility is a pure
function of two integers, it can be evaluated inside the HNSW traversal at
essentially zero cost, which is what lets long-running scans coexist with
concurrent writers without any locking on the read path.

Dead versions stay in the index until :meth:`Collection.vacuum` removes those no
longer visible to any live snapshot - the same "oldest active snapshot"
horizon rule PostgreSQL uses.
"""

from __future__ import annotations

import itertools
import threading
from collections.abc import Callable
from dataclasses import dataclass, field

from .types import DocId, Metadata, Seq

INF: Seq = 1 << 62


@dataclass(slots=True)
class Version:
    """One immutable version of a document."""

    key: int
    doc_id: DocId
    born: Seq
    dead: Seq = INF
    metadata: Metadata = field(default_factory=dict)
    text: str | None = None

    def visible_at(self, snapshot: Seq) -> bool:
        return self.born <= snapshot < self.dead

    @property
    def version(self) -> int:
        """The version number callers see and pass back as ``if_version``.

        A record that carries a per-scope serial (``_sv``, assigned by the collection to every write that has a ``_scope``)
        shows that, so that a scope sees only the count of its own writes; any other record shows the commit sequence
        number of its write, which is collection-wide.
        """
        serial = self.metadata.get("_sv")
        return serial if isinstance(serial, int) and not isinstance(serial, bool) else self.born

    @property
    def is_live(self) -> bool:
        return self.dead == INF


class SnapshotRegistry:
    """Tracks open read snapshots so vacuum knows what it may reclaim."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counter = itertools.count(1)
        self._open: dict[int, Seq] = {}

    def acquire(self, seq: Seq) -> int:
        with self._lock:
            handle = next(self._counter)
            self._open[handle] = seq
            return handle

    def acquire_current(self, read: Callable[[], Seq]) -> tuple[int, Seq]:
        """Register a reader at the sequence ``read()`` returns, read inside the registry lock; returns the handle and
        that sequence.

        Reading the sequence first and registering it second leaves a window in which a vacuum computes its horizon
        without this reader and drops versions the reader is about to read. With the read inside the lock, a vacuum
        (which holds the collection lock, so the sequence cannot move while it runs) either sees this reader, or ran
        its horizon first, and then the reader reads a sequence at least that horizon: nothing it drops is visible there.
        """
        with self._lock:
            seq = read()
            handle = next(self._counter)
            self._open[handle] = seq
            return handle, seq

    def release(self, handle: int) -> None:
        with self._lock:
            self._open.pop(handle, None)

    def seqs(self) -> list[Seq]:
        """Sequence numbers of the open readers."""
        with self._lock:
            return list(self._open.values())

    def horizon(self, current: Seq) -> Seq:
        """The oldest sequence any open reader can still see."""
        with self._lock:
            return min(self._open.values(), default=current)

    def __len__(self) -> int:
        with self._lock:
            return len(self._open)


class Snapshot:
    """Context manager pinning a consistent point-in-time view."""

    __slots__ = ("_registry", "_handle", "seq", "collection", "__weakref__")

    def __init__(
        self, registry: SnapshotRegistry, seq: Seq | Callable[[], Seq], collection=None
    ) -> None:
        """``seq`` is a sequence number, or a function returning the current one: that is then read and registered in
        one step (see :meth:`SnapshotRegistry.acquire_current`)."""
        self._registry = registry
        self.collection = collection
        if callable(seq):
            self._handle, self.seq = registry.acquire_current(seq)
        else:
            self.seq = seq
            self._handle = registry.acquire(seq)

    def close(self) -> None:
        self._registry.release(self._handle)

    def __enter__(self) -> Snapshot:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<Snapshot seq={self.seq}>"
