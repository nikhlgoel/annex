"""Equality payload index: ``field -> value -> {internal keys}``.

Without it, every filtered exact scan evaluates the Python predicate on *every*
version in the collection.  With it, a filter such as ``{"tenant": "acme"}``
produces its candidate keys by dictionary lookup, and the full predicate is only
evaluated on those candidates.

Indexes are built lazily the first time a query constrains a field by equality,
then kept current on every write.  A field whose values are almost all distinct
(an id, a timestamp) is *refused*: an index there would cost memory and narrow
nothing.  The index only ever narrows; the compiled predicate still decides, so a
result can never differ from an unindexed scan.
"""

from __future__ import annotations

import bisect
import threading
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np

from ..types import Metadata

_MISSING = object()


def _value(meta: Metadata, path: str) -> Any:
    cur: Any = meta
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return _MISSING
    return cur


_KEY_MAX = 1 << 62


def _numeric(v: Any) -> bool:
    return (
        isinstance(v, (int, float)) and v == v
    )  # bool counts: ``True < 2`` is true in the predicate


def _hashable(v: Any) -> bool:
    """Whether a dict lookup finds what ``==`` would. numpy's float32 and float16 compare equal to a stored float
    and hash differently, so the index must leave them to the predicate."""
    if isinstance(v, np.generic) and not isinstance(v, (float, str, np.integer, np.bool_)):
        return False
    try:
        hash(v)
    except TypeError:
        return False
    return True


class PayloadIndex:
    """Lazily built, write-maintained inverted lists for equality filters."""

    #: a field is refused when distinct values exceed this fraction of versions
    max_cardinality_ratio = 0.25
    #: ...but small collections may always be indexed
    min_distinct_allowed = 1_000

    def __init__(self, lock: threading.RLock | None = None) -> None:
        """``lock`` is the one every writer holds while it calls :meth:`add` or :meth:`remove` (the collection's).

        Readers take no lock, so the lists a query builds on first use are built under it: built beside a writer, a
        list could miss the key being written, for good. And a reader's range slice is checked against ``_mutations``.
        """
        self._lock = lock if lock is not None else threading.RLock()
        #: odd while :meth:`add` or :meth:`remove` runs, bumped twice by each (a sequence lock for :meth:`range_keys`)
        self._mutations = 0
        self._fields: dict[str, dict[Any, set[int]]] = {}
        self._refused: set[str] = set()
        self._sorted: dict[str, list[tuple[float, int]]] = {}
        # the keys of ``_sorted[field]`` in the same order, as an array, for the fields a broad range filter has asked
        # about; kept in step by ``add`` and ``remove`` (an O(n) copy per write, only for those fields)
        self._key_arrays: dict[str, np.ndarray] = {}

    def has(self, field: str) -> bool:
        return field in self._fields

    @property
    def indexed_fields(self) -> list[str]:
        return sorted(self._fields)

    def ensure(self, field: str, versions: Mapping[int, Any]) -> bool:
        """Build the index for ``field`` if absent. ``False`` means it was refused."""
        if field in self._fields:
            return True
        if field in self._refused:
            return False
        with self._lock:
            if field in self._fields or field in self._refused:  # built by another reader meanwhile
                return field in self._fields
            return self._build(field, versions)

    def _build(self, field: str, versions: Mapping[int, Any]) -> bool:
        lists: dict[Any, set[int]] = {}
        limit = max(self.min_distinct_allowed, int(self.max_cardinality_ratio * len(versions)))
        for key, ver in versions.items():
            v = _value(ver.metadata, field)
            if v is _MISSING or not _hashable(v):
                continue
            lists.setdefault(v, set()).add(key)
            if len(lists) > limit:
                self._refused.add(field)
                return False
        self._fields[field] = lists
        return True

    def ensure_range(self, field: str, versions: Mapping[int, Any]) -> None:
        """Build the sorted ``(value, key)`` list for numeric range filters on ``field``."""
        if field in self._sorted:
            return
        with self._lock:
            if field in self._sorted:
                return
            pairs = []
            for key, ver in versions.items():
                v = _value(ver.metadata, field)
                if v is not _MISSING and _numeric(v):
                    pairs.append((v, key))
            pairs.sort()
            self._sorted[field] = pairs
            self._key_arrays.pop(field, None)

    def _span(self, field: str, bounds: tuple[Any, bool, Any, bool]) -> tuple[list, int, int]:
        pairs = self._sorted[field]
        lo, lo_in, hi, hi_in = bounds
        start = 0
        if lo is not None:
            start = (
                bisect.bisect_left(pairs, (lo, -1))
                if lo_in
                else bisect.bisect_right(pairs, (lo, _KEY_MAX))
            )
        stop = len(pairs)
        if hi is not None:
            stop = (
                bisect.bisect_right(pairs, (hi, _KEY_MAX))
                if hi_in
                else bisect.bisect_left(pairs, (hi, -1))
            )
        return pairs, start, max(start, stop)

    def has_range(self, field: str) -> bool:
        """Whether the sorted list for numeric range filters on ``field`` has been built."""
        return field in self._sorted

    def range_count(self, field: str, bounds: tuple[Any, bool, Any, bool]) -> int:
        _, start, stop = self._span(field, bounds)
        return stop - start

    def range_keys(self, field: str, bounds: tuple[Any, bool, Any, bool]) -> set[int]:
        # Two bisections and a slice: an insertion between them shifts the list, and the slice then drops a key that
        # matches. Lock-free when no write ran meanwhile (``_mutations`` unchanged and even), else again under the lock.
        seen = self._mutations
        if not seen & 1:
            pairs, start, stop = self._span(field, bounds)
            keys = {k for _, k in pairs[start:stop]}
            if self._mutations == seen:
                return keys
        with self._lock:
            pairs, start, stop = self._span(field, bounds)
            return {k for _, k in pairs[start:stop]}

    def has_key_array(self, field: str) -> bool:
        return field in self._key_arrays

    def range_key_array(
        self, field: str, bounds: tuple[Any, bool, Any, bool], *, build: bool = True
    ) -> np.ndarray | None:
        """The keys of the versions whose ``field`` lies in ``bounds``, as an array (unordered by key).

        Builds the array of the field's keys on first use, O(n) in Python; ``build=False`` returns ``None`` instead of
        building it. The caller must hold the collection lock, so that a write cannot move the list under the slice.
        """
        pairs, start, stop = self._span(field, bounds)
        arr = self._key_arrays.get(field)
        if arr is None:
            if not build:
                return None
            arr = np.fromiter((k for _, k in pairs), dtype=np.int64, count=len(pairs))
            self._key_arrays[field] = arr
        return arr[start:stop]

    def add(self, key: int, meta: Metadata) -> None:
        self._mutations += 1
        try:
            self._add(key, meta)
        finally:
            self._mutations += 1

    def _add(self, key: int, meta: Metadata) -> None:
        for field, pairs in self._sorted.items():
            v = _value(meta, field)
            if v is not _MISSING and _numeric(v):
                i = bisect.bisect_left(pairs, (v, key))
                pairs.insert(i, (v, key))
                arr = self._key_arrays.get(field)
                if arr is not None:
                    self._key_arrays[field] = np.insert(arr, i, key)
        for field, lists in self._fields.items():
            v = _value(meta, field)
            if v is not _MISSING and _hashable(v):
                lists.setdefault(v, set()).add(key)

    def remove(self, key: int, meta: Metadata) -> None:
        self._mutations += 1
        try:
            self._remove(key, meta)
        finally:
            self._mutations += 1

    def _remove(self, key: int, meta: Metadata) -> None:
        for field, pairs in self._sorted.items():
            v = _value(meta, field)
            if v is not _MISSING and _numeric(v):
                i = bisect.bisect_left(pairs, (v, key))
                if i < len(pairs) and pairs[i] == (v, key):
                    del pairs[i]
                    arr = self._key_arrays.get(field)
                    if arr is not None:
                        self._key_arrays[field] = np.delete(arr, i)
        for field, lists in self._fields.items():
            v = _value(meta, field)
            if v is _MISSING or not _hashable(v):
                continue
            bucket = lists.get(v)
            if bucket is not None:
                bucket.discard(key)
                if not bucket:
                    del lists[v]

    def lookup(self, field: str, values: Iterable[Any]) -> set[int] | None:
        """Keys whose ``field`` equals any of ``values``; ``None`` if unusable."""
        lists = self._fields.get(field)
        if lists is None:
            return None
        out: set[int] = set()
        for v in values:
            if not _hashable(v):
                return None
            out |= lists.get(v, set())
        return out

    def clear(self) -> None:
        self._fields.clear()
        self._refused.clear()
        self._sorted.clear()
        self._key_arrays.clear()
