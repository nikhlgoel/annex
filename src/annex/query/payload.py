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
import operator
import threading
from collections.abc import Callable, Iterable, Mapping
from typing import Any, TypeVar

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
_KEY_OF_PAIR = operator.itemgetter(1)
_R = TypeVar("_R")


def _numeric(v: Any) -> bool:
    return (
        isinstance(v, (int, float)) and v == v
    )  # bool counts: ``True < 2`` is true in the predicate


def _exact_float(v: Any) -> bool:
    try:
        return float(v) == v
    except OverflowError:
        return False


def _in_bounds(values: np.ndarray, bounds: tuple[Any, bool, Any, bool]) -> np.ndarray:
    lo, lo_in, hi, hi_in = bounds
    keep = ~np.isnan(values)  # NaN marks a key without a number
    if lo is not None:
        keep &= values >= lo if lo_in else values > lo
    if hi is not None:
        keep &= values <= hi if hi_in else values < hi
    return keep


def among(keys: np.ndarray, members: np.ndarray) -> np.ndarray:
    """Which of ``keys`` are in ``members``, both ascending."""
    if members.size * 16 < keys.size:  # few members, as in one of many ``$or`` branches: find each
        found = np.zeros(keys.size, dtype=bool)
        at = keys.searchsorted(members)
        at[at == keys.size] = 0
        found[at[keys[at] == members]] = True
        return found
    # else a table over the key range: one read a key, where a binary search for each costs about ten times that
    table = np.zeros(int(keys[-1]) + 1 if keys.size else 0, dtype=bool)
    table[members[: members.searchsorted(table.size)]] = True
    return table[keys]


def intersect_sorted(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The keys in both of two ascending arrays of distinct keys, ascending."""
    if a.size > b.size:
        a, b = b, a
    if not a.size:
        return a
    at = b.searchsorted(a)
    at[at == b.size] = 0
    return a[b[at] == a]


def _with_key(arr: np.ndarray, key: int) -> np.ndarray:
    """Ascending ``arr`` with ``key``. A new key is above every other, so it goes into spare room behind the array
    (doubled when used up) instead of into a copy of it; a reader's shorter view of the buffer stays as it was."""
    size = arr.size
    if size and key < arr[size - 1]:
        return np.insert(arr, arr.searchsorted(key), key)
    buf = arr.base
    if buf is None or buf.size == size:
        buf = np.empty(max(8, 2 * size), dtype=np.int64)
        buf[:size] = arr
    buf[size] = key
    return buf[: size + 1]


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
        #: ``field -> its number by key`` (NaN: none) for the fields of ``_sorted`` whose numbers floats hold exactly. A
        #: write sets one slot, and a comparison over the column answers a range without touching a key in Python
        self._columns: dict[str, np.ndarray] = {}
        #: ``field -> value -> the bucket's keys, ascending``, for the values a query has asked about. ``add`` replaces
        #: the array and never changes what a reader may hold (:func:`_with_key`); ``remove`` drops it, since vacuum
        #: removes keys by the thousand and the next query makes it once
        self._postings: dict[str, dict[Any, np.ndarray]] = {}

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
            if all(_exact_float(v) for v, _ in pairs):
                column = np.full(max(versions, default=-1) + 1, np.nan)
                column[[key for _, key in pairs]] = [v for v, _ in pairs]
                self._columns[field] = column
            self._sorted[field] = pairs  # last: readers take it to mean both are there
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

    def range_key_array(self, field: str, bounds: tuple[Any, bool, Any, bool]) -> np.ndarray:
        """The keys of the versions whose ``field`` lies in ``bounds``, as an array (unordered by key).

        Builds the array of the field's keys on first use, O(n) in Python. The caller must hold the collection lock, so
        that a write cannot move the list under the slice.
        """
        pairs, start, stop = self._span(field, bounds)
        arr = self._key_arrays.get(field)
        if arr is None:
            arr = np.fromiter((k for _, k in pairs), dtype=np.int64, count=len(pairs))
            self._key_arrays[field] = arr
        return arr[start:stop]

    def range_postings(self, field: str, bounds: tuple[Any, bool, Any, bool]) -> np.ndarray:
        """:meth:`range_keys` as an ascending array."""
        seen = self._mutations
        if not seen & 1:  # as in `range_keys`
            keys = self._range_sorted(field, bounds)
            if self._mutations == seen:
                return keys
        with self._lock:
            return self._range_sorted(field, bounds)

    def range_among(
        self, field: str, bounds: tuple[Any, bool, Any, bool], keys: np.ndarray
    ) -> np.ndarray:
        """Which of ``keys`` (ascending) hold a number of ``field`` within ``bounds``."""
        column = self._column(field, bounds)
        if column is None:
            return among(keys, self.range_postings(field, bounds))
        inside = keys.searchsorted(column.size)
        found = np.zeros(keys.size, dtype=bool)
        found[:inside] = _in_bounds(column[keys[:inside]], bounds)
        return found

    def _column(self, field: str, bounds: tuple[Any, bool, Any, bool]) -> np.ndarray | None:
        """The field's column, if comparing floats says what comparing the values themselves does."""
        lo, _, hi, _ = bounds
        if all(b is None or _exact_float(b) for b in (lo, hi)):
            return self._columns.get(field)
        return None

    def _range_sorted(self, field: str, bounds: tuple[Any, bool, Any, bool]) -> np.ndarray:
        pairs, start, stop = self._span(field, bounds)
        column = self._column(field, bounds)
        # a pass over the column costs about a nanosecond a key, reading a key off the list about fifty
        if column is not None and stop - start > column.size >> 6:
            return np.flatnonzero(_in_bounds(column, bounds))
        keys = np.fromiter(map(_KEY_OF_PAIR, pairs[start:stop]), dtype=np.int64)
        keys.sort()
        return keys

    def _set_value(self, field: str, key: int, v: Any) -> None:
        column = self._columns.get(field)
        if column is None:
            return
        if not _exact_float(v):
            del self._columns[field]
            return
        if key >= column.size:
            room = np.full(max(key + 1, 2 * column.size) - column.size, np.nan)
            column = self._columns[field] = np.concatenate([column, room])
        column[key] = v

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
                self._set_value(field, key, v)  # first: ``_remove`` clears what the list holds
                pairs.insert(i, (v, key))
                arr = self._key_arrays.get(field)
                if arr is not None:
                    self._key_arrays[field] = np.insert(arr, i, key)
        for field, lists in self._fields.items():
            v = _value(meta, field)
            if v is not _MISSING and _hashable(v):
                lists.setdefault(v, set()).add(key)
                cached = self._postings.get(field)
                if cached is not None and (arr := cached.get(v)) is not None:
                    cached[v] = _with_key(arr, key)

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
                    if (column := self._columns.get(field)) is not None:
                        column[key] = np.nan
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
                if field in self._postings:
                    self._postings[field].pop(v, None)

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

    def postings(self, field: str, values: Iterable[Any]) -> np.ndarray | None:
        """:meth:`lookup` as an ascending array (not to be written to); ``None`` if unusable."""
        lists = self._fields.get(field)
        if lists is None:
            return None
        values = tuple(values)
        if not all(map(_hashable, values)):
            return None
        cached = self._postings.setdefault(field, {})
        found = []
        for v in dict.fromkeys(values):  # ``1`` and ``True`` name one bucket: take it once
            arr = cached.get(v)
            if arr is None:
                with self._lock:  # a writer must not change the set while it is copied
                    bucket = lists.get(v)
                    if bucket is None:
                        continue
                    arr = np.fromiter(bucket, dtype=np.int64, count=len(bucket))
                    arr.sort()
                    cached[v] = arr
            found.append(arr)
        if len(found) == 1:
            return found[0]
        if not found:
            return np.empty(0, dtype=np.int64)
        return np.sort(np.concatenate(found))  # the buckets of a field are disjoint

    def one_state(self, read: Callable[[], _R]) -> _R:
        """What ``read`` answers from one state of the index, though it reads several lists: without the lock when no
        write ran meanwhile (as in :meth:`range_keys`), else again, at last under it."""
        for _ in range(3):
            seen = self._mutations
            if not seen & 1:
                result = read()
                if self._mutations == seen:
                    return result
        with self._lock:
            return read()

    def clear(self) -> None:
        self._fields.clear()
        self._refused.clear()
        self._sorted.clear()
        self._key_arrays.clear()
        self._columns.clear()
        self._postings.clear()
