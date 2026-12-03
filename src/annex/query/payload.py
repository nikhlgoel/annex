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
from collections.abc import Iterable, Mapping
from typing import Any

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

    def __init__(self) -> None:
        self._fields: dict[str, dict[Any, set[int]]] = {}
        self._refused: set[str] = set()
        self._sorted: dict[str, list[tuple[float, int]]] = {}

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
        pairs = []
        for key, ver in versions.items():
            v = _value(ver.metadata, field)
            if v is not _MISSING and _numeric(v):
                pairs.append((v, key))
        pairs.sort()
        self._sorted[field] = pairs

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
        pairs, start, stop = self._span(field, bounds)
        return {k for _, k in pairs[start:stop]}

    def add(self, key: int, meta: Metadata) -> None:
        for field, pairs in self._sorted.items():
            v = _value(meta, field)
            if v is not _MISSING and _numeric(v):
                bisect.insort(pairs, (v, key))
        for field, lists in self._fields.items():
            v = _value(meta, field)
            if v is not _MISSING and _hashable(v):
                lists.setdefault(v, set()).add(key)

    def remove(self, key: int, meta: Metadata) -> None:
        for field, pairs in self._sorted.items():
            v = _value(meta, field)
            if v is not _MISSING and _numeric(v):
                i = bisect.bisect_left(pairs, (v, key))
                if i < len(pairs) and pairs[i] == (v, key):
                    del pairs[i]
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
