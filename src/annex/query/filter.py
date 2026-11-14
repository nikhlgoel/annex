"""A MongoDB-flavoured metadata filter DSL, compiled to a Python closure.

Example::

    {"$and": [{"year": {"$gte": 2020}},
              {"tags": {"$contains": "ml"}},
              {"$not": {"status": "draft"}}]}

Compilation happens once per query; evaluation is then a plain function call per
candidate, which keeps the predicate cheap enough to run *inside* the HNSW
traversal rather than as a post-filter.

The compiler also reports **selectivity hints** (how many fields are
constrained, whether an equality on an indexed field exists) which the planner
uses to choose between pre-filtering and graph traversal.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ..errors import QueryError
from ..types import Metadata
from .safe_regex import SafeRegex

Predicate = Callable[[Metadata], bool]

_MISSING = object()


def _get(meta: Metadata, path: str) -> Any:
    """Resolve a dotted path such as ``author.name``."""
    cur: Any = meta
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return _MISSING
    return cur


def _cmp(op: str, left: Any, right: Any) -> bool:
    if op == "$exists":
        return bool(right) is (left is not _MISSING)
    if left is _MISSING:
        return op in ("$ne", "$nin")
    try:
        if op == "$eq":
            return bool(left == right)
        if op == "$ne":
            return bool(left != right)
        if op == "$gt":
            return left > right
        if op == "$gte":
            return left >= right
        if op == "$lt":
            return left < right
        if op == "$lte":
            return left <= right
        if op == "$in":
            return left in right
        if op == "$nin":
            return left not in right
        if op == "$contains":
            return right in left
        if op == "$regex":
            return right.search(str(left))
        if op == "$between":
            lo, hi = right
            return lo <= left <= hi
    except TypeError:
        return False
    raise QueryError(f"unsupported filter operator {op!r}")


@dataclass(slots=True)
class Filter:
    """A compiled filter plus the statistics the planner cares about."""

    predicate: Predicate
    fields: frozenset[str] = field(default_factory=frozenset)
    equality_fields: frozenset[str] = field(default_factory=frozenset)
    clauses: int = 0
    #: ``field -> allowed values`` for equality / ``$in`` constraints that every
    #: match must satisfy (top-level and ``$and`` only, never under ``$or``/``$not``).
    #: A payload index can use these to narrow candidates; the predicate still decides.
    equalities: dict[str, tuple[Any, ...]] = field(default_factory=dict)
    #: ``field -> (lo, lo_inclusive, hi, hi_inclusive)`` numeric bounds every match must
    #: satisfy; ``None`` for an open end.  Same conjunction-only rule as ``equalities``.
    ranges: dict[str, tuple[Any, bool, Any, bool]] = field(default_factory=dict)
    #: the predicate is exactly "every field in ``equalities`` equals one of its values and every
    #: field in ``ranges`` lies within its bounds": only bare / ``$eq`` / ``$in`` clauses (operands
    #: ``str``, ``int``, ``bool``, non-NaN ``float`` or ``None``; ``$in``: a list of those) and
    #: ``$gt`` / ``$gte`` / ``$lt`` / ``$lte`` / ``$between`` clauses (plain numeric operands), on
    #: distinct fields, joined by AND.  A payload index that answered all of them then holds the
    #: matches themselves.
    pure_index: bool = False

    def __call__(self, metadata: Metadata) -> bool:
        return self.predicate(metadata)

    @property
    def is_trivial(self) -> bool:
        return self.clauses == 0

    @property
    def always_true(self) -> bool:
        """The predicate accepts everything.  Stricter than ``is_trivial``: ``{"$or": []}`` has
        no clauses either, yet matches nothing."""
        return self.predicate is _always_true

    def estimated_selectivity(self) -> float:
        """Crude prior: each equality clause cuts the candidate set by ~10x,
        each range clause by ~3x.  Clamped into ``[0.001, 1.0]``."""
        eq = len(self.equality_fields)
        other = max(self.clauses - eq, 0)
        return max(0.001, min(1.0, (0.1**eq) * (0.33**other)))


def _always_true(_meta: Metadata) -> bool:
    return True


def _all_of(subs: list[Predicate]) -> Predicate:
    def run(meta: Metadata) -> bool:
        return all(sub(meta) for sub in subs)

    return run


def _any_of(subs: list[Predicate]) -> Predicate:
    def run(meta: Metadata) -> bool:
        return any(sub(meta) for sub in subs)

    return run


def _negate(sub: Predicate) -> Predicate:
    def run(meta: Metadata) -> bool:
        return not sub(meta)

    return run


def _ops_on(field: str, ops: list[tuple[str, Any]]) -> Predicate:
    def run(meta: Metadata) -> bool:
        value = _get(meta, field)
        return all(_cmp(op, value, rhs) for op, rhs in ops)

    return run


_RANGE_OPS = frozenset({"$gt", "$gte", "$lt", "$lte", "$between"})
_FIELD_OPS = _RANGE_OPS | {"$eq", "$ne", "$in", "$nin", "$contains", "$regex", "$exists"}


def _check_op(field: str, op: str, rhs: Any) -> None:
    """Reject malformed conditions when the filter is compiled, whatever the data holds.

    Evaluation alone only fails on documents that have the field, so a typo would otherwise
    return an empty answer on some collections and an error on others.
    """
    if op not in _FIELD_OPS:
        raise QueryError(f"unknown operator {op!r} on field {field!r}")
    if op in ("$in", "$nin") and not isinstance(rhs, (list, tuple, set)):
        raise QueryError(f"{op} on {field!r} needs a list, got {type(rhs).__name__}")
    if op == "$between" and not (isinstance(rhs, (list, tuple)) and len(rhs) == 2):
        raise QueryError(f"$between on {field!r} needs [low, high]")
    if op == "$regex":
        if not isinstance(rhs, str):
            raise QueryError(f"$regex on {field!r} needs a string")
        try:
            re.compile(rhs)
        except re.error as exc:
            raise QueryError(f"invalid $regex on {field!r}: {exc}") from exc
        except RecursionError as exc:
            raise QueryError(f"invalid $regex on {field!r}: nested too deep") from exc


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and v == v  # excludes NaN


_SCALARS = (str, int, bool, float, type(None))


def _is_plain_scalar(v: Any) -> bool:
    """An operand whose dict-key equality is the predicate's ``==`` (exact types: no subclass
    can redefine either; NaN is out because a dict finds the *same* NaN object, ``==`` never)."""
    return type(v) in _SCALARS and v == v


def _is_plain_number(v: Any) -> bool:
    return type(v) in (int, float, bool) and v == v


def _pure_ops(ops: list[tuple[str, Any]]) -> bool:
    """Does this field's clause say only what the payload index can answer exactly?"""
    if len(ops) == 1 and ops[0][0] == "$eq":
        return _is_plain_scalar(ops[0][1])
    if len(ops) == 1 and ops[0][0] == "$in":
        rhs = ops[0][1]
        return isinstance(rhs, (list, tuple)) and all(_is_plain_scalar(v) for v in rhs)
    for op, rhs in ops:
        if op == "$between":
            ok = (
                isinstance(rhs, (list, tuple)) and len(rhs) == 2 and all(map(_is_plain_number, rhs))
            )
        else:
            ok = op in _RANGE_OPS and _is_plain_number(rhs)
        if not ok:
            return False
    return True


def _tighten_lo(cur: Any, cur_in: bool, new: Any, new_in: bool) -> tuple[Any, bool]:
    if cur is None or new > cur or (new == cur and not new_in):
        return new, new_in
    return cur, cur_in


def _tighten_hi(cur: Any, cur_in: bool, new: Any, new_in: bool) -> tuple[Any, bool]:
    if cur is None or new < cur or (new == cur and not new_in):
        return new, new_in
    return cur, cur_in


def compile_filter(spec: dict | None) -> Filter:
    """Compile a filter specification into a :class:`Filter`."""
    if not spec:
        return Filter(_always_true)
    fields: set[str] = set()
    eq_fields: set[str] = set()
    clauses = [0]
    pure = [True]  # see Filter.pure_index
    equality_seen: set[str] = set()
    equalities: dict[str, tuple[Any, ...]] = {}
    ranges: dict[str, tuple[Any, bool, Any, bool]] = {}

    def note_range(key: str, op: str, rhs: Any) -> None:
        lo, lo_in, hi, hi_in = ranges.get(key, (None, True, None, True))
        if op == "$between" and isinstance(rhs, (list, tuple)) and len(rhs) == 2:
            lo2, hi2 = rhs
            if not (_is_number(lo2) and _is_number(hi2)):
                return
            lo, lo_in = _tighten_lo(lo, lo_in, lo2, True)
            hi, hi_in = _tighten_hi(hi, hi_in, hi2, True)
        elif _is_number(rhs):
            if op in ("$gt", "$gte"):
                lo, lo_in = _tighten_lo(lo, lo_in, rhs, op == "$gte")
            elif op in ("$lt", "$lte"):
                hi, hi_in = _tighten_hi(hi, hi_in, rhs, op == "$lte")
            else:
                return
        else:
            return
        ranges[key] = (lo, lo_in, hi, hi_in)

    def build(node: Any, conj: bool = True) -> Predicate:  # noqa: C901 - a compiler is a dispatch table
        if not isinstance(node, dict):
            raise QueryError(f"filter node must be a dict, got {type(node).__name__}")
        parts: list[Predicate] = []
        for key, value in node.items():
            if key == "$and":
                parts.append(_all_of([build(v, conj) for v in value]))
            elif key == "$or":
                pure[0] = False
                parts.append(_any_of([build(v, False) for v in value]))
            elif key == "$not":
                pure[0] = False
                parts.append(_negate(build(value, False)))
            elif key.startswith("$"):
                raise QueryError(f"unknown top-level operator {key!r}")
            else:
                fields.add(key)
                clauses[0] += 1
                if key in equality_seen:  # the index keeps one clause per field
                    pure[0] = False
                equality_seen.add(key)
                if isinstance(value, dict) and any(k.startswith("$") for k in value):
                    ops = list(value.items())
                    if not _pure_ops(ops):
                        pure[0] = False
                    for op, rhs in ops:
                        _check_op(key, op, rhs)
                        if conj and op in _RANGE_OPS:
                            note_range(key, op, rhs)
                        if op == "$eq":
                            eq_fields.add(key)
                        if conj and key not in equalities:
                            if op == "$eq":
                                equalities[key] = (rhs,)
                            elif op == "$in" and isinstance(rhs, (list, tuple, set)):
                                equalities[key] = tuple(rhs)
                    # $regex runs on a linear-time matcher: re backtracks exponentially
                    ops = [(op, SafeRegex(rhs) if op == "$regex" else rhs) for op, rhs in ops]
                    parts.append(_ops_on(key, ops))
                else:
                    eq_fields.add(key)
                    if not _is_plain_scalar(value):
                        pure[0] = False
                    if conj and key not in equalities:
                        equalities[key] = (value,)
                    parts.append(_ops_on(key, [("$eq", value)]))
        if not parts:
            return _always_true
        if len(parts) == 1:
            return parts[0]
        return _all_of(parts)

    predicate = build(spec)
    return Filter(
        predicate,
        frozenset(fields),
        frozenset(eq_fields),
        clauses[0],
        equalities,
        ranges,
        pure[0] and clauses[0] > 0 and set(equalities) | set(ranges) == fields,
    )
