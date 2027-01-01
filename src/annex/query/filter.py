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
from .safe_regex import SafeRegex, WorkBudget

Predicate = Callable[[Metadata], bool]

_MISSING = object()

#: How deep boolean operators ($and, $or, $not) may nest.  Real filters nest a handful of levels;
#: the compiler, the planner and the predicate itself recurse once per level, so an unbounded
#: filter from a client is a way to exhaust the interpreter's stack (a 500 over HTTP).  64 is far
#: above anything written by hand and far below Python's default recursion limit of 1000.
MAX_DEPTH = 64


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
    #: boolean IR of the predicate, built in the same pass (see ``_field_tree``).  Node shapes:
    #: ``("and", (child, ...))``, ``("or", (child, ...))``, ``("not", child)``,
    #: ``("eq", field, values, exact_ok)``, ``("range", field, bounds, exact_ok)`` with ``bounds``
    #: as ``PayloadIndex.range_keys`` takes them, ``("except", field, values)`` for ``$ne`` / ``$nin``
    #: of plain scalars (no candidates come from it, but keys already held can be tested against it),
    #: and ``("opaque",)`` for anything the payload index cannot answer.  ``exact_ok`` is True only
    #: where the index answer equals the clause.
    tree: tuple = ("and", ())

    def __call__(self, metadata: Metadata) -> bool:
        return self.predicate(metadata)

    @property
    def has_boolean(self) -> bool:
        """The tree contains an ``or`` or a ``not`` node somewhere."""
        return _tree_has_boolean(self.tree)

    @property
    def exact_tree(self) -> bool:
        """The payload index can answer every leaf exactly (it still may not: a refused field, a broad range)."""
        return _tree_is_exact(self.tree)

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


_OPAQUE: tuple = ("opaque",)
_EVERYTHING: tuple = ("and", ())


def _tree_has_boolean(tree: tuple) -> bool:
    kind = tree[0]
    if kind in ("or", "not"):
        return True
    if kind == "and":
        return any(_tree_has_boolean(child) for child in tree[1])
    return False


def _tree_is_exact(tree: tuple) -> bool:
    kind = tree[0]
    if kind in ("eq", "range"):
        return tree[3]
    if kind in ("and", "or"):
        return all(map(_tree_is_exact, tree[1]))
    return kind == "not" and _tree_is_exact(tree[1])


def _unindexable(value: Any) -> bool:
    """An operand no payload lookup can hold: a container, or NaN (which never equals itself)."""
    if isinstance(value, (list, dict, set, frozenset)):
        return True
    if isinstance(value, float) and value != value:
        return True
    try:
        hash(value)
    except TypeError:
        return True
    return False


def _eq_tree(key: str, op: str, rhs: Any) -> tuple:
    """Leaf for a bare value, ``$eq`` or ``$in``.  The index answers it as ``==`` / ``in``; the
    answer equals the clause only for plain scalar operands (``_is_plain_scalar``), and a
    ``$in`` given as a list or tuple, as ``pure_index`` requires."""
    if op == "$in":
        items = tuple(rhs)
        exact = isinstance(rhs, (list, tuple)) and all(_is_plain_scalar(v) for v in items)
    else:
        items = (rhs,)
        exact = _is_plain_scalar(rhs)
    if any(_unindexable(v) for v in items):
        return _OPAQUE
    return ("eq", key, items, exact)


def _except_tree(key: str, op: str, rhs: Any) -> tuple:
    """Leaf for ``$ne`` or ``$nin``: true of every record not equal to one of the values, missing ones included."""
    items = tuple(rhs) if op == "$nin" else (rhs,)
    return ("except", key, items) if all(map(_is_plain_scalar, items)) else _OPAQUE


def _range_bounds(op: str, rhs: Any) -> tuple[Any, bool, Any, bool] | None:
    """The ``(lo, lo_in, hi, hi_in)`` one range clause imposes, the way ``compile_filter`` reads
    it for ``ranges``; ``None`` when the operand is not a number (the clause stays opaque)."""
    if op == "$between":
        if (
            isinstance(rhs, (list, tuple))
            and len(rhs) == 2
            and _is_number(rhs[0])
            and _is_number(rhs[1])
        ):
            return (rhs[0], True, rhs[1], True)
        return None
    if not _is_number(rhs):
        return None
    if op == "$gt":
        return (rhs, False, None, True)
    if op == "$gte":
        return (rhs, True, None, True)
    if op == "$lt":
        return (None, True, rhs, False)
    if op == "$lte":
        return (None, True, rhs, True)
    return None


def _plain_bounds(op: str, rhs: Any) -> bool:
    """Operands ``PayloadIndex`` holds exactly: int or float, not bool, not NaN."""
    operands = rhs if op == "$between" else (rhs,)
    return all(type(v) in (int, float) and v == v for v in operands)


def _meet(a: tuple[Any, bool, Any, bool], b: tuple[Any, bool, Any, bool]) -> tuple:
    """Conjunction of two bounds (``None`` is an open end and never tightens)."""
    lo, lo_in, hi, hi_in = a
    if b[0] is not None:
        lo, lo_in = _tighten_lo(lo, lo_in, b[0], b[1])
    if b[2] is not None:
        hi, hi_in = _tighten_hi(hi, hi_in, b[2], b[3])
    return (lo, lo_in, hi, hi_in)


def _field_tree(key: str, value: Any) -> tuple:
    """The tree for one field clause: a bare value, or an operator dict on that field.

    Range clauses on the field are combined into one ``range`` leaf, as ``compile_filter``
    combines them for ``ranges``; the leaf is exact only if every one of them is a plain number.
    """
    if isinstance(value, dict) and any(k.startswith("$") for k in value):
        clauses = list(value.items())
    else:
        clauses = [("$eq", value)]
    leaves: list[tuple] = []
    bounds = None
    range_exact = True
    for op, rhs in clauses:
        if op in _RANGE_OPS:
            b = _range_bounds(op, rhs)
            if b is None:
                leaves.append(_OPAQUE)
                range_exact = False
                continue
            range_exact = range_exact and _plain_bounds(op, rhs)
            bounds = b if bounds is None else _meet(bounds, b)
        elif op in ("$eq", "$in"):
            leaves.append(_eq_tree(key, op, rhs))
        elif op in ("$ne", "$nin"):
            leaves.append(_except_tree(key, op, rhs))
        else:  # $exists, $contains, $regex
            leaves.append(_OPAQUE)
    if bounds is not None:
        leaves.append(("range", key, bounds, range_exact))
    return leaves[0] if len(leaves) == 1 else ("and", tuple(leaves))


def compile_filter(spec: dict | None) -> Filter:
    """Compile a filter specification into a :class:`Filter`."""
    if spec is None or (isinstance(spec, dict) and not spec):
        return Filter(_always_true)
    if not isinstance(spec, dict):
        raise QueryError(f"a filter must be an object, got {type(spec).__name__}")
    fields: set[str] = set()
    eq_fields: set[str] = set()
    clauses = [0]
    pure = [True]  # see Filter.pure_index
    budget = WorkBudget()  # one regex work budget for the whole filter (see safe_regex.WORK_BUDGET)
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

    def clause_list(key: str, value: Any) -> list:
        # a dict or a string would iterate as keys or characters and fail with a misleading message
        if not isinstance(value, (list, tuple)):
            raise QueryError(f"{key} needs a list of filters, got {type(value).__name__}")
        return list(value)

    def build(  # noqa: C901 - a compiler is a dispatch table
        node: Any, conj: bool = True, depth: int = 0
    ) -> tuple[Predicate, tuple]:
        if not isinstance(node, dict):
            raise QueryError(f"filter node must be a dict, got {type(node).__name__}")
        if depth > MAX_DEPTH:
            raise QueryError(f"filter nested deeper than {MAX_DEPTH} levels")
        parts: list[Predicate] = []
        trees: list[tuple] = []
        for key, value in node.items():
            if not isinstance(key, str):
                raise QueryError(f"filter keys must be strings, got {key!r}")
            if not isinstance(key, str):
                raise QueryError(f"filter keys must be strings, got {type(key).__name__}")
            if key == "$and":
                subs = [build(v, conj, depth + 1) for v in clause_list(key, value)]
                parts.append(_all_of([p for p, _ in subs]))
                trees.append(("and", tuple(t for _, t in subs)))
            elif key == "$or":
                pure[0] = False
                subs = [build(v, False, depth + 1) for v in clause_list(key, value)]
                parts.append(_any_of([p for p, _ in subs]))
                trees.append(("or", tuple(t for _, t in subs)))
            elif key == "$not":
                pure[0] = False
                sub, sub_tree = build(value, False, depth + 1)
                parts.append(_negate(sub))
                trees.append(("not", sub_tree))
            elif key.startswith("$"):
                raise QueryError(f"unknown top-level operator {key!r}")
            else:
                fields.add(key)
                clauses[0] += 1
                if key in equality_seen:  # the index keeps one clause per field
                    pure[0] = False
                equality_seen.add(key)
                if isinstance(value, dict) and not all(isinstance(k, str) for k in value):
                    raise QueryError(f"the condition on {key!r} has a key that is not a string")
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
                    ops = [
                        (
                            op,
                            SafeRegex(rhs, budget)
                            if op == "$regex"
                            else list(rhs)
                            if isinstance(rhs, set)
                            else rhs,
                        )
                        for op, rhs in ops
                    ]
                    parts.append(_ops_on(key, ops))
                else:
                    eq_fields.add(key)
                    if not _is_plain_scalar(value):
                        pure[0] = False
                    if conj and key not in equalities:
                        equalities[key] = (value,)
                    parts.append(_ops_on(key, [("$eq", value)]))
                trees.append(_field_tree(key, value))
        if not parts:
            return _always_true, _EVERYTHING
        if len(parts) == 1:
            return parts[0], trees[0]
        return _all_of(parts), ("and", tuple(trees))

    predicate, tree = build(spec)
    return Filter(
        predicate,
        frozenset(fields),
        frozenset(eq_fields),
        clauses[0],
        equalities,
        ranges,
        pure[0] and clauses[0] > 0 and set(equalities) | set(ranges) == fields,
        tree,
    )
