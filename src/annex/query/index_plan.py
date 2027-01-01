"""Set algebra over payload-index answers for boolean filters.

:func:`index_set` evaluates the ``tree`` of a compiled :class:`~annex.query.filter.Filter`
(``and`` / ``or`` / ``not`` over ``eq`` / ``range`` / ``except`` / ``opaque`` leaves) into a candidate set
``S`` together with an ``exact`` flag.  The invariants, which every rule below preserves:

* ``S is None`` means no information (the universe).  Otherwise ``S`` is a **superset** of
  the keys in ``versions`` whose metadata satisfies the node.
* ``exact=True`` means ``S`` is **exactly** that set.  ``exact`` is only ever claimed when every
  leaf that produced it was exact, so a caller may skip the predicate for keys in ``S``.
* Every set returned is new, so the caller may mutate it.  Sets from the payload index are
  copied by ``lookup`` / ``range_keys``, and ``and`` / ``or`` / ``not`` build their own.

Why each rule keeps those invariants:

* ``eq`` / ``range``: the payload answer is a superset of the matches, and equal to them when
  the leaf's ``exact_ok`` holds (see ``filter._eq_tree`` / ``filter._field_tree``).  A refused
  field, an unusable operand or a too-broad range gives ``None``.
* ``and``: an intersection of supersets is a superset of the intersection.  It is exact when
  every child is exact, since then it is the intersection of exact sets.  An empty intersection
  is an empty superset of nothing, so it is exact whatever the children were.
* ``or``: a union of supersets is a superset of the union, and a ``None`` child makes the
  union unknown.  It is exact when every child is exact.
* ``not``: the complement is taken only of an **exact** child.  The complement of a superset is
  a subset, so complementing an inexact set would silently drop matching keys.  An inexact or
  unknown child gives ``None``.

:func:`index_mask` is the same algebra asked about keys the caller already holds, as boolean arrays.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from .payload import PayloadIndex, among


def index_set(
    tree: tuple,
    payload: PayloadIndex,
    versions: Mapping[int, Any],
    *,
    range_limit: float,
) -> tuple[set[int] | None, bool]:
    """Evaluate ``tree`` against the payload index; ``(S, exact)`` as described in the module.

    ``range_limit`` is the largest number of keys a range leaf may match before it is left to
    the predicate (a broad range narrows nothing and costs a set to build).
    """
    return _eval(tree, payload, versions, range_limit)


def _eval(
    node: tuple, payload: PayloadIndex, versions: Mapping[int, Any], range_limit: float
) -> tuple[set[int] | None, bool]:
    kind = node[0]
    if kind == "eq":
        _, field, values, exact_ok = node
        if payload.ensure(field, versions):
            found = payload.lookup(field, values)
            if found is not None:
                return found, exact_ok
        return None, False
    if kind == "range":
        _, field, bounds, exact_ok = node
        payload.ensure_range(field, versions)
        if payload.range_count(field, bounds) > range_limit:
            return None, False
        return payload.range_keys(field, bounds), exact_ok
    if kind in ("opaque", "except"):
        return None, False
    if kind == "and":
        children = node[1]
        if not children:
            return set(versions), True
        acc: set[int] | None = None
        exact = True
        for child in children:
            child_set, child_exact = _eval(child, payload, versions, range_limit)
            exact = exact and child_exact
            if child_set is None:
                continue
            # every set here is new (see module docstring), so narrowing it in place is safe
            if acc is None:
                acc = child_set
            else:
                acc &= child_set
            if not acc:
                return set(), True  # an empty superset: nothing can match
        if acc is None:
            return None, False
        return acc, exact
    if kind == "or":
        children = node[1]
        out: set[int] = set()
        exact = True
        for child in children:
            child_set, child_exact = _eval(child, payload, versions, range_limit)
            if child_set is None:
                return None, False
            out |= child_set
            exact = exact and child_exact
        return out, exact
    if kind == "not":
        child_set, child_exact = _eval(node[1], payload, versions, range_limit)
        return _complement(child_set, child_exact, versions)
    raise ValueError(f"unknown filter tree node {kind!r}")


def _complement(
    child_set: set[int] | None, child_exact: bool, versions: Mapping[int, Any]
) -> tuple[set[int] | None, bool]:
    # THE CRITICAL RULE: complement only an exact set.  The complement of a superset is a
    # subset, so complementing an inexact child would silently drop matching records.
    if child_set is None or not child_exact:
        return None, False
    return set(versions) - child_set, True


def index_mask(
    node: tuple,
    payload: PayloadIndex,
    versions: Mapping[int, Any],
    keys: np.ndarray,
    *,
    range_limit: float | None = None,
) -> tuple[np.ndarray | None, bool]:
    """Which of ``keys`` (ascending) satisfy ``node``, as booleans aligned with them; ``(mask, exact)`` by the rules of
    :func:`index_set`. ``$ne`` and ``$nin`` are answered too, being the complement of an equality over ``keys``.

    With ``range_limit`` the keys are candidates for the planner, and exactly what :func:`index_set` knows is answered:
    a plan, and so what a graph search returns, must not depend on which of the two made them."""
    kind = node[0]
    if kind == "eq":
        _, field, values, exact_ok = node
        if payload.ensure(field, versions):
            found = payload.postings(field, values)
            if found is not None:
                return among(keys, found), exact_ok
        return None, False
    if kind == "range":
        _, field, bounds, exact_ok = node
        payload.ensure_range(field, versions)
        if range_limit is not None and payload.range_count(field, bounds) > range_limit:
            return None, False
        return payload.range_among(field, bounds, keys), exact_ok
    if kind == "opaque" or (kind == "except" and range_limit is not None):
        return None, False
    if kind in ("except", "not"):
        child = ("eq", node[1], node[2], True) if kind == "except" else node[1]
        mask, exact = index_mask(child, payload, versions, keys, range_limit=range_limit)
        return (~mask, True) if mask is not None and exact else (None, False)
    if kind not in ("and", "or"):
        raise ValueError(f"unknown filter tree node {kind!r}")
    # folded as it goes: a filter from a client may have thousands of branches, and a mask is a byte a key
    acc: np.ndarray | None = None
    exact = True
    for child in node[1]:
        mask, child_exact = index_mask(child, payload, versions, keys, range_limit=range_limit)
        exact = exact and child_exact
        if mask is None:
            if kind == "or":
                return None, False
            continue
        if acc is None:
            acc = mask
        elif kind == "or":
            acc |= mask
        else:
            acc &= mask
        if kind == "and" and not acc.any():
            return acc, True
    if acc is None:
        if node[1]:
            return None, False
        return np.full(keys.size, kind == "and"), True
    return acc, exact
