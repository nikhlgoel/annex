"""Does the graph reach every row a certificate would cover?

A certificate proves what the exact scan read, and a recall report measures what the graph returned. Neither says *why* a
row is never returned. The ways a committed row can be invisible to the graph walk are two: it is not a node of the graph
at all (an insert that was lost, a repair that dropped it), or it is a node that no walk from the entry point can reach
(every link into it was removed). Either one costs recall on queries whose answer is that row, silently, and nothing
else in the engine says so.

:func:`graph_coverage` checks both for the rows visible at a snapshot: membership (``levels_of``) and reachability on
layer 0 from the entry point, following the links the walk follows, through deleted nodes too (a walk passes through
them). It returns the counts, the first rows at fault, and two digests over ``(document id, birth sequence)`` pairs in the
format of a certificate's scope: one over every visible row, one over the visible rows the walk can reach. They are equal
exactly when the graph covers the scope, so a certificate's ``scope.digest`` (an unfiltered one) can be set beside the
second.

It is a diagnostic of one snapshot, not a proof about later writes. A flat index has no graph and is covered by
construction.

:func:`repair_graph` is the matching maintenance call: it takes each row no walk can reach out of the graph and inserts
it again. It is explicit and never automatic, because it changes links and draws new levels, so later inserts build a
different graph than they would have. It lasts as long as the process: reopening rebuilds the graph from the store.
"""

from __future__ import annotations

import contextlib
from collections import deque
from typing import TYPE_CHECKING, Any

from .certify import read_scope, scope_digest

if TYPE_CHECKING:
    from .db import Collection

FORMAT = "annex-coverage/1"
_SHOWN = 20


def _scan(col: Collection, items: list[tuple[int, Any]]) -> dict[str, Any]:
    index: Any = (
        col._index
    )  # a graph index has levels_of/neighbors/entry_point; the base class does not name them
    pairs = {key: (ver.doc_id, int(ver.born)) for key, ver in items}
    visible_digest = scope_digest(list(pairs.values()))
    if not hasattr(
        index, "levels_of"
    ):  # flat or quantised scan: every row is read, there is no graph to miss
        return {
            "graph": type(index).__name__,
            "rows": len(pairs),
            "in_graph": len(pairs),
            "reachable": len(pairs),
            "missing": [],
            "unreachable": [],
            "entry_point": None,
            "digest": visible_digest,
            "scope_digest": visible_digest,
        }
    in_graph: set[int] = set()
    for key in pairs:
        try:
            index.levels_of(key)
        except KeyError:
            continue
        in_graph.add(key)
    seen: set[int] = set()
    entry = index.entry_point
    if entry is not None:
        seen.add(entry)
        todo = deque([entry])
        while todo:
            for nxt in index.neighbors(todo.popleft(), 0):
                if nxt not in seen:
                    seen.add(nxt)
                    todo.append(nxt)
    reached = {key for key in in_graph if key in seen}
    missing = sorted(pairs[key] for key in pairs if key not in in_graph)
    unreachable = sorted(pairs[key] for key in in_graph if key not in seen)
    return {
        "graph": type(index).__name__,
        "rows": len(pairs),
        "in_graph": len(in_graph),
        "reachable": len(reached),
        "missing": [doc for doc, _ in missing[:_SHOWN]],
        "unreachable": [doc for doc, _ in unreachable[:_SHOWN]],
        "entry_point": entry,
        "digest": scope_digest([pairs[key] for key in reached]),
        "scope_digest": visible_digest,
    }


def _cut_off_keys(col: Collection) -> list[int]:
    """Keys of every visible row the graph walk cannot return, ascending: no layer-0 walk reaches it, or it is not a node
    at all. Caller holds the lock. The full list: :func:`graph_coverage` reports only the first few by name."""
    index: Any = col._index
    if not hasattr(index, "levels_of"):
        return []
    entry = index.entry_point
    seen = set() if entry is None else {entry}
    todo = deque(seen)
    while todo:
        for nxt in index.neighbors(todo.popleft(), 0):
            if nxt not in seen:
                seen.add(nxt)
                todo.append(nxt)
    seq = col.current_seq
    visible = (key for key, ver in col._versions.items() if ver.born <= seq < ver.dead)
    return sorted(set(visible) - seen)


def _reinsert(col: Collection, key: int) -> None:
    """Insert ``key``'s node again, leaving the stored vector as it is. Caller holds the lock."""
    index: Any = col._index
    index.relink(key)


def _repair_rounds(col: Collection, max_rounds: int) -> tuple[int, int]:
    """Reinsert cut-off rows until none is left or ``max_rounds`` is used up; return (rounds run, reinsertions).

    Reinserting one row re-selects its neighbours' links, so it can reach, or cut off, other rows.
    """
    rounds = reinserted = 0
    while rounds < max_rounds:
        keys = _cut_off_keys(col)
        if not keys:
            break
        for key in keys:
            _reinsert(col, key)
        rounds += 1
        reinserted += len(keys)
    return rounds, reinserted


def repair_graph(col: Collection, max_rounds: int = 5) -> dict[str, Any]:
    """Make rows the graph walk cannot reach reachable again, by reinserting them (see the module docstring).

    "Cannot reach" covers a row that is not a node at all, which a failure part-way through an earlier insert can leave.
    Reinsertion re-selects neighbours' links, so it can also cut off a row that was reachable; the next round sees it.
    Rows only an open snapshot still sees are not repaired. A collection that refuses writes is not repaired.

    There is no guarantee: a row whose neighbours' pruning rejects the back-link every time stays cut off (RESULTS R68),
    and is listed in ``remaining``.

    Returns ``unreachable_before`` and ``remaining`` (document ids), ``rounds`` and ``reinserted``. Rows, versions,
    vectors and therefore certified answers are unchanged; only graph links move."""

    def names(keys: list[int]) -> list[str]:
        return sorted(col._versions[k].doc_id for k in keys)

    with col._lock:
        col._check_writable()
        before = _cut_off_keys(col)
        rounds = reinserted = 0
        if before:
            with col._rewriting():  # links a lock-free search may be walking change: it runs again
                rounds, reinserted = _repair_rounds(col, max_rounds)
        return {
            "unreachable_before": names(before),
            "remaining": names(_cut_off_keys(col)),
            "rounds": rounds,
            "reinserted": reinserted,
        }


def graph_coverage(col: Collection, snapshot: int | None = None) -> dict[str, Any]:
    """Check that the graph covers every row visible now (see the module docstring).

    The walk over the graph runs without the collection lock. If it finds anything wrong, the check is repeated under the
    lock, where no write can be half done, and only that second answer is reported: a healthy collection never holds the
    lock for the walk, and an unhealthy one is not reported on a race.

    ``snapshot`` names a sequence the caller already pins (a recall report measures and checks coverage on one snapshot);
    without it the check pins the current one."""
    with contextlib.ExitStack() as stack:
        seq = (
            int(snapshot) if snapshot is not None else int(stack.enter_context(col.snapshot()).seq)
        )
        found = read_scope(col, seq, lambda items: _scan(col, items))
        if found["reachable"] != found["rows"]:
            with col._lock:
                items = [
                    (key, ver) for key, ver in col._versions.items() if ver.born <= seq < ver.dead
                ]
                found = _scan(col, items)
    ok = found["reachable"] == found["rows"] and found["digest"] == found["scope_digest"]
    return {
        "format": FORMAT,
        "snapshot": seq,
        **found,
        "ok": ok,
    }
