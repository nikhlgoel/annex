"""Exhaustive exploration of a small model of PROVE's semantics, to find contradictions in the rules.

Model: documents a, b with 1-D vectors in {0, 1, 2}; one query point q = 0; top-1 by |v - q|, ties by
document name. Operations: write, delete, erase (legal right-to-erasure), open/close a reader snapshot,
query (at the latest commit or at an open snapshot), compact (drops versions no snapshot can see and
re-fits the segment model, which remembers every value it was fitted on), cache-insert, and a standing
query registered at threshold 1 ("tell me when anything within 1 of q arrives").

Every operation sequence up to depth N is explored for each combination of policy choices; for each
invariant the shortest violating trace is reported. A policy that violates an invariant is a design
decision the framework must not leave implicit.
"""

from __future__ import annotations

import itertools
from collections import deque
from dataclasses import dataclass, field, replace

DOCS = ("a", "b")
VALUES = (0, 1, 2)
Q = 0


@dataclass(frozen=True)
class State:
    seq: int = 0
    versions: tuple = ()  # (doc, value, born, dead, erased)
    snaps: tuple = ()  # open snapshots: (seq, answer when opened)
    model_fit: frozenset = frozenset()  # (doc, value) pairs the segment model was fitted on
    cache: tuple = ()  # (key, answer)
    notified: frozenset = frozenset()  # (doc, value) standing-query notifications delivered
    erased_docs: frozenset = frozenset()
    trace: tuple = field(default=(), compare=False, hash=False)


def visible(st, snap):
    return [(d, v) for d, v, born, dead, er in st.versions if born <= snap < dead and not er]


def visible_ignoring_erasure(st, snap):
    return [(d, v) for d, v, born, dead, er in st.versions if born <= snap < dead]


def top1(vs):
    return min(vs, key=lambda dv: (abs(dv[1] - Q), dv[0]))[0] if vs else None


def step(st, op, P):
    seq = st.seq
    if op[0] == "write":
        _, doc, val = op
        vs = tuple(
            (d, v, b, (seq + 1 if d == doc and dd == 10**9 else dd), e)
            for d, v, b, dd, e in st.versions
        )
        vs = vs + ((doc, val, seq + 1, 10**9, False),)
        notified = st.notified
        # standing query: checked at commit against the incoming vector (the other policy defers the check)
        if abs(val - Q) <= 1 and P["standing_check"] == "at_commit":
            notified = notified | {(doc, val)}
        return replace(
            st, seq=seq + 1, versions=vs, notified=notified, erased_docs=st.erased_docs - {doc}
        )
    if op[0] == "delete":
        _, doc = op
        vs = tuple(
            (d, v, b, (seq + 1 if d == doc and dd == 10**9 else dd), e)
            for d, v, b, dd, e in st.versions
        )
        return replace(st, seq=seq + 1, versions=vs)
    if op[0] == "erase":
        _, doc = op
        if P["erasure"] == "mvcc_tombstone":  # like a delete: old snapshots still see the data
            vs = tuple(
                (d, v, b, (seq + 1 if d == doc and dd == 10**9 else dd), e)
                for d, v, b, dd, e in st.versions
            )
        else:  # "purge_and_redact": every version disappears for every reader, now
            vs = tuple((d, v, b, dd, e or d == doc) for d, v, b, dd, e in st.versions)
        cache = st.cache
        if P["cache_purge_on_erase"]:
            cache = tuple((k, a) for k, a in cache if a != doc)
        model_fit = st.model_fit
        if P["refit_on_erase"]:
            model_fit = frozenset((d, v) for d, v in model_fit if d != doc)
        return replace(
            st,
            seq=seq + 1,
            versions=vs,
            cache=cache,
            model_fit=model_fit,
            erased_docs=st.erased_docs | {doc},
        )
    if op[0] == "open":
        return replace(
            st, snaps=tuple(sorted(st.snaps + ((seq, top1(visible(st, seq))),), key=str))
        )
    if op[0] == "close":
        s = list(st.snaps)
        s.remove(op[1])
        return replace(st, snaps=tuple(s))
    if op[0] == "compact":
        horizon = min(s for s, _ in st.snaps) if st.snaps else seq
        vs = tuple(x for x in st.versions if x[3] > horizon and not x[4])
        fit = frozenset((d, v) for d, v, b, dd, e in vs)
        return replace(
            st, versions=vs, model_fit=fit if P["refit_on_compact"] else st.model_fit | fit
        )
    if op[0] == "cache_insert":
        snap = op[1]
        key = ("q",) if P["cache_key"] == "query_only" else ("q", snap)
        ans = top1(visible(st, snap))
        return replace(st, cache=tuple(x for x in st.cache if x[0] != key) + ((key, ans),))
    raise ValueError(op)


def ops(st, P):
    out = (
        [("write", d, v) for d in DOCS for v in VALUES]
        + [("delete", d) for d in DOCS]
        + [("erase", d) for d in DOCS]
    )
    out.append(("open",))
    out += [("close", s) for s in set(st.snaps)]
    out.append(("compact",))
    out += [("cache_insert", s) for s in {x for x, _ in st.snaps} | {st.seq}]
    return out


def check(st, P):
    """Return the names of invariants violated in this state."""
    bad = []
    # I1 snapshot repeatability: the answer at an open snapshot must equal the answer when it was opened
    for s, ans in set(st.snaps):
        if top1(visible(st, s)) != ans:
            bad.append("I1 an open snapshot's answer changed")
    # I2 erasure completeness: erased data must not be returned by any open snapshot, cache or model
    for doc in st.erased_docs:
        for s in {x for x, _ in st.snaps} | {st.seq}:
            if top1(visible(st, s)) == doc:
                bad.append("I2 erased document still returned to an old snapshot")
        if any(a == doc for _, a in st.cache):
            bad.append("I2 erased document still served from the cache")
        if any(d == doc for d, _ in st.model_fit):
            bad.append("I2 erased data still inside a fitted segment model")
    # I3 cache soundness: a cache hit must equal a fresh answer at the same read point
    for key, ans in st.cache:
        snap = key[1] if len(key) > 1 else st.seq
        if snap in {x for x, _ in st.snaps} | {st.seq} and ans != top1(visible(st, snap)):
            bad.append("I3 cache served a stale answer")
    # I4 standing query completeness: every live vector within 1 of q must have been notified
    for d, v in visible(st, st.seq):
        if abs(v - Q) <= 1 and (d, v) not in st.notified:
            bad.append("I4 standing query missed an arrival")
    return bad


def explore(P, depth):
    first = {}
    start = State()
    seen = {start}
    dq = deque([(start, ())])
    while dq:
        st, tr = dq.popleft()
        for inv in check(st, P):
            first.setdefault(inv, tr)
        if len(tr) >= depth:
            continue
        for op in ops(st, P):
            nxt = step(st, op, P)
            if nxt not in seen:
                seen.add(nxt)
                dq.append((nxt, tr + (op,)))
    return first, len(seen)


POLICIES = {
    "erasure": ("mvcc_tombstone", "purge_and_redact"),
    "cache_key": ("query_only", "query_and_snapshot"),
    "cache_purge_on_erase": (False, True),
    "refit_on_erase": (False, True),
    "refit_on_compact": (False, True),
    "standing_check": ("at_commit", "at_compaction_only"),
}

if __name__ == "__main__":
    import sys

    depth = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    names = list(POLICIES)
    results = []
    for combo in itertools.product(*(POLICIES[k] for k in names)):
        P = dict(zip(names, combo, strict=True))
        first, n = explore(P, depth)
        results.append((P, first, n))
    clean = [r for r in results if not r[1]]
    print(
        f"explored {len(results)} policy combinations to depth {depth}; combinations with no violation: {len(clean)}"
    )
    for P, _first, _n in clean:
        print("  CLEAN:", P)
    # shortest counterexample per invariant, over all combinations
    worst = {}
    for P, first, _n in results:
        for inv, tr in first.items():
            if inv not in worst or len(tr) < len(worst[inv][1]):
                worst[inv] = (P, tr)
    print("\nshortest counterexample per invariant:")
    for inv, (P, tr) in sorted(worst.items()):
        print(f"- {inv}\n    trace: {list(tr)}\n    under: {dict(P)}")
    # which single policy choice is necessary for each invariant
    print("\ninvariant violated in how many of the combinations that choose each option:")
    for k in names:
        for opt in POLICIES[k]:
            sub = [r for r in results if r[0][k] == opt]
            viol = {}
            for _, first, _ in sub:
                for inv in first:
                    viol[inv[:2]] = viol.get(inv[:2], 0) + 1
            print(
                f"  {k}={opt}: {len(sub)} combos, violations by invariant {dict(sorted(viol.items()))}"
            )
