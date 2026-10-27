"""Exhaustive check of edge-sync semantics for agent memory (two replicas working offline, then syncing).

State of a replica = the set of operation events it knows. Each event has a dot (replica, counter), a
document, a kind (upsert / delete / erase), a value for upserts, and its causal context (the dots its
replica knew when it was created). The live memory is a pure function of the event set:

  an upsert u is live unless
    - a later upsert or a delete of the same document observed it (u.dot in their context), or
    - an erase e of the same document did NOT happen-before u (e.dot not in u's context), i.e. erasure
      removes everything before or concurrent with it; a re-add made after seeing the erasure survives.

Policies compared:
  causal  : the rule above (concurrent upserts stay as siblings)
  lww     : last-writer-wins by (counter, replica); erase handled like delete
  erase_as_delete : causal, but erase only removes what it observed (like delete)

Invariants:
  I1 convergence      replicas that know the same events show the same live memory
  I2 erasure wins     no live upsert or retained payload that an erasure applies to
  I3 no silent loss   an upsert disappears only if a known event observed it (or an erasure applies)
  I4 re-add allowed   an upsert made after seeing an erasure stays live
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

REPLICAS = (0, 1)
DOC = "a"


@dataclass(frozen=True)
class Ev:
    dot: tuple
    kind: str
    value: int
    ctx: frozenset


def live(events, policy):
    ups = [e for e in events if e.kind == "upsert"]
    out = set()
    for u in ups:
        dead = False
        for e in events:
            if e is u:
                continue
            if e.kind in ("upsert", "delete") and u.dot in e.ctx:
                dead = True
            if e.kind == "erase":
                if policy == "erase_as_delete" or policy == "lww":
                    if u.dot in e.ctx:
                        dead = True
                elif e.dot not in u.ctx:
                    dead = True
        if not dead:
            out.add(u)
    if policy == "lww" and out:
        last_writes = [e for e in events if e.kind in ("upsert", "delete", "erase")]
        winner = max(last_writes, key=lambda e: (e.dot[1], e.dot[0]))
        out = {winner} if winner.kind == "upsert" and winner in out else set()
    return frozenset(out)


def erased_payload_violations(events, policy):
    """Upserts an erasure applies to (before or concurrent with it) that are still live."""
    bad = 0
    for e in events:
        if e.kind != "erase":
            continue
        for u in live(events, policy):
            if e.dot not in u.ctx:
                bad += 1
    return bad


def silent_losses(events, policy):
    lv = live(events, policy)
    lost = 0
    for u in (e for e in events if e.kind == "upsert"):
        if u in lv:
            continue
        observed = any(
            e is not u and e.kind in ("upsert", "delete", "erase") and u.dot in e.ctx
            for e in events
        )
        erased = any(e.kind == "erase" and e.dot not in u.ctx for e in events)
        if not observed and not erased:
            lost += 1
    return lost


def readd_violations(events, policy):
    lv = live(events, policy)
    bad = 0
    for u in (e for e in events if e.kind == "upsert"):
        after_all_erasures = all(e.dot in u.ctx for e in events if e.kind == "erase")
        superseded = any(
            e is not u and e.kind in ("upsert", "delete") and u.dot in e.ctx for e in events
        )
        if (
            any(e.kind == "erase" for e in events)
            and after_all_erasures
            and not superseded
            and u not in lv
        ):
            bad += 1
    return bad


def explore(policy, depth):
    start = (frozenset(), frozenset(), (0, 0))  # events known by r0, r1, counters
    seen = {start}
    dq = deque([(start, ())])
    first = {}
    while dq:
        (k0, k1, cnt), tr = dq.popleft()
        known = (k0, k1)
        for r in REPLICAS:
            ev = known[r]
            if erased_payload_violations(ev, policy):
                first.setdefault("I2 erased data still live", tr)
            if silent_losses(ev, policy):
                first.setdefault("I3 an update vanished without being observed", tr)
            if readd_violations(ev, policy):
                first.setdefault("I4 a deliberate re-add after erasure was dropped", tr)
        if k0 == k1 and live(k0, policy) != live(k1, policy):
            first.setdefault("I1 replicas with the same events disagree", tr)
        if len(tr) >= depth:
            continue
        moves = []
        for r in REPLICAS:
            for kind, val in (("upsert", 1), ("upsert", 2), ("delete", 0), ("erase", 0)):
                c = list(cnt)
                c[r] += 1
                e = Ev((r, c[r]), kind, val, frozenset(x.dot for x in known[r]))
                nk = list(known)
                nk[r] = nk[r] | {e}
                moves.append(((nk[0], nk[1], tuple(c)), (f"r{r}", kind, val)))
        moves.append(((k0 | k1, k1, cnt), ("sync r1->r0",)))
        moves.append(((k0, k1 | k0, cnt), ("sync r0->r1",)))
        for st, op in moves:
            if st not in seen:
                seen.add(st)
                dq.append((st, tr + (op,)))
    return first, len(seen)


if __name__ == "__main__":
    import sys

    depth = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    for policy in ("causal", "lww", "erase_as_delete"):
        first, n = explore(policy, depth)
        print(f"\npolicy {policy}: {n} states explored, depth {depth}")
        if not first:
            print("  no violations")
        for inv, tr in sorted(first.items()):
            print(f"  {inv}\n     shortest trace: {list(tr)}")
