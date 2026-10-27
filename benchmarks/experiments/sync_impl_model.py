"""Refinement check: does a compact edge-sync implementation match the causal spec in sync_model.py?

sync_model.py defines what live memory must be as a function of the full event history. A real device
cannot keep that history (it would keep every erased payload forever), so it stores a compact state:

  entries  live upserts {dot: (value, causal context)}
  cc       causal context: the dots it has seen
  tombs    erase tombstones (dot, context) - no payload, needed to kill concurrent upserts that arrive later
  gcwm     dots of tombstones it has garbage-collected

Replicas exchange whole states through a network that can delay, reorder and duplicate them (a phone that
sends a snapshot and then goes offline for a week). Merge is the observed-remove join plus tombstones.

Checked on every reachable state, for each tombstone policy:
  REF  refinement: a replica's live entries equal the spec's live set over the events it has seen
  CON  convergence: replicas that have seen the same events hold the same live entries
  RET  retention: no replica stores the payload of an upsert that an erasure it knows applies to

Tombstone policies:
  no_tomb        erase drops live entries and keeps nothing (plain physical delete)
  never          keep every tombstone forever (correct, metadata grows without bound)
  stable         drop a tombstone once every replica has seen the erase
  stable_reject  as stable, and refuse incoming states that predate a collected tombstone
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from sync_model import Ev, live

REPLICAS = (0, 1)
NET_MAX = 2
EVENTS_MAX = 3


@dataclass(frozen=True)
class Rep:
    entries: frozenset = frozenset()  # (dot, value, ctx)
    cc: frozenset = frozenset()
    tombs: frozenset = frozenset()  # (dot, ctx)
    gcwm: frozenset = frozenset()


def apply_tombs(entries, tombs):
    return frozenset(x for x in entries if all(td in x[2] for td, _ in tombs))


def join(a: Rep, b: Rep, policy) -> Rep | None:
    if policy == "stable_reject" and not a.gcwm <= b.cc:
        return None  # stale state: it predates an erasure this replica no longer remembers
    a_dots = {x[0] for x in a.entries}
    b_dots = {x[0] for x in b.entries}
    keep = {x for x in a.entries if x[0] in b_dots or x[0] not in b.cc}
    keep |= {x for x in b.entries if x[0] not in a.cc and x[0] not in a_dots}
    tombs = a.tombs | frozenset(t for t in b.tombs if t[0] not in a.gcwm)
    return Rep(apply_tombs(frozenset(keep), tombs), a.cc | b.cc, tombs, a.gcwm | b.gcwm)


def local(r: Rep, kind, value, dot, policy) -> Rep:
    cc = r.cc | {dot}
    if kind == "upsert":
        return Rep(frozenset({(dot, value, r.cc)}), cc, r.tombs, r.gcwm)
    if kind == "delete":
        return Rep(frozenset(), cc, r.tombs, r.gcwm)
    tombs = r.tombs if policy == "no_tomb" else r.tombs | {(dot, r.cc)}
    return Rep(frozenset(), cc, tombs, r.gcwm)


def check(reps, events, first, tr):
    by_dot = {e.dot: e for e in events}
    spec = []
    for r in reps:
        seen = frozenset(by_dot[d] for d in r.cc)
        want = {e.dot for e in live(seen, "causal")}
        have = {x[0] for x in r.entries}
        spec.append(want)
        if want != have:
            first.setdefault("REF live entries differ from the spec", tr)
        for e in seen:
            if e.kind == "erase":
                for _dot, _, ctx in r.entries:
                    if e.dot not in ctx:
                        first.setdefault("RET payload of an erased upsert stored", tr)
    for a in range(len(reps)):
        for b in range(a + 1, len(reps)):
            if reps[a].cc == reps[b].cc and reps[a].entries != reps[b].entries:
                first.setdefault("CON same events, different memory", tr)


def explore(policy, depth):
    start = (
        tuple(Rep() for _ in REPLICAS),
        (),
        frozenset(),
        tuple(0 for _ in REPLICAS),
    )  # replicas, network, events, counters
    seen = {start}
    dq = deque([(start, ())])
    first: dict = {}
    max_tombs = 0
    while dq:
        (reps, net, events, cnt), tr = dq.popleft()
        check(reps, events, first, tr)
        max_tombs = max(max_tombs, *(len(r.tombs) for r in reps))
        if len(tr) >= depth:
            continue
        moves = []
        if len(events) < EVENTS_MAX:
            for i in REPLICAS:
                for kind, val in (("upsert", 1), ("delete", 0), ("erase", 0)):
                    c = list(cnt)
                    c[i] += 1
                    dot = (i, c[i])
                    ev = Ev(dot, kind, val, reps[i].cc)
                    rs = list(reps)
                    rs[i] = local(reps[i], kind, val, dot, policy)
                    moves.append(((tuple(rs), net, events | {ev}, tuple(c)), (f"r{i} {kind}",)))
        for i in REPLICAS:
            if len(net) < NET_MAX:
                moves.append(
                    ((reps, net + ((i, reps[i]),), events, cnt), (f"r{i} sends its state",))
                )
            for k, (src, msg) in enumerate(net):
                if src == i:
                    continue
                rs = list(reps)
                merged = join(reps[i], msg, policy)
                if merged is not None:
                    rs[i] = merged
                rest = net[:k] + net[k + 1 :]
                verb = "accepts" if merged is not None else "rejects"
                moves.append(
                    ((tuple(rs), rest, events, cnt), (f"r{i} {verb} r{src}'s state #{k}",))
                )
            if policy in ("stable", "stable_reject"):
                for t in reps[i].tombs:
                    if all(t[0] in r.cc for r in reps):
                        rs = list(reps)
                        r = reps[i]
                        rs[i] = Rep(r.entries, r.cc, r.tombs - {t}, r.gcwm | {t[0]})
                        moves.append(
                            ((tuple(rs), net, events, cnt), (f"r{i} collects tombstone {t[0]}",))
                        )
        for st, op in moves:
            if st not in seen:
                seen.add(st)
                dq.append((st, tr + op))
    return first, len(seen), max_tombs


if __name__ == "__main__":
    import sys

    depth = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    if len(sys.argv) > 2:  # number of replicas, e.g. 3 for phone -> server -> laptop relays
        REPLICAS = tuple(range(int(sys.argv[2])))
    if len(sys.argv) > 3:  # bound on events, to reach deeper interleavings with more replicas
        EVENTS_MAX = int(sys.argv[3])
    for policy in ("no_tomb", "never", "stable", "stable_reject"):
        first, n, mt = explore(policy, depth)
        print(f"\npolicy {policy}: {n} states, depth {depth}, max tombstones held {mt}")
        if not first:
            print("  no violations")
        for inv, tr in sorted(first.items()):
            print(f"  {inv}\n     shortest trace: {list(tr)}")
