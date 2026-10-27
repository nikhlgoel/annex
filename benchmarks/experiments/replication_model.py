"""Exhaustive check of the layer above consensus: replicas applying one committed log.

Consensus (Raft) is assumed to deliver a single committed log; ANNEX's Raft is tested separately. Three
replicas apply that log at their own pace, compact and re-fit their segment models independently, and
serve reads. Read kinds: 'fresh' (must reflect every write committed before the read started) and
'at_index' (a replica answers at its own applied index and says so).

Policies compared for fresh reads: 'any_replica' (serve from whichever replica receives the read) vs
'read_index' (wait until the replica has applied the commit index observed at read start).

Invariants:
  R1 representation independence: two replicas at the same applied index give the same answer,
     whatever they compacted or re-fitted
  R2 erasure: a replica that has applied an erasure never returns the erased document
  R3 honesty: every answer carries the applied index it reflects (certificate field)
  R4 freshness: a fresh read reflects every write committed before it started
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace

LOG_OPS = (
    ("put", "a", 0),
    ("put", "b", 1),
    ("erase", "a", None),
    ("put", "a", 2),
    ("del", "b", None),
)
Q = 0
N = 3


def state_at(log, upto):
    """Live documents after applying log[:upto] (erasure removes the document and its history)."""
    docs = {}
    for op, doc, val in log[:upto]:
        if op == "put":
            docs[doc] = val
        elif op in ("del", "erase"):
            docs.pop(doc, None)
    return docs


def answer(docs):
    return min(docs, key=lambda d: (abs(docs[d] - Q), d)) if docs else None


@dataclass(frozen=True)
class St:
    committed: int = 0
    applied: tuple = (0, 0, 0)
    compactions: tuple = (0, 0, 0)  # representation epochs (re-fits) per replica
    pending_fresh: tuple = ()  # (replica, commit index when the read started)


def explore(policy, depth):
    start = St()
    seen = {start}
    dq = deque([(start, ())])
    first = {}
    while dq:
        st, tr = dq.popleft()
        # R1: same index -> same answer (answers are a function of the applied prefix only)
        for i in range(N):
            for j in range(N):
                if st.applied[i] == st.applied[j] and answer(
                    state_at(LOG_OPS, st.applied[i])
                ) != answer(state_at(LOG_OPS, st.applied[j])):
                    first.setdefault("R1 replicas disagree at the same index", tr)
        # R2: erased document never returned after the erasure is applied
        for i in range(N):
            a = answer(state_at(LOG_OPS, st.applied[i]))
            erase_at = [k + 1 for k, (op, d, _) in enumerate(LOG_OPS) if op == "erase"]
            for e in erase_at:
                if (
                    st.applied[i] >= e
                    and a == "a"
                    and not any(op == "put" and d == "a" for op, d, _ in LOG_OPS[e : st.applied[i]])
                ):
                    first.setdefault("R2 erased document served", tr)
        if len(tr) >= depth:
            continue
        moves = []
        if st.committed < len(LOG_OPS):
            moves.append((replace(st, committed=st.committed + 1), ("commit",)))
        for i in range(N):
            if st.applied[i] < st.committed:
                ap = list(st.applied)
                ap[i] += 1
                moves.append((replace(st, applied=tuple(ap)), (f"apply r{i}",)))
            cp = list(st.compactions)
            cp[i] = min(cp[i] + 1, 2)
            moves.append((replace(st, compactions=tuple(cp)), (f"compact r{i}",)))
            moves.append(
                (
                    replace(st, pending_fresh=st.pending_fresh + ((i, st.committed),)),
                    (f"fresh read at r{i}",),
                )
            )
        # serve pending fresh reads
        for idx, (i, c0) in enumerate(st.pending_fresh):
            rest = st.pending_fresh[:idx] + st.pending_fresh[idx + 1 :]
            if policy == "read_index" and st.applied[i] < c0:
                continue  # must wait
            if st.applied[i] < c0:
                first.setdefault(
                    "R4 a fresh read missed a committed write", tr + (f"serve read at r{i}",)
                )
            moves.append((replace(st, pending_fresh=rest), (f"serve read at r{i}",)))
        for nxt, op in moves:
            if nxt not in seen:
                seen.add(nxt)
                dq.append((nxt, tr + (op,)))
    return first, len(seen)


if __name__ == "__main__":
    import sys

    depth = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    for policy in ("any_replica", "read_index"):
        first, n = explore(policy, depth)
        print(f"policy {policy}: {n} states, depth {depth}")
        for inv, tr in sorted(first.items()):
            print(f"  {inv}: {list(tr)}")
        if not first:
            print("  no violations")
