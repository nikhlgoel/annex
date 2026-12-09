# ruff: noqa
"""A peer that is authenticated but lies: well-formed Raft messages that break the protocol's own assumptions."""
import random
from annex.cluster.raft import (AppendEntries, AppendEntriesReply, InstallSnapshot, LogEntry, Message, RaftNode, RequestVote, RequestVoteReply, Role)

def healthy():
    n = RaftNode("f", ["f", "l", "g"])
    n.current_term = 3
    n.log = [LogEntry(1, 1, "a"), LogEntry(2, 2, "b"), LogEntry(3, 3, "c")]
    n.commit_index = 2; n.last_applied = 0; n._apply_committed()
    return n

def invariants(n):
    out = []
    for i, e in enumerate(n.log):
        if e.index != n.snapshot_index + i + 1: out.append(f"log position {i} holds index {e.index}")
    terms = [e.term for e in n.log]
    if terms != sorted(terms): out.append(f"terms not monotone {terms}")
    if n.commit_index > n.last_index: out.append(f"commit {n.commit_index} beyond last {n.last_index}")
    if n.last_applied > n.commit_index: out.append("applied beyond commit")
    if n.log and n.log[0].term < n.snapshot_term: out.append("log older than snapshot")
    return out

def send(n, payload, src="l", now=100):
    try:
        return n.handle(Message(src, n.id, payload), now)
    except Exception as e:  # noqa
        return f"RAISED {type(e).__name__}: {e}"

cases = {
 "entry with a gap in its index": AppendEntries(3, "l", 3, 3, (LogEntry(3, 9, "gap"),), 3),
 "entries out of order": AppendEntries(3, "l", 3, 3, (LogEntry(3, 5, "x"), LogEntry(3, 4, "y")), 3),
 "entries with decreasing terms": AppendEntries(4, "l", 3, 3, (LogEntry(4, 4, "x"), LogEntry(2, 5, "y")), 3),
 "entry term below the previous entry's": AppendEntries(4, "l", 3, 3, (LogEntry(1, 4, "old"),), 3),
 "entry term above the message term": AppendEntries(3, "l", 3, 3, (LogEntry(9, 4, "future"),), 3),
 "duplicate index inside one message": AppendEntries(3, "l", 3, 3, (LogEntry(3, 4, "x"), LogEntry(3, 4, "x2")), 3),
 "leader_commit far beyond": AppendEntries(3, "l", 3, 3, (), 10**12),
 "negative prev index": AppendEntries(3, "l", -1, 0, (), 0),
 "prev beyond log": AppendEntries(3, "l", 50, 3, (LogEntry(3, 51, "z"),), 0),
 "append that rewrites a committed entry": AppendEntries(4, "l", 1, 1, (LogEntry(4, 2, "REWRITE"),), 2),
 "snapshot older than the commit": InstallSnapshot(4, "l", 1, 1, ("f", "l", "g"), {"state": "old"}, ) if False else None,
}
bad = []
for name, payload in cases.items():
    if payload is None: continue
    n = healthy(); before_applied = list(n.applied_commands); before_commit = n.commit_index
    r = send(n, payload)
    prob = invariants(n)
    if n.commit_index < before_commit: prob.append("commit index went backwards")
    if n.applied_commands[: len(before_applied)] != before_applied: prob.append("an applied command changed")
    if isinstance(r, str): prob.append(r)
    print(f"{name:45s} -> {'OK' if not prob else prob}")
    if prob: bad.append(name)
print()
# non-member sources
n = healthy(); r = send(n, AppendEntries(9, "stranger", 3, 3, (LogEntry(9, 4, "hijack"),), 4), src="stranger")
print("a node outside the membership leads:", "accepted: term", n.current_term, "leader", n.leader_id, "log", [e.command for e in n.log], "commit", n.commit_index)
n = healthy(); send(n, RequestVote(9, "stranger", 3, 3), src="stranger"); print("vote granted to a non-member:", n.voted_for, "term", n.current_term)
# snapshots
import inspect
sig = inspect.signature(InstallSnapshot); print("InstallSnapshot fields:", list(sig.parameters))
print("problems:", bad)
