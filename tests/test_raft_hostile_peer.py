"""A peer that holds the cluster key but lies: well-formed messages that break the protocol's own assumptions must not
corrupt a replica's log, roll its state back, or let a stranger lead."""

from __future__ import annotations

import pytest

from annex.cluster.raft import (
    AppendEntries,
    AppendEntriesReply,
    InstallSnapshot,
    LogEntry,
    Message,
    RaftNode,
    RequestVote,
    Role,
)


def healthy() -> RaftNode:
    n = RaftNode("f", ["f", "l", "g"])
    n.current_term = 3
    n.log = [LogEntry(1, 1, "a"), LogEntry(2, 2, "b"), LogEntry(3, 3, "c")]
    n.commit_index = 2
    n._apply_committed()
    return n


def well_formed(n: RaftNode) -> bool:
    positions = all(e.index == n.snapshot_index + i + 1 for i, e in enumerate(n.log))
    terms = [e.term for e in n.log]
    return positions and terms == sorted(terms) and n.commit_index <= n.last_index


BAD_APPENDS = {
    "a gap in the indexes": AppendEntries(3, "l", 3, 3, (LogEntry(3, 9, "x"),), 3),
    "entries out of order": AppendEntries(
        3, "l", 3, 3, (LogEntry(3, 5, "x"), LogEntry(3, 4, "y")), 3
    ),
    "decreasing terms": AppendEntries(4, "l", 3, 3, (LogEntry(4, 4, "x"), LogEntry(2, 5, "y")), 3),
    "a term below the previous entry's": AppendEntries(4, "l", 3, 3, (LogEntry(1, 4, "x"),), 3),
    "an entry from a term the message is not in": AppendEntries(
        3, "l", 3, 3, (LogEntry(9, 4, "x"),), 3
    ),
    "a repeated index": AppendEntries(3, "l", 3, 3, (LogEntry(3, 4, "x"), LogEntry(3, 4, "y")), 3),
    "a negative prev index": AppendEntries(3, "l", -1, 0, (), 0),
}


@pytest.mark.parametrize("name", list(BAD_APPENDS))
def test_a_malformed_append_changes_nothing(name):
    n = healthy()
    before = (
        [(e.term, e.index, e.command) for e in n.log],
        n.commit_index,
        n.current_term,
        n.leader_id,
    )
    n.handle(Message("l", "f", BAD_APPENDS[name]), 100)
    assert well_formed(n)
    assert (
        [(e.term, e.index, e.command) for e in n.log],
        n.commit_index,
        n.current_term,
        n.leader_id,
    ) == before


def test_a_node_outside_the_membership_cannot_lead_or_be_voted_for():
    n = healthy()
    n.handle(
        Message(
            "stranger", "f", AppendEntries(9, "stranger", 3, 3, (LogEntry(9, 4, "hijack"),), 4)
        ),
        100,
    )
    assert (
        [e.command for e in n.log] == ["a", "b", "c"]
        and n.current_term == 3
        and n.commit_index == 2
    )
    n.handle(Message("stranger", "f", RequestVote(9, "stranger", 3, 3)), 101)
    assert n.voted_for is None and n.current_term == 3


def test_a_peer_cannot_speak_for_another_node():
    n = healthy()
    n.handle(
        Message("g", "f", AppendEntries(9, "l", 3, 3, (LogEntry(9, 4, "x"),), 4)), 100
    )  # g claims to be the leader l
    assert [e.command for e in n.log] == ["a", "b", "c"]
    n.handle(Message("g", "f", RequestVote(9, "l", 3, 3)), 101)  # g asks for a vote as l
    assert n.voted_for is None


def test_a_reply_cannot_be_forged_for_another_follower():
    leader = RaftNode("l", ["l", "f", "g"])
    leader.current_term = 1
    leader.role = Role.LEADER
    leader.log = [LogEntry(1, 1, "a")]
    leader.next_index = {"f": 2, "g": 2}
    leader.match_index = {"f": 0, "g": 0}
    # g claims, in f's name, that f holds entry 1: with the leader that would be a quorum of 2 of 3
    leader.handle(Message("g", "l", AppendEntriesReply(1, True, "f", 1)), 5)
    assert leader.commit_index == 0 and leader.match_index["f"] == 0


def test_an_old_snapshot_cannot_roll_the_state_machine_back():
    restored = []
    n = RaftNode("f", ["f", "l", "g"], restore_fn=restored.append)
    n.current_term = 3
    n.log = [LogEntry(1, 1, "a"), LogEntry(2, 2, "b"), LogEntry(3, 3, "c")]
    n.commit_index = 3
    n._apply_committed()
    n.handle(
        Message("l", "f", InstallSnapshot(3, "l", 2, 2, ("f", "l", "g"), {"state": "as of 2"})), 100
    )
    assert restored == [] and n.commit_index == 3 and n.snapshot_index == 0, (
        "a snapshot older than what is committed was installed"
    )
