"""A peer that holds the cluster key but lies: well-formed messages that break the protocol's own assumptions must not
corrupt a replica's log, roll its state back, or let a stranger lead."""

from __future__ import annotations

import random

import pytest

from annex.cluster.raft import (
    AppendEntries,
    AppendEntriesReply,
    InstallSnapshot,
    InstallSnapshotReply,
    LogEntry,
    Message,
    RaftNode,
    RequestVote,
    RequestVoteReply,
    Role,
)
from annex.cluster.simulator import ClusterSimulator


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


def test_an_append_after_an_entry_that_is_not_there_is_refused_whatever_term_it_names():
    n = healthy()
    (m,) = n.handle(Message("l", "f", AppendEntries(3, "l", 7, 0, (LogEntry(3, 8, "x"),), 8)), 100)
    assert not m.payload.success and well_formed(n) and n.commit_index == 2


@pytest.mark.parametrize("prev", [(0, 0), (1, 1)])
def test_a_committed_entry_cannot_be_rewritten(prev):
    n = healthy()
    index = prev[0] + 1
    n.handle(
        Message("l", "f", AppendEntries(4, "l", *prev, (LogEntry(4, index, "x"),), index)), 100
    )
    assert well_formed(n) and [e.command for e in n.log] == ["a", "b", "c"] and n.commit_index == 2


@pytest.mark.parametrize("lie", ["snapshot", "append"])
@pytest.mark.parametrize("victim", ["a follower", "the leader"])
def test_nobody_else_leads_the_term_of_a_leader_that_is_known(victim, lie):
    """A term has one leader. A member that speaks as a second one could replace committed state by a snapshot."""
    restored = []
    n = RaftNode("f", ["f", "l", "g"], restore_fn=restored.append)
    n.current_term = 3
    if victim == "the leader":
        n._become_leader(90)
        n.propose({"op": "noop"})
    else:
        n.handle(Message("l", "f", AppendEntries(3, "l", 0, 0, (LogEntry(3, 1, "a"),), 1)), 100)
    before = (n.role, n.leader_id, list(n.log), n.commit_index, n.snapshot_index, n._leader_heard)
    payload = {
        "snapshot": InstallSnapshot(3, "g", 9, 3, ("f", "g", "l"), "planted"),
        "append": AppendEntries(3, "g", 1, 3, (LogEntry(3, 2, "planted"),), 2),
    }[lie]
    assert n.handle(Message("g", "f", payload), 110) == []
    after = (n.role, n.leader_id, list(n.log), n.commit_index, n.snapshot_index, n._leader_heard)
    assert after == before and restored == []


def test_a_lie_that_comes_before_the_leader_does_not_shut_it_out_for_the_term():
    n = RaftNode("f", ["f", "l", "g"], election_timeout=(150, 300))
    n.current_term = 3
    real = Message("l", "f", AppendEntries(3, "l", 0, 0, (LogEntry(3, 1, "a"),), 1))
    n.handle(Message("g", "f", AppendEntries(3, "g", 0, 0, (), 0)), 100)
    assert n.handle(real, 110) == [] and n.commit_index == 0
    n.tick(401)
    n.handle(real, 402)
    assert n.leader_id == "l" and n.current_term == 3 and n.commit_index == 1


def test_a_snapshot_in_the_name_of_another_node_is_dropped():
    restored = []
    n = RaftNode("f", ["f", "l", "g"], restore_fn=restored.append)
    n.current_term = 3
    n.handle(Message("g", "f", InstallSnapshot(4, "l", 9, 4, ("f", "g", "l"), "planted")), 100)
    assert restored == [] and n.current_term == 3 and n.leader_id is None


class Liar(RaftNode):
    """A member with a valid key that sends whatever passes the wire checks, always in its own name. ``ahead`` is how far past
    the terms it has seen it goes."""

    ahead = 3

    def __init__(self, *args, kinds, rng, **kw):
        super().__init__(*args, **kw)
        self.kinds, self.rng, self.seen = kinds, rng, 0

    def handle(self, msg, now):
        self.seen = max(self.seen, msg.payload.term)
        return []

    def tick(self, now):
        return [self.lie(p) for p in self.peers if self.rng.random() < 0.1]

    def lie(self, dst):
        from annex.cluster.raft import PreVote, PreVoteReply

        r = self.rng
        term = max(0, self.seen + r.randint(-2, self.ahead))
        a, b, yes = r.randint(0, 6), r.randint(0, term), r.random() < 0.5
        entries = tuple(
            LogEntry(b, a + k, {"op": "noop", "n": -r.randint(1, 9)})
            for k in range(1, r.randint(1, 4))
        )
        payload = {
            "ask": lambda: PreVote(term, self.id, a + 50, term, r.randint(0, 3)),
            "answer": lambda: PreVoteReply(term, yes, self.id, r.randint(0, 9)),
            "vote": lambda: RequestVote(term, self.id, a + 50, term),
            "voted": lambda: RequestVoteReply(term, yes, self.id),
            "append": lambda: AppendEntries(term, self.id, a, b, entries, r.randint(0, 9)),
            "appended": lambda: AppendEntriesReply(term, yes, self.id, a, r.randint(0, 9)),
            "installed": lambda: InstallSnapshotReply(term, self.id, a),
            "snapshot": lambda: InstallSnapshot(term, self.id, a + 50, b, tuple(self.members), []),
        }[r.choice(self.kinds)]()
        return Message(self.id, dst, payload)


VOTES = ["ask", "answer", "vote", "voted"]
REPLIES = ["appended", "installed"]


def with_a_liar(seed, kinds):
    ids = ["n1", "n2", "n3", "n4", "n5"]
    rng = random.Random(seed)
    honest = [RaftNode(i, ids, seed=rng.randrange(10**6)) for i in ids[:4]]
    liar = Liar("n5", ids, seed=1, kinds=[], rng=rng)
    liar.tick = lambda now: []  # quiet until the cluster is up
    sim = ClusterSimulator([*honest, liar], seed=seed)
    leader = sim.wait_for_leader()
    sim.run(300)
    liar.kinds = kinds
    del liar.tick
    return honest, sim, leader


@pytest.mark.parametrize("seed", range(5))
def test_vote_traffic_of_a_lying_member_does_not_disturb_a_healthy_leader(seed):
    honest, sim, leader = with_a_liar(seed, VOTES)
    term = leader.current_term
    for i in range(10):
        leader.propose({"op": "noop", "n": i})
        sim.run(200)
        assert leader.role is Role.LEADER and {n.current_term for n in honest} == {term}
    assert {n.commit_index for n in honest} == {10}


@pytest.mark.parametrize("seed", range(5))
def test_a_lying_member_cannot_lead_next_to_the_leader(seed):
    """Every kind of lie, a snapshot included, as long as it does not claim a term nobody has seen."""
    honest, sim, leader = with_a_liar(200 + seed, [*VOTES, *REPLIES, "append", "snapshot"])
    sim.nodes["n5"].ahead = 0
    term = leader.current_term
    for i in range(10):
        leader.propose({"op": "noop", "n": i})
        sim.run(200)
        assert leader.role is Role.LEADER and {n.current_term for n in honest} == {term}
        for n in honest:
            assert n.snapshot_index == 0
            assert [e.command["n"] for e in n.log] == list(range(len(n.log)))
    assert {n.commit_index for n in honest} == {10}


@pytest.mark.parametrize("seed", range(8))
def test_no_lie_makes_an_honest_replica_break_its_own_log(seed):
    """Agreement between replicas is not promised with a member that lies as a leader; that no replica takes back what
    it committed, votes twice in a term or ends up with a log it could not explain, is. Snapshots are left out: one sent in
    a later term does replace what a replica committed, since nothing in it can be compared with what it replaces."""
    honest, sim, _ = with_a_liar(100 + seed, [*VOTES, *REPLIES, "append"])
    kept: dict = {n.id: (0, []) for n in honest}
    votes: dict = {}
    for t in range(2500):
        sim.step()
        if t % 50 == 0:
            for n in honest:
                n.propose({"op": "noop", "n": t})
        for n in honest:
            term, committed = kept[n.id]
            now = [(e.term, e.command["n"]) for e in n.log[: n.commit_index]]
            assert well_formed(n) and n.current_term >= term
            assert now[: len(committed)] == committed, "a committed entry was taken back"
            assert [c["n"] for c in n.applied_commands] == [c for _, c in now]
            kept[n.id] = (n.current_term, now)
            if n.voted_for is not None:
                assert votes.setdefault((n.id, n.current_term), n.voted_for) == n.voted_for
