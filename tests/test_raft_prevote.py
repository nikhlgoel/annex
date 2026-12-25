"""A node that was cut off must not disrupt a healthy term: pre-vote, leader stickiness and the leader's quorum check."""

from __future__ import annotations

import random

import pytest

from annex.cluster import ClusterSimulator, RaftNode, Role
from annex.cluster.raft import (
    AppendEntries,
    AppendEntriesReply,
    InstallSnapshot,
    InstallSnapshotReply,
    LogEntry,
    Message,
    RequestVote,
    RequestVoteReply,
)

NOOP = {"op": "noop"}


def cluster(n=5, seed=42, **kw):
    ids = [f"n{i}" for i in range(1, n + 1)]
    nodes = [RaftNode(i, ids, seed=7 * k + seed) for k, i in enumerate(ids)]
    return nodes, ClusterSimulator(nodes, seed=seed, **kw)


def settled(n=5, seed=42, **kw):
    nodes, sim = cluster(n, seed, **kw)
    leader = sim.wait_for_leader()
    sim.run(300)
    return nodes, sim, leader


# ------------------------------------------------------------------ the healthy term survives
@pytest.mark.parametrize("n", [3, 5])
def test_a_partitioned_node_that_returns_does_not_disturb_the_leader(n):
    nodes, sim, leader = settled(n)
    lost = next(x for x in nodes if x is not leader)
    term = leader.current_term
    sim.partition({lost.id}, {x.id for x in nodes} - {lost.id})
    sim.run(5000)
    assert lost.current_term == term, "the term climbed while the node was cut off"
    leader.propose(NOOP)
    sim.heal()
    sim.run(3000)
    assert leader.role is Role.LEADER and leader.current_term == term
    assert lost.leader_id == leader.id and lost.commit_index == leader.commit_index == 1


@pytest.mark.parametrize("deaf", [True, False], ids=["hears nobody", "misses only the leader"])
def test_a_node_that_can_send_but_not_hear_the_leader_does_not_disturb_it(deaf):
    """Its requests reach everybody all the time, so nothing has to heal for it to do harm."""
    nodes, sim, leader = settled()
    odd = next(x for x in nodes if x is not leader)
    term = leader.current_term
    for x in nodes if deaf else [leader]:
        sim.cut(x.id, odd.id)
    sim.run(5000)
    assert sim.leaders() == [leader] and {x.current_term for x in nodes} == {term}


@pytest.mark.parametrize("seed", range(6))
def test_random_isolations_of_one_follower_at_a_time_never_change_the_term(seed):
    rng = random.Random(seed)
    nodes, sim, leader = settled(rng.choice([3, 5]), seed=100 + seed)
    term = leader.current_term
    for _ in range(12):
        lost = rng.choice([x for x in nodes if x is not leader])
        others = [x for x in nodes if x is not lost]
        kind = rng.randrange(3)
        for x in others:
            if kind != 0:
                sim.cut(x.id, lost.id)
            if kind != 1:
                sim.cut(lost.id, x.id)
        leader.propose(NOOP)
        sim.run(rng.randint(50, 900))
        sim.heal()
        sim.run(rng.randint(1, 400))
        assert sim.leaders() == [leader] and {x.current_term for x in nodes} == {term}
    sim.run(500)
    assert {x.commit_index for x in nodes} == {12}


# ------------------------------------------------------------------ and an unhealthy one is still replaced
def test_a_dead_leader_is_replaced():
    nodes, sim, leader = settled()
    sim.partition({leader.id}, {x.id for x in nodes} - {leader.id})
    sim.run(2000)
    new = [x for x in sim.leaders() if x is not leader]
    assert len(new) == 1 and new[0].current_term > leader.current_term


def test_a_leader_without_a_quorum_steps_down_and_keeps_its_vote():
    nodes, sim, leader = settled()
    term, vote = leader.current_term, leader.voted_for
    keep = next(x for x in nodes if x is not leader)
    sim.partition({leader.id, keep.id}, {x.id for x in nodes} - {leader.id, keep.id})
    sim.run(1500)
    assert leader.role is not Role.LEADER and leader.propose(NOOP) is None
    # the vote it won that term with is not free to be cast again
    assert leader.current_term == term and leader.voted_for == vote == leader.id


def test_a_leader_only_one_node_can_hear_does_not_hold_the_cluster():
    """The hub hears a leader that reaches nobody else, and the others reach only the hub. If the hub kept refusing for
    that leader's sake there would never be another, and nothing could be committed."""
    nodes, sim, leader = settled()
    hub, *rest = [x for x in nodes if x is not leader]
    for a in [leader, *rest]:
        for b in [leader, *rest]:
            if a is not b:
                sim.cut(a.id, b.id)
    sim.run(4000)
    assert sim.leader() is hub
    hub.propose(NOOP)
    sim.run(500)
    assert hub.commit_index == 1


def test_a_stalled_driver_is_not_a_silent_cluster():
    """A send blocked on a dead peer holds the driver for longer than an election timeout; the live peer did answer."""
    leader = RaftNode("l", ["l", "f", "dead"], election_timeout=(150, 300), seed=1)
    leader.role, leader.current_term, leader.voted_for = Role.LEADER, 1, "l"
    leader._become_leader(0)
    now = 0
    for _ in range(20):
        now += 1000
        for m in leader.tick(now):
            if m.dst == "f":
                leader.handle(Message("f", "l", AppendEntriesReply(1, True, "f", 0)), now)
    assert leader.role is Role.LEADER


# ------------------------------------------------------------------ single messages
def follower(now=1000):
    n = RaftNode("f", ["f", "l", "g"], election_timeout=(150, 300))
    n.handle(Message("l", "f", AppendEntries(3, "l", 0, 0, (LogEntry(3, 1, NOOP),), 0)), now)
    return n


def pre_vote(n, now, term=4, last_index=1, last_term=3, round=1):
    from annex.cluster import PreVote

    (m,) = n.handle(Message("g", "f", PreVote(term, "g", last_index, last_term, round)), now)
    return m.payload


def state(n):
    return (n.role, n.current_term, n.voted_for, n.leader_id, n._election_deadline, len(n.log))


def test_a_pre_vote_is_refused_while_a_leader_is_heard_and_granted_after():
    n = follower(now=1000)
    before = state(n)
    assert not pre_vote(n, 1149).vote_granted
    assert pre_vote(n, 1150).vote_granted
    assert state(n) == before, "answering a pre-vote changes nothing"


def test_a_replica_that_catches_up_by_snapshot_hears_a_leader_too():
    n = RaftNode("f", ["f", "l", "g"], election_timeout=(150, 300))
    n.handle(Message("l", "f", InstallSnapshot(3, "l", 1, 3, ("f", "g", "l"), None)), 1000)
    assert not pre_vote(n, 1149).vote_granted
    assert pre_vote(n, 1150).vote_granted


def test_the_only_electable_node_learns_the_term_it_has_to_pass():
    """One of three is down. ``a`` has the longer log and an old term, ``b`` the later term: only ``a`` can win, and only
    once a refusal has told it which term to stand after."""
    a, b, c = nodes = [RaftNode(i, ["a", "b", "c"], seed=k) for k, i in enumerate("abc")]
    a.current_term, a.log = 2, [LogEntry(1, 1, NOOP), LogEntry(2, 2, NOOP)]
    b.current_term, b.log = 9, [LogEntry(1, 1, NOOP)]
    sim = ClusterSimulator(nodes, seed=1)
    sim.partition({"a", "b"}, {"c"})
    sim.run(5000)
    assert sim.leaders() == [a] and a.current_term == b.current_term == 10


def test_a_pre_vote_is_refused_to_a_stale_log_or_an_old_term():
    n = follower(now=0)
    assert not pre_vote(n, 5000, last_index=0, last_term=0).vote_granted
    old = pre_vote(n, 5000, term=3)
    assert (
        not old.vote_granted and old.term == 3
    )  # the voter's term, for the sender to catch up with


def test_a_vote_request_of_a_later_term_does_not_depose_a_leader_that_is_heard():
    """What a member still running without pre-vote (or lying) sends."""
    n = follower(now=1000)
    (m,) = n.handle(Message("g", "f", RequestVote(99, "g", 1, 3)), 1100)
    assert not m.payload.vote_granted and n.current_term == 3 and n.leader_id == "l"
    (m,) = n.handle(Message("g", "f", RequestVote(99, "g", 1, 3)), 1200)
    assert m.payload.vote_granted and n.current_term == 99


def test_a_vote_request_does_not_depose_the_leader_itself():
    nodes, sim, leader = settled(3)
    other = next(x for x in nodes if x is not leader)
    term = leader.current_term
    leader.handle(Message(other.id, leader.id, RequestVote(term + 5, other.id, 9, term)), sim.time)
    assert leader.role is Role.LEADER and leader.current_term == term


def test_a_late_yes_to_an_earlier_round_does_not_start_an_election():
    from annex.cluster import PreVote, PreVoteReply

    n = RaftNode("a", ["a", "b", "c"], election_timeout=(150, 300))
    first = n.tick(1000)
    assert {type(m.payload) for m in first} == {PreVote} and n.role is Role.PRE_CANDIDATE
    second = n.tick(2000)
    old, new = first[0].payload.round, second[0].payload.round
    assert n.handle(Message("b", "a", PreVoteReply(0, True, "b", old)), 2001) == []
    assert n.current_term == 0
    out = n.handle(Message("b", "a", PreVoteReply(0, True, "b", new)), 2002)
    assert n.current_term == 1 and {type(m.payload) for m in out} == {RequestVote}


def test_a_pre_vote_cannot_be_asked_or_answered_in_another_nodes_name():
    from annex.cluster import PreVote, PreVoteReply

    n = RaftNode("a", ["a", "b", "c", "d", "e"])
    assert n.handle(Message("b", "a", PreVote(1, "c", 0, 0, 1)), 0) == []
    assert n.handle(Message("x", "a", PreVote(1, "x", 0, 0, 1)), 0) == []
    r = n.tick(1000)[0].payload.round
    n.handle(Message("b", "a", PreVoteReply(0, True, "b", r)), 1001)
    n.handle(Message("b", "a", PreVoteReply(0, True, "c", r)), 1001)
    assert n.role is Role.PRE_CANDIDATE


def test_pre_votes_travel_over_the_wire_codec():
    from annex.cluster import PreVote, PreVoteReply, decode_message, encode_message
    from annex.errors import ClusterError

    for payload in (PreVote(4, "g", 1, 3, 7), PreVoteReply(3, True, "f", 7)):
        assert decode_message(encode_message(Message("g", "f", payload))).payload == payload
    bad = encode_message(Message("g", "f", PreVote(4, "g", 1, 3, 7)))
    for field, value in [("round", "7"), ("round", -1), ("term", True), ("candidate_id", 3)]:
        with pytest.raises(ClusterError):
            decode_message({**bad, "payload": {**bad["payload"], field: value}})


# ------------------------------------------------------------------ one vote a term, one leadership a reply
def test_a_candidate_that_meets_the_winner_keeps_the_vote_it_cast():
    n = RaftNode("c", ["a", "b", "c", "d", "e"])
    n.current_term, n.role, n.voted_for = 4, Role.CANDIDATE, "c"
    n.handle(Message("a", "c", AppendEntries(4, "a", 0, 0, (), 0)), 0)
    assert n.role is Role.FOLLOWER
    (m,) = n.handle(Message("b", "c", RequestVote(4, "b", 0, 0)), 10_000)
    assert m.payload == RequestVoteReply(4, False, "c"), "a second vote in term 4"


def test_a_reply_to_an_earlier_leadership_does_not_commit_an_entry():
    """In term 3 f held entry 2; another leader replaced it in term 4, and the late reply arrives in term 5."""
    n = RaftNode("l", ["l", "f", "g"])
    n.current_term = 5
    n.log = [LogEntry(3, 1, NOOP), LogEntry(5, 2, NOOP)]
    n._become_leader(0)
    n.handle(Message("f", "l", AppendEntriesReply(3, True, "f", 2)), 1)
    assert n.commit_index == 0 and n.match_index["f"] == 0
    n.handle(Message("f", "l", InstallSnapshotReply(3, "f", 2)), 2)
    assert n.commit_index == 0 and n.match_index["f"] == 0
    n.handle(Message("f", "l", AppendEntriesReply(5, True, "f", 2)), 3)
    assert n.commit_index == 2


def test_a_snapshot_of_what_is_already_committed_is_not_sent_for_ever():
    f = RaftNode("f", ["f", "l", "g"])
    f.current_term = 1
    f.log = [LogEntry(1, i, NOOP) for i in range(1, 6)]
    f.commit_index = 5
    f._apply_committed()
    snap = InstallSnapshot(1, "l", 4, 1, ("f", "g", "l"), None)
    (m,) = f.handle(Message("l", "f", snap), 1)
    assert m.payload.match_index == 4, "the leader would take f for empty and send it again"
    assert f.snapshot_index == 0 and f.commit_index == 5


def test_a_follower_that_compacted_more_than_its_leader_still_follows():
    def replica(i, compacted):
        n = RaftNode(i, ["f", "l", "g"])
        n.current_term = 2
        n.log = [LogEntry(2, k, NOOP) for k in range(1, 6)]
        n.commit_index = 4
        n._apply_committed()
        n.compact(compacted)
        return n

    leader, f = replica("l", 3), replica("f", 4)
    leader._become_leader(0)
    leader.next_index["f"] = 4  # it backed off to an entry f no longer has
    del f.log[:]
    out = leader._append_to("f")
    for _ in range(4):
        assert not any(isinstance(m.payload, InstallSnapshot) for m in out), "f holds more already"
        out = [r for m in out for r in f.handle(m, 1)]
        out = [r for m in out for r in leader.handle(m, 1)]
    assert out == [] and leader.match_index["f"] == 5 and f.last_index == 5
