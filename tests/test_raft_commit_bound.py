"""A follower may commit only what the leader's message proved it holds: up to the last *new* entry of that message,
never up to the end of its own log, whose tail can be stale."""

from __future__ import annotations

from annex.cluster.raft import AppendEntries, LogEntry, Message, RaftNode


def test_a_follower_does_not_commit_a_stale_tail_it_was_not_sent():
    f = RaftNode("f", ["f", "l"])
    f.current_term = 2
    # the follower's log: entries 1 and 2 agree with the leader's, entry 3 is a leftover of term 2 that the leader never had
    f.log = [LogEntry(1, 1, "a"), LogEntry(2, 2, "b"), LogEntry(2, 3, "STALE")]
    # the leader (term 3) holds a, b, c3 and has committed all three; it sends only entry 2 (a batch of one)
    ae = AppendEntries(
        term=3,
        leader_id="l",
        prev_log_index=1,
        prev_log_term=1,
        entries=(LogEntry(2, 2, "b"),),
        leader_commit=3,
    )
    f.handle(Message("l", "f", ae), now=10)
    assert f.commit_index == 2, (
        "committed up to the leader's last entry in this message, not up to the follower's own tail"
    )
    assert "STALE" not in f.applied_commands
    # once the leader sends entry 3, the stale one is replaced and then committed
    ae2 = AppendEntries(
        term=3,
        leader_id="l",
        prev_log_index=2,
        prev_log_term=2,
        entries=(LogEntry(3, 3, "c"),),
        leader_commit=3,
    )
    f.handle(Message("l", "f", ae2), now=20)
    assert f.commit_index == 3 and f.applied_commands == ["a", "b", "c"]


def test_the_reply_reports_what_the_message_proved_not_the_length_of_the_log():
    f = RaftNode("f", ["f", "l"])
    f.current_term = 2
    f.log = [LogEntry(1, 1, "a"), LogEntry(2, 2, "b"), LogEntry(2, 3, "STALE")]
    ae = AppendEntries(
        term=3,
        leader_id="l",
        prev_log_index=1,
        prev_log_term=1,
        entries=(LogEntry(2, 2, "b"),),
        leader_commit=0,
    )
    (reply,) = f.handle(Message("l", "f", ae), now=10)
    assert reply.payload.success and reply.payload.match_index == 2, (
        "reported 3: the leader would count the stale entry as replicated"
    )


def test_a_late_reply_cannot_move_a_followers_match_backwards():
    leader = RaftNode("l", ["l", "f", "g"])
    leader.tick(1000)
    leader.current_term = 1
    from annex.cluster.raft import AppendEntriesReply, Role

    leader.role = Role.LEADER
    leader.log = [LogEntry(1, 1, "a"), LogEntry(1, 2, "b")]
    leader.next_index = {"f": 3, "g": 3}
    leader.match_index = {"f": 0, "g": 0}
    leader.handle(Message("f", "l", AppendEntriesReply(1, True, "f", 2)), now=5)
    leader.handle(
        Message("f", "l", AppendEntriesReply(1, True, "f", 1)), now=6
    )  # an older reply, delivered late
    assert leader.match_index["f"] == 2 and leader.next_index["f"] == 3
