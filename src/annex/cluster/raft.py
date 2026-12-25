"""Raft consensus - leader election, log replication and the commit rule.

The implementation follows the Raft paper (Ongaro & Ousterhout, 2014), figure 2,
and is intentionally *pure*: :meth:`RaftNode.tick` and :meth:`RaftNode.handle`
take the current logical time and an inbound message and return the list of
messages to send.  There is no I/O, no threading and no wall clock inside the
node, so a five-node cluster with a network partition is an ordinary unit test.

Safety properties implemented here
----------------------------------
* **Election safety** - a node grants at most one vote per term, and only to a
  candidate whose log is at least as up-to-date as its own.
* **Log matching** - ``AppendEntries`` carries ``(prev_index, prev_term)``; a
  follower rejects anything that would create a hole, and conflicting suffixes
  are truncated before appending.
* **Leader completeness** - a leader only advances ``commit_index`` to an entry
  *from its own term* that is replicated on a quorum, which is the subtle rule
  that prevents committed-entry loss after a leader change.

Keeping a healthy term (Ongaro's thesis, sections 4.2.3, 6.2 and 9.6)
---------------------------------------------------------------------
* **Pre-vote** - a node whose election timer runs out first asks whether it
  *would* win an election in the next term.  Asking changes nothing on either
  side; only a quorum of yeses makes it raise its term and stand.  A node that
  was cut off therefore comes back with the term it left with.
* **Leader stickiness** - a node that heard from a leader within the shortest
  election timeout refuses pre-votes and votes, and does not adopt the
  candidate's term.
* **Quorum check** - a leader that a quorum has not answered for the longest
  election timeout steps down.  Without it the two rules above could keep a
  leader that can send but commit nothing in place for good.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from enum import Enum
from typing import Any

NodeId = str


#: a log entry whose command is this shape changes cluster membership
CONFIG_KEY = "__members__"


def config_command(members: list[NodeId]) -> dict:
    """Build the replicated command that installs a new cluster membership."""
    return {CONFIG_KEY: sorted(members)}


def is_config(command: Any) -> bool:
    return isinstance(command, dict) and CONFIG_KEY in command


class Role(str, Enum):
    FOLLOWER = "follower"
    #: the election timer ran out and the node is asking whether it could win; its term is unchanged
    PRE_CANDIDATE = "pre-candidate"
    CANDIDATE = "candidate"
    LEADER = "leader"


@dataclass(frozen=True, slots=True)
class LogEntry:
    term: int
    index: int
    command: Any


@dataclass(frozen=True, slots=True)
class RequestVote:
    term: int
    candidate_id: NodeId
    last_log_index: int
    last_log_term: int


@dataclass(frozen=True, slots=True)
class RequestVoteReply:
    term: int
    vote_granted: bool
    voter: NodeId


@dataclass(frozen=True, slots=True)
class PreVote:
    """Would you vote for me?  ``term`` is the term the sender would stand in, not the one it is in."""

    term: int
    candidate_id: NodeId
    last_log_index: int
    last_log_term: int
    #: which of the sender's rounds this is, echoed in the reply: a late yes to an earlier round says nothing about now
    round: int


@dataclass(frozen=True, slots=True)
class PreVoteReply:
    #: the voter's own term, so a node that missed terms learns them without an election
    term: int
    vote_granted: bool
    voter: NodeId
    round: int


@dataclass(frozen=True, slots=True)
class AppendEntries:
    term: int
    leader_id: NodeId
    prev_log_index: int
    prev_log_term: int
    entries: tuple[LogEntry, ...]
    leader_commit: int


@dataclass(frozen=True, slots=True)
class AppendEntriesReply:
    term: int
    success: bool
    follower: NodeId
    match_index: int
    #: fast back-off hint so a lagging follower converges in O(1) round trips
    conflict_index: int = 0


@dataclass(frozen=True, slots=True)
class InstallSnapshot:
    """Ship a state-machine snapshot to a follower whose next entry we discarded."""

    term: int
    leader_id: NodeId
    last_included_index: int
    last_included_term: int
    members: tuple[NodeId, ...]
    data: Any


@dataclass(frozen=True, slots=True)
class InstallSnapshotReply:
    term: int
    follower: NodeId
    match_index: int


@dataclass(frozen=True, slots=True)
class Message:
    """An envelope on the wire."""

    src: NodeId
    dst: NodeId
    payload: Any


def _redact(command: Any, erased: set) -> Any:
    """The applied-command history keeps no payload or id of an erased document."""
    if not isinstance(command, dict):
        return command
    if command.get("op") == "erase":
        return {"op": "erase", "count": len(command.get("ids", ()))}
    if command.get("id") in erased:
        return {"op": "redacted"}
    return command


def _strip(command: Any) -> Any:
    """History entry with any document payload or id removed."""
    if isinstance(command, dict) and command.get("op") in ("upsert", "erase"):
        return {"op": command["op"], "redacted": True}
    return command


class RaftNode:
    """One replica.  Drive it with :meth:`tick` and :meth:`handle`."""

    def __init__(
        self,
        node_id: NodeId,
        peers: list[NodeId],
        *,
        election_timeout: tuple[int, int] = (150, 300),
        heartbeat_interval: int = 50,
        seed: int | None = None,
        apply_fn=None,
        snapshot_fn=None,
        restore_fn=None,
        validate_fn=None,
    ) -> None:
        self.id = node_id
        self.members: list[NodeId] = sorted(set(peers) | {node_id})
        self.role = Role.FOLLOWER
        self.current_term = 0
        self.voted_for: NodeId | None = None
        self.log: list[LogEntry] = []
        self.commit_index = 0
        self.last_applied = 0
        self.leader_id: NodeId | None = None

        #: index/term of the last entry folded into the state-machine snapshot
        self.snapshot_index = 0
        self.snapshot_term = 0
        self.snapshot_data: Any = None

        self.next_index: dict[NodeId, int] = {}
        self.match_index: dict[NodeId, int] = {}
        self._votes: set[NodeId] = set()
        self._pre_vote_round = 0
        #: when this node last heard from the leader of its term (``None``: not in this term)
        self._leader_heard: int | None = None
        #: a leader's own check: who answered it since ``_quorum_since``, and how often it has sent since then
        self._answered: set[NodeId] = set()
        self._quorum_since = 0
        self._broadcasts = 0

        self._rng = random.Random(seed if seed is not None else hash(node_id) & 0xFFFF)
        self._election_range = election_timeout
        self._heartbeat_interval = heartbeat_interval
        self._election_deadline = self._new_deadline(0)
        self._next_heartbeat = 0
        self.apply_fn = apply_fn
        #: returns an opaque snapshot of the state machine (for compaction)
        self.snapshot_fn = snapshot_fn
        #: installs an opaque snapshot into the state machine
        self.restore_fn = restore_fn
        #: raises for a command no replica could apply; called by the leader before an entry is appended, so a bad
        #: command is refused to its caller instead of being committed and failing on every replica.  The default
        #: checks the command's shape; a state machine that knows more (the dimension of its collection) passes
        #: its own, which should start with the same check
        self.validate_fn = validate_fn
        self.applied_commands: list[Any] = []

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    @property
    def peers(self) -> list[NodeId]:
        """Every member except this node (derived from the live membership)."""
        return [m for m in self.members if m != self.id]

    @property
    def quorum(self) -> int:
        return len(self.members) // 2 + 1

    @property
    def last_index(self) -> int:
        return self.log[-1].index if self.log else self.snapshot_index

    @property
    def last_term(self) -> int:
        return self.log[-1].term if self.log else self.snapshot_term

    def entry_at(self, index: int) -> LogEntry | None:
        """The entry at an absolute index, or ``None`` if compacted away."""
        pos = index - self.snapshot_index - 1
        if pos < 0 or pos >= len(self.log):
            return None
        return self.log[pos]

    def term_at(self, index: int) -> int:
        if index == self.snapshot_index:
            return self.snapshot_term
        entry = self.entry_at(index)
        return entry.term if entry else 0

    def _new_deadline(self, now: int) -> int:
        return now + self._rng.randint(*self._election_range)

    def _become_follower(self, term: int, now: int) -> None:
        self.role = Role.FOLLOWER
        if term > self.current_term:
            # the vote belongs to the term: stepping down within a term must not free it to be cast again
            self.current_term = term
            self.voted_for = None
        self.leader_id = None
        self._leader_heard = None
        self._votes.clear()
        self._election_deadline = self._new_deadline(now)

    def _hears_leader(self, now: int) -> bool:
        """True while there is a leader this node has no reason to replace: itself, or one it heard from less than the
        shortest election timeout ago."""
        if self.role is Role.LEADER:
            return True
        heard = self._leader_heard
        return heard is not None and now - heard < self._election_range[0]

    def _lost_quorum(self, now: int) -> bool:
        """Leader only: True if a quorum has not answered for the longest election timeout.  A window counts only once
        two broadcasts went out in it, so a driver that stalled (a send blocked on a dead peer) is not taken for a
        silent cluster."""
        if now - self._quorum_since < self._election_range[1] or self._broadcasts < 2:
            return False
        reached = len((self._answered | {self.id}) & set(self.members))
        self._answered = set()
        self._quorum_since = now
        self._broadcasts = 0
        return reached < self.quorum

    def _follows_another(self, src: NodeId, term: int) -> bool:
        """True if ``src`` speaks as the leader of a term in which this node follows (or is) another one.  A term has one
        leader, so one of the two lies.  The leader is forgotten when the election timer runs out: were it kept for the
        whole term, a lie that came first would shut the real one out until the next."""
        return term == self.current_term and self.leader_id not in (None, src)

    # ------------------------------------------------------------------
    # driving the node
    # ------------------------------------------------------------------
    def tick(self, now: int) -> list[Message]:
        """Advance logical time; returns messages to deliver."""
        if self.role is Role.LEADER:
            if self._lost_quorum(now):
                self._become_follower(self.current_term, now)
                return []
            if now >= self._next_heartbeat:
                self._next_heartbeat = now + self._heartbeat_interval
                return self._broadcast_append()
            return []
        if now >= self._election_deadline:
            return self._start_pre_vote(now)
        return []

    def _start_pre_vote(self, now: int) -> list[Message]:
        """Ask for an election before starting one; the term, the vote and the log stay as they are."""
        if not self.peers:
            return self._start_election(now)
        self.role = Role.PRE_CANDIDATE
        self.leader_id = None
        self._leader_heard = None
        self._votes = {self.id}
        self._pre_vote_round += 1
        self._election_deadline = self._new_deadline(now)
        pv = PreVote(
            self.current_term + 1, self.id, self.last_index, self.last_term, self._pre_vote_round
        )
        return [Message(self.id, p, pv) for p in self.peers]

    def _start_election(self, now: int) -> list[Message]:
        self.role = Role.CANDIDATE
        self.current_term += 1
        self.voted_for = self.id
        self._votes = {self.id}
        self.leader_id = None
        self._election_deadline = self._new_deadline(now)
        if not self.peers:  # single-node cluster commits immediately
            self._become_leader(now)
            return []
        rv = RequestVote(self.current_term, self.id, self.last_index, self.last_term)
        return [Message(self.id, p, rv) for p in self.peers]

    def _become_leader(self, now: int) -> None:
        self.role = Role.LEADER
        self.leader_id = self.id
        self.next_index = dict.fromkeys(self.peers, self.last_index + 1)
        self.match_index = dict.fromkeys(self.peers, 0)
        self._next_heartbeat = now
        self._answered = set()
        self._quorum_since = now
        self._broadcasts = 0

    def propose(self, command: Any) -> int | None:
        """Append a client command.  Returns its log index, or ``None`` if this
        node is not the leader."""
        if self.role is not Role.LEADER:
            return None
        if not is_config(command):
            self._validate(command)
        entry = LogEntry(self.current_term, self.last_index + 1, command)
        self.log.append(entry)
        if is_config(command):
            self._adopt_members(command[CONFIG_KEY])
        if not self.peers:
            self.commit_index = entry.index
            self._apply_committed()
        return entry.index

    def _validate(self, command: Any) -> None:
        check = self.validate_fn
        if check is None:
            from .state_machine import (
                check_command,
            )  # not at import: the state machine imports the database

            check = check_command
        check(command)

    # -- membership ----------------------------------------------------
    def _adopt_members(self, members: list[NodeId]) -> None:
        """Switch to a new membership as soon as the entry is *appended*.

        Raft applies configuration entries on append rather than on commit; the
        one-server-at-a-time restriction below is what makes that safe, since
        the old and new majorities always overlap.
        """
        self.members = sorted(set(members) | {self.id} if self.id in members else set(members))
        if self.role is Role.LEADER:
            for peer in self.peers:
                self.next_index.setdefault(peer, self.last_index + 1)
                self.match_index.setdefault(peer, 0)
            for gone in [p for p in self.next_index if p not in self.members]:
                self.next_index.pop(gone, None)
                self.match_index.pop(gone, None)

    def add_server(self, node_id: NodeId) -> int | None:
        """Append a membership entry adding one server.  Leader only."""
        if node_id in self.members:
            return None
        return self.propose(config_command([*self.members, node_id]))

    def remove_server(self, node_id: NodeId) -> int | None:
        """Append a membership entry removing one server.  Leader only."""
        if node_id not in self.members:
            return None
        return self.propose(config_command([m for m in self.members if m != node_id]))

    # -- log compaction ------------------------------------------------
    def compact(self, up_to: int | None = None) -> int:
        """Fold the applied prefix of the log into a state-machine snapshot.

        Only *applied* entries may be discarded, so ``up_to`` is clamped to
        ``last_applied``.  After this the leader ships :class:`InstallSnapshot`
        to any follower that has fallen behind the retained log.
        """
        target = min(up_to if up_to is not None else self.last_applied, self.last_applied)
        if target <= self.snapshot_index:
            return 0
        term = self.term_at(target)
        discarded = target - self.snapshot_index
        self.log = self.log[target - self.snapshot_index :]
        self.snapshot_index = target
        self.snapshot_term = term
        self.snapshot_data = self.snapshot_fn() if self.snapshot_fn else None
        return discarded

    # ------------------------------------------------------------------
    # RPC handling
    # ------------------------------------------------------------------
    def _admissible(self, msg: Message) -> bool:
        """A peer holding the cluster key can still lie. Messages from outside the membership, that speak in another node's
        name, or whose entries break the log's own shape are dropped before they touch any state."""
        payload, src = msg.payload, msg.src
        if not isinstance(
            payload,
            PreVote
            | PreVoteReply
            | RequestVote
            | RequestVoteReply
            | AppendEntries
            | AppendEntriesReply
            | InstallSnapshot
            | InstallSnapshotReply,
        ):
            return True  # not a protocol message: handle() reports it
        if src not in self.members:
            return False  # a stranger, or a server that was removed, does not lead, ask for votes or vouch for followers
        if isinstance(payload, PreVote | RequestVote):
            return payload.candidate_id == src and payload.term >= 0
        if isinstance(payload, PreVoteReply | RequestVoteReply):
            return payload.voter == src
        if isinstance(payload, AppendEntriesReply):
            return payload.follower == src
        if isinstance(payload, InstallSnapshotReply):
            return payload.follower == src
        if isinstance(payload, InstallSnapshot):
            return payload.leader_id == src
        if isinstance(payload, AppendEntries):
            if payload.leader_id != src or payload.prev_log_index < 0 or payload.leader_commit < 0:
                return False
            # entries continue the log one index at a time, never go back in term, and cannot come from a term after the
            # message's own
            index, term = payload.prev_log_index, payload.prev_log_term
            for e in payload.entries:
                if e.index != index + 1 or e.term < term or e.term > payload.term:
                    return False
                index, term = e.index, e.term
        return True

    def handle(self, msg: Message, now: int) -> list[Message]:
        if not self._admissible(msg):
            return []
        payload = msg.payload
        if isinstance(payload, PreVote):
            return self._on_pre_vote(msg.src, payload, now)
        if isinstance(payload, PreVoteReply):
            return self._on_pre_vote_reply(payload, now)
        if isinstance(payload, RequestVote):
            return self._on_request_vote(msg.src, payload, now)
        if isinstance(payload, RequestVoteReply):
            return self._on_vote_reply(payload, now)
        if isinstance(payload, AppendEntries):
            return self._on_append(msg.src, payload, now)
        if isinstance(payload, AppendEntriesReply):
            return self._on_append_reply(payload, now)
        if isinstance(payload, InstallSnapshot):
            return self._on_install_snapshot(msg.src, payload, now)
        if isinstance(payload, InstallSnapshotReply):
            return self._on_install_reply(payload, now)
        raise TypeError(f"unknown payload {type(payload).__name__}")

    def _up_to_date(self, last_term: int, last_index: int) -> bool:
        """Is a log that ends there at least as up to date as this node's?"""
        return last_term > self.last_term or (
            last_term == self.last_term and last_index >= self.last_index
        )

    def _on_pre_vote(self, src: NodeId, pv: PreVote, now: int) -> list[Message]:
        """Answer without changing anything: a yes is not a vote and binds nobody."""
        granted = (
            pv.term > self.current_term
            and self._up_to_date(pv.last_log_term, pv.last_log_index)
            and not self._hears_leader(now)
        )
        reply = PreVoteReply(self.current_term, granted, self.id, pv.round)
        return [Message(self.id, src, reply)]

    def _on_pre_vote_reply(self, reply: PreVoteReply, now: int) -> list[Message]:
        if self.role is not Role.PRE_CANDIDATE or reply.round != self._pre_vote_round:
            return []  # not asked for (any more), so its term is no reason to leave a leader either
        if reply.term > self.current_term:
            self._become_follower(reply.term, now)
            return []
        if reply.vote_granted:
            self._votes.add(reply.voter)
            if len(self._votes) >= self.quorum:
                return self._start_election(now)
        return []

    def _on_request_vote(self, src: NodeId, rv: RequestVote, now: int) -> list[Message]:
        if self._hears_leader(now):
            # adopting the candidate's term here would depose a leader that is doing its work
            return [Message(self.id, src, RequestVoteReply(self.current_term, False, self.id))]
        if rv.term > self.current_term:
            self._become_follower(rv.term, now)
        granted = False
        if (
            rv.term == self.current_term
            and self.voted_for in (None, rv.candidate_id)
            and self._up_to_date(rv.last_log_term, rv.last_log_index)
        ):
            granted = True
            self.voted_for = rv.candidate_id
            self._election_deadline = self._new_deadline(now)
        reply = RequestVoteReply(self.current_term, granted, self.id)
        return [Message(self.id, src, reply)]

    def _on_vote_reply(self, reply: RequestVoteReply, now: int) -> list[Message]:
        if self.role is not Role.CANDIDATE:
            return []
        if reply.term > self.current_term:
            self._become_follower(reply.term, now)
            return []
        if reply.term != self.current_term:
            return []
        if reply.vote_granted:
            self._votes.add(reply.voter)
            if len(self._votes) >= self.quorum:
                self._become_leader(now)
                return self._broadcast_append()
        return []

    def _on_append(self, src: NodeId, ae: AppendEntries, now: int) -> list[Message]:
        if ae.term < self.current_term:
            return [Message(self.id, src, AppendEntriesReply(self.current_term, False, self.id, 0))]
        if self._follows_another(src, ae.term):
            return []
        for entry in ae.entries:
            mine = self.entry_at(entry.index) if entry.index <= self.commit_index else None
            if mine is not None and mine.term != entry.term:
                return []  # no leader the cluster could have elected lacks an entry committed here
        if ae.term > self.current_term or self.role is not Role.FOLLOWER:
            self._become_follower(ae.term, now)
        self.leader_id = ae.leader_id
        self._leader_heard = now
        self._election_deadline = self._new_deadline(now)

        # what this replica folded into its snapshot was committed, so every leader holds the same up to there. The term is
        # gone and cannot be compared; calling that a conflict would have the leader ship a snapshot this one already covers
        known = ae.prev_log_index < self.snapshot_index
        # an entry that is not there has no term to compare: only the index can say so
        missing = ae.prev_log_index > self.last_index
        if not known and (missing or self.term_at(ae.prev_log_index) != ae.prev_log_term):
            # fast back-off: point the leader at the first index of the conflict
            conflict = min(ae.prev_log_index, self.last_index + 1)
            if conflict <= self.last_index and conflict > 0:
                bad_term = self.term_at(conflict)
                while conflict > self.snapshot_index + 1 and self.term_at(conflict - 1) == bad_term:
                    conflict -= 1
            return [
                Message(
                    self.id,
                    src,
                    AppendEntriesReply(self.current_term, False, self.id, 0, conflict),
                )
            ]

        for entry in ae.entries:
            if entry.index <= self.snapshot_index:
                continue  # already folded into our snapshot
            existing = self.entry_at(entry.index)
            if existing is not None and existing.term != entry.term:
                # truncate the conflicting suffix (indices are snapshot-relative)
                del self.log[entry.index - self.snapshot_index - 1 :]
                existing = None
            if existing is None:
                self.log.append(entry)
                if is_config(entry.command):
                    self._adopt_members(entry.command[CONFIG_KEY])

        # Only what this message proved we hold may be committed: up to its last entry, not up to the end of our own log,
        # whose tail past that point can be stale (left over from an older term) and unknown to the leader.
        last_new = ae.prev_log_index + len(ae.entries)
        if ae.leader_commit > self.commit_index:
            self.commit_index = max(self.commit_index, min(ae.leader_commit, last_new))
            self._apply_committed()
        return [
            Message(
                self.id,
                src,
                # the match is what this message proved, not the length of our log: a stale tail past it is not
                # replicated, and the leader must not count it towards a quorum
                AppendEntriesReply(self.current_term, True, self.id, last_new),
            )
        ]

    def _on_append_reply(self, reply: AppendEntriesReply, now: int) -> list[Message]:
        if reply.term > self.current_term:
            self._become_follower(reply.term, now)
            return []
        if self.role is not Role.LEADER or reply.term != self.current_term:
            return []  # a reply to an earlier leadership of this node: what it vouched for may have been replaced since
        self._answered.add(reply.follower)
        if reply.success:
            # a delayed or duplicated reply must not move the match backwards
            match = max(self.match_index.get(reply.follower, 0), reply.match_index)
            self.match_index[reply.follower] = match
            self.next_index[reply.follower] = match + 1
            self._advance_commit()
            return []
        self.next_index[reply.follower] = max(
            1, reply.conflict_index or self.next_index.get(reply.follower, 1) - 1
        )
        return self._append_to(reply.follower)

    # ------------------------------------------------------------------
    def _broadcast_append(self) -> list[Message]:
        self._broadcasts += 1
        out: list[Message] = []
        for peer in self.peers:
            out.extend(self._append_to(peer))
        return out

    def _append_to(self, peer: NodeId) -> list[Message]:
        next_idx = self.next_index.get(peer, self.last_index + 1)
        prev_index = next_idx - 1
        if prev_index < self.snapshot_index:
            return [
                Message(
                    self.id,
                    peer,
                    InstallSnapshot(
                        self.current_term,
                        self.id,
                        self.snapshot_index,
                        self.snapshot_term,
                        tuple(self.members),
                        self.snapshot_data,
                    ),
                )
            ]
        entries = tuple(self.log[prev_index - self.snapshot_index :])
        ae = AppendEntries(
            self.current_term,
            self.id,
            prev_index,
            self.term_at(prev_index),
            entries,
            self.commit_index,
        )
        return [Message(self.id, peer, ae)]

    def _on_install_snapshot(self, src: NodeId, snap: InstallSnapshot, now: int) -> list[Message]:
        if snap.term < self.current_term:
            reply = InstallSnapshotReply(self.current_term, self.id, self.snapshot_index)
            return [Message(self.id, src, reply)]
        if self._follows_another(src, snap.term):
            return []
        if snap.term > self.current_term or self.role is not Role.FOLLOWER:
            self._become_follower(snap.term, now)
        self.leader_id = snap.leader_id
        self._leader_heard = now
        self._election_deadline = self._new_deadline(now)

        # a snapshot of a state older than what this replica has committed would roll its state machine back
        if (
            snap.last_included_index > self.snapshot_index
            and snap.last_included_index > self.commit_index
        ):
            keep = [e for e in self.log if e.index > snap.last_included_index]
            matches = self.term_at(snap.last_included_index) == snap.last_included_term
            self.log = keep if matches else []
            self.snapshot_index = snap.last_included_index
            self.snapshot_term = snap.last_included_term
            self.snapshot_data = snap.data
            self.commit_index = max(self.commit_index, snap.last_included_index)
            self.last_applied = max(self.last_applied, snap.last_included_index)
            self._adopt_members(list(snap.members))
            if self.restore_fn is not None:
                self.restore_fn(snap.data)
            # the snapshot supersedes this node's history, which may hold payloads the cluster erased
            self.applied_commands = [_strip(c) for c in self.applied_commands]
        # installed now, or committed here before: either way this replica holds everything the snapshot covers. Reporting
        # an older snapshot of its own instead would make the leader send the same one again, for ever
        held = max(snap.last_included_index, self.snapshot_index)
        reply = InstallSnapshotReply(self.current_term, self.id, held)
        return [Message(self.id, src, reply)]

    def _on_install_reply(self, reply: InstallSnapshotReply, now: int) -> list[Message]:
        if reply.term > self.current_term:
            self._become_follower(reply.term, now)
            return []
        if self.role is not Role.LEADER or reply.term != self.current_term:
            return []
        self._answered.add(reply.follower)
        match = max(self.match_index.get(reply.follower, 0), reply.match_index)
        self.match_index[reply.follower] = match
        self.next_index[reply.follower] = match + 1
        self._advance_commit()
        return self._append_to(reply.follower)

    def _advance_commit(self) -> None:
        """Commit the highest index replicated on a quorum *in the current term*."""
        for index in range(self.last_index, self.commit_index, -1):
            if self.term_at(index) != self.current_term:
                continue
            replicated = 1 + sum(1 for m in self.match_index.values() if m >= index)
            if replicated >= self.quorum:
                self.commit_index = index
                self._apply_committed()
                return

    def _apply_committed(self) -> None:
        erased_at, erased_ids = None, set()
        self.last_applied = max(self.last_applied, self.snapshot_index)
        while self.last_applied < self.commit_index:
            self.last_applied += 1
            entry = self.entry_at(self.last_applied)
            if entry is None:  # pragma: no cover - defensive
                self.last_applied -= 1  # never step over an entry that is not there
                break
            if is_config(entry.command):
                continue  # membership was adopted on append; not state-machine work
            self.applied_commands.append(entry.command)
            if self.apply_fn is not None:
                self.apply_fn(entry.command)
            if isinstance(entry.command, dict) and entry.command.get("op") == "erase":
                erased_at = self.last_applied
                erased_ids |= set(entry.command.get("ids", ()))
        if erased_at is not None:
            # the discarded prefix holds the erased payloads; the new snapshot is taken after the erase
            self.compact(erased_at)
            self.applied_commands = [_redact(c, erased_ids) for c in self.applied_commands]

    # ------------------------------------------------------------------
    def state(self) -> dict:
        return {
            "id": self.id,
            "role": self.role.value,
            "term": self.current_term,
            "leader": self.leader_id,
            "log_length": len(self.log),
            "commit_index": self.commit_index,
            "last_applied": self.last_applied,
            "snapshot_index": self.snapshot_index,
            "members": list(self.members),
        }
