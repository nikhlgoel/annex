"""Replication.

:mod:`annex.cluster.raft` is a deterministic, tick-driven implementation of the
Raft consensus algorithm (leader election + log replication + commit rules).
"Deterministic" is the important word: the node has no threads and no clocks of
its own, so an entire cluster can be simulated - including partitions, message
loss and reordering - inside a unit test.

:mod:`annex.cluster.state_machine` binds the replicated log to an Annex
:class:`~annex.db.Collection`, making the collection the state machine that Raft
keeps identical across replicas.

:mod:`annex.cluster.identity` gives every node a key of its own, so a message is
accepted only from the node it claims to come from.
"""

from .identity import NodeAuth
from .raft import (
    AppendEntries,
    AppendEntriesReply,
    InstallSnapshot,
    InstallSnapshotReply,
    LogEntry,
    Message,
    PreVote,
    PreVoteReply,
    RaftNode,
    RequestVote,
    RequestVoteReply,
    Role,
    config_command,
    is_config,
)
from .service import RaftService
from .simulator import ClusterSimulator
from .state_machine import CollectionStateMachine, encode_command
from .transport import HttpTransport, InProcessTransport, Transport
from .wire import decode_message, encode_message

__all__ = [
    "AppendEntries",
    "AppendEntriesReply",
    "ClusterSimulator",
    "CollectionStateMachine",
    "HttpTransport",
    "InProcessTransport",
    "InstallSnapshot",
    "InstallSnapshotReply",
    "LogEntry",
    "Message",
    "NodeAuth",
    "PreVote",
    "PreVoteReply",
    "RaftNode",
    "RaftService",
    "RequestVote",
    "RequestVoteReply",
    "Role",
    "Transport",
    "config_command",
    "decode_message",
    "encode_command",
    "encode_message",
    "is_config",
]
