"""JSON wire codec for Raft RPCs.

The consensus core is a pure state machine that speaks in dataclasses; this
module is the only place that knows how those become bytes.  Keeping the codec
separate is what makes the transport swappable - the in-process transport hands
dataclasses straight over, while the HTTP transport round-trips them through
this codec, and neither can change protocol behaviour.
"""

from __future__ import annotations

import dataclasses
from typing import Any

from ..errors import ClusterError
from .raft import (
    CONFIG_KEY,
    AppendEntries,
    AppendEntriesReply,
    InstallSnapshot,
    InstallSnapshotReply,
    LogEntry,
    Message,
    PreVote,
    PreVoteReply,
    RequestVote,
    RequestVoteReply,
)
from .state_machine import CommandError, check_command, check_snapshot

_TYPES = {
    cls.__name__: cls
    for cls in (
        PreVote,
        PreVoteReply,
        RequestVote,
        RequestVoteReply,
        AppendEntries,
        AppendEntriesReply,
        InstallSnapshot,
        InstallSnapshotReply,
    )
}


def encode_entry(entry: LogEntry) -> dict[str, Any]:
    return {"term": entry.term, "index": entry.index, "command": entry.command}


MAX_INT = 2**63 - 1  # terms and indexes must fit the persisted state and every peer
MAX_ID = 256


def _int(value: Any, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= MAX_INT:
        raise ClusterError(f"{what} must be an integer in [0, 2^63), got {value!r}")
    return value


def _node(value: Any, what: str) -> str:
    if not isinstance(value, str) or not 0 < len(value) <= MAX_ID:
        raise ClusterError(f"{what} must be a node id (1-{MAX_ID} characters), got {value!r}")
    return value


def _check_fields(cls: type, body: dict[str, Any]) -> None:
    """Every scalar field must have its declared type: a peer that sends a string term would
    otherwise fail deep inside the protocol, or worse, be adopted."""
    for f in dataclasses.fields(cls):
        if f.name not in body:
            continue
        what = f"{cls.__name__}.{f.name}"
        if f.type == "int":
            _int(body[f.name], what)
        elif f.type == "NodeId":
            _node(body[f.name], what)
        elif f.type == "bool" and not isinstance(body[f.name], bool):
            raise ClusterError(f"{what} must be a boolean, got {body[f.name]!r}")


def _command(command: Any) -> Any:
    """A log entry's command is either a membership change or an operation the state machine can
    apply; anything else would fail on every replica that commits it (a membership change that is
    not a list of node ids would fail the moment it is appended)."""
    if isinstance(command, dict) and CONFIG_KEY in command:
        members = command[CONFIG_KEY]
        if command.keys() != {CONFIG_KEY} or not isinstance(members, list):
            raise ClusterError(f"{CONFIG_KEY} must be the only key, holding a list of node ids")
        for member in members:
            _node(member, "member")
    else:
        try:
            check_command(command)
        except CommandError as exc:  # a peer's message is a ClusterError, whatever checked it
            raise ClusterError(str(exc)) from exc
    return command


def decode_entry(raw: dict[str, Any]) -> LogEntry:
    if not isinstance(raw, dict) or not {"term", "index", "command"} <= raw.keys():
        raise ClusterError(f"malformed log entry {raw!r:.80}")
    return LogEntry(
        _int(raw["term"], "entry term"),
        _int(raw["index"], "entry index"),
        _command(raw["command"]),
    )


def encode_message(msg: Message) -> dict[str, Any]:
    """Serialise an envelope into a JSON-compatible dict."""
    payload = msg.payload
    kind = type(payload).__name__
    if kind not in _TYPES:
        raise ClusterError(f"cannot encode payload of type {kind}")
    body = (
        dict(payload.__dict__)
        if hasattr(payload, "__dict__")
        else {f: getattr(payload, f) for f in payload.__slots__}
    )
    if isinstance(payload, AppendEntries):
        body["entries"] = [encode_entry(e) for e in payload.entries]
    if isinstance(payload, InstallSnapshot):
        body["members"] = list(payload.members)
    return {"src": msg.src, "dst": msg.dst, "kind": kind, "payload": body}


def decode_message(raw: dict[str, Any]) -> Message:
    """Rebuild an envelope produced by :func:`encode_message`; malformed input is a
    :class:`ClusterError`, whatever its shape."""
    if not isinstance(raw, dict):
        raise ClusterError("an envelope must be a JSON object")
    kind = raw.get("kind")
    cls = _TYPES.get(kind) if isinstance(kind, str) else None
    if cls is None:
        raise ClusterError(f"unknown payload kind {kind!r}")
    payload_raw = raw.get("payload") or {}
    if not isinstance(payload_raw, dict):
        raise ClusterError(f"{kind} payload must be a JSON object")
    body = dict(payload_raw)
    _check_fields(cls, body)
    if cls is AppendEntries:
        entries = body.get("entries", [])
        if not isinstance(entries, list):
            raise ClusterError("AppendEntries.entries must be a list")
        body["entries"] = tuple(decode_entry(e) for e in entries)
    if cls is InstallSnapshot:
        members = body.get("members", [])
        if not isinstance(members, list):
            raise ClusterError("InstallSnapshot.members must be a list")
        body["members"] = tuple(_node(m, "member") for m in members)
        try:
            check_snapshot(body.get("data"))
        except CommandError as exc:
            raise ClusterError(str(exc)) from exc
    try:
        payload = cls(**body)
    except TypeError as exc:
        raise ClusterError(f"malformed {kind} payload: {exc}") from exc
    return Message(_node(raw.get("src"), "src"), _node(raw.get("dst"), "dst"), payload)
