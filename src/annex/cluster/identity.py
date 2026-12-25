"""One key per node: who sent a Raft message, proved to the one it was sent to.

With one credential shared by every replica, whoever holds it can speak as any of them. Here each node has a key pair
of its own. Its private key stays in a file on that node; the *cluster file*, the same on every node, holds only ids and
public keys::

    {"nodes": [{"id": "n1", "public_key": "<64 hex digits>"}, ...]}

A node that is broken into, or a private key that leaks, can then be used to speak as that node and as no other. That is
also why the peers are not given each other's secrets or their hashes: a receiver that holds what it checks a sender by can
present it to a third node.

How a message is authenticated
------------------------------
* The keys are Ed25519 key pairs (:mod:`annex.ed25519`). Signing every heartbeat with them would cost tens of milliseconds
  of pure Python, so each pair of nodes derives a shared secret once, by Diffie-Hellman on the same curve, and every
  message carries an HMAC-SHA256 under it. No third node can compute that secret. The two directions use different keys, so
  a message cannot be reflected to its sender.
* The code covers the exact bytes of the body and, through the key, both ids. The server then refuses an envelope whose
  ``src`` is not the node that authenticated.
* **Replay.** Raft tolerates a repeated message, but a *restarted* replica must not be fed the log of its previous life,
  which may hold payloads the cluster has erased since. A receiver picks a random ``epoch`` for each peer when it starts and
  when that peer's key changes; a sender must name the current one and a counter that was not used before. A sender that
  does not know them (its first message, or either side restarted) is told, in an answer that is itself authenticated and bound to that request, and sends again.
  No clock is involved.
* **Answers** ride in the HTTP response and are authenticated too, bound to the request they answer: a forged "I hold entry
  9" would otherwise let a leader commit without a quorum.

What it does not do: messages are not encrypted (use TLS or a private network), and a node that holds a valid key can still
lie in its own name, because Raft assumes members that fail but do not cheat. Whoever has a node's private key can also
impersonate the others *to that node*, which it has taken over anyway.

Moving from the shared credential
---------------------------------
``accept_shared=True`` is the transition, and it is only ever on when asked for: the node signs what it sends and also
presents the shared credential, and it accepts peers that still know nothing else. A message that does carry a node's code is
judged by that code alone; a wrong one is refused, never retried as a shared credential. :meth:`NodeAuth.status` says how
each peer last proved itself (the leader hears all of them); once every one says ``key``, restart the nodes without the flag.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from .. import ed25519, signing
from ..authority import _no_duplicates
from ..errors import AuthorizationError, ConfigError

log = logging.getLogger("annex.cluster.identity")

#: the header that carries the code, on a request and on its answer
HEADER = "X-Annex-Node-Auth"
VERSION = "annex-node-1"
#: how far behind the newest counter a message may arrive (concurrent sends overtake each other)
WINDOW = 256
_MAX_COUNTER = 2**63 - 1

_ID = re.compile(r"[A-Za-z0-9_.:@+\-]{1,128}")
_PUBLIC = re.compile(r"[0-9a-f]{64}")
_REQUEST = re.compile(
    rf"{VERSION} (?P<node>{_ID.pattern}) (?P<epoch>[0-9a-f]{{32}}) (?P<counter>[0-9]{{1,19}}) "
    r"(?P<nonce>[0-9a-f]{32}) (?P<mac>[0-9a-f]{64})"
)
_ANSWER = re.compile(
    rf"{VERSION} (?P<kind>reply|again) (?P<epoch>[0-9a-f]{{32}}) (?P<counter>[0-9]{{1,19}}) "
    r"(?P<mac>[0-9a-f]{64})"
)
_UNKNOWN_EPOCH = "0" * 32


def _mac(key: bytes, *parts: bytes) -> str:
    """HMAC-SHA256 over the parts, each preceded by its length, so no two lists of parts give the same bytes."""
    h = hmac.new(key, digestmod=hashlib.sha256)
    for part in parts:
        h.update(len(part).to_bytes(8, "big"))
        h.update(part)
    return h.hexdigest()


class _Peer:
    """What this node knows of one other: the two keys, and where each direction's counter stands."""

    def __init__(
        self, me: str, my_public: bytes, node_id: str, public: bytes, secret: bytes
    ) -> None:
        def direction(src: str, src_key: bytes, dst: str, dst_key: bytes) -> bytes:
            parts = (VERSION.encode(), src.encode(), src_key, dst.encode(), dst_key)
            return bytes.fromhex(_mac(secret, *parts))

        self.public = public
        self.send_key = direction(me, my_public, node_id, public)
        self.receive_key = direction(node_id, public, me, my_public)
        # sending: the peer's epoch as it last told us, and the last counter used with it
        self.epoch = _UNKNOWN_EPOCH
        self.counter = 0
        # receiving: the epoch the peer has to name, the newest counter accepted, and a bit for each of the WINDOW before it
        self.my_epoch = secrets.token_hex(16)
        self.newest = 0
        self.seen = 0
        #: how it last proved itself to us: "key", "shared" or not at all yet
        self.proved: str | None = None

    def accept(self, counter: int) -> bool:
        """True the first time a counter is presented, unless it is too old to tell."""
        ahead = counter - self.newest
        if ahead > 0:
            # the distance is the sender's to choose: never shift by it unbounded
            self.seen = ((self.seen << ahead) | 1) & ((1 << WINDOW) - 1) if ahead < WINDOW else 1
            self.newest = counter
            return True
        if -ahead >= WINDOW or self.seen >> -ahead & 1:
            return False
        self.seen |= 1 << -ahead
        return True


@dataclass(frozen=True, slots=True)
class Sealed:
    """A request ready to send: the header value, and what its answer has to match."""

    dst: str
    header: str
    tag: str


@dataclass(frozen=True, slots=True)
class Admitted:
    """A request whose sender is known. ``fresh`` is False for a repeated or outdated one: tell the sender where we stand
    (:meth:`NodeAuth.answer`), and do not act on the body."""

    node: str
    tag: str
    fresh: bool


class NodeAuth:
    """This node's private key and every node's public key. One object serves both directions: give it to the
    :class:`~annex.cluster.HttpTransport`, and the server takes it from there."""

    def __init__(
        self,
        node_id: str,
        key: signing.SigningKey,
        nodes: Mapping[str, str],
        *,
        accept_shared: bool = False,
    ) -> None:
        self.node_id = node_id
        self.accept_shared = accept_shared
        self._key = key
        #: never held while hashing: the size of a body is up to whoever sends it, known or not
        self._lock = threading.Lock()
        self._peers: dict[str, _Peer] = {}
        check_nodes(nodes)
        if node_id not in nodes:
            raise ConfigError(f"node {node_id!r} is not in the cluster file")
        if nodes[node_id] != key.public_hex:
            raise ConfigError(
                f"the private key of {node_id!r} does not belong to the public key the cluster file gives it"
            )
        for other, public in nodes.items():
            if other != node_id:
                self.trust(other, public)
        if accept_shared:
            log.warning(
                "%s still accepts the shared credential: whoever holds it can speak as any node. "
                "Turn accept_shared off once every node has its key",
                node_id,
            )

    @classmethod
    def load(
        cls,
        node_id: str,
        cluster_file: str | Path,
        key_file: str | Path,
        *,
        accept_shared: bool = False,
    ) -> NodeAuth:
        """From the files ``annex cluster key`` and ``annex cluster trust`` write."""
        key = signing.load(key_file)
        return cls(node_id, key, load_nodes(cluster_file), accept_shared=accept_shared)

    def __repr__(self) -> str:
        return f"NodeAuth({self.node_id!r}, peers={sorted(self._peers)}, accept_shared={self.accept_shared})"

    # ------------------------------------------------------------------
    @property
    def peers(self) -> list[str]:
        with self._lock:
            return sorted(self._peers)

    def knows(self, node_id: str) -> bool:
        with self._lock:
            return node_id == self.node_id or node_id in self._peers

    def trust(self, node_id: str, public_key: str) -> None:
        """Add a node, or replace its key, while running. The files are the caller's to update. Trusting the key a node already
        has changes nothing: what was accepted from it stays used."""
        check_nodes({node_id: public_key})
        if node_id == self.node_id:
            raise ConfigError("a node's own key is changed by restarting it with the new one")
        public = bytes.fromhex(public_key)
        with self._lock:
            known = self._peers.get(node_id)
        if known is not None and known.public == public:
            return
        secret = ed25519.shared_secret(self._key._seed, public)  # noqa: SLF001 - the key never leaves the package
        if secret is None:
            raise ConfigError(f"the public key of {node_id!r} is not a valid key")
        with self._lock:
            if any(p.public == public for n, p in self._peers.items() if n != node_id) or (
                public == self._key.public
            ):
                raise ConfigError(f"the key of {node_id!r} is already another node's")
            self._peers[node_id] = _Peer(self.node_id, self._key.public, node_id, public, secret)

    def status(self) -> dict:
        """The mode, and how each peer last proved who it is (``key``, ``shared``, or ``None`` before it has)."""
        with self._lock:
            peers = {n: p.proved for n, p in sorted(self._peers.items())}
        return {"mode": "migrating" if self.accept_shared else "node-keys", "peers": peers}

    def note_shared(self, node_id: str) -> None:
        """A message or an answer in this node's name came without its code (accepted only while ``accept_shared``)."""
        with self._lock:
            peer = self._peers.get(node_id)
            if peer is not None:
                peer.proved = "shared"

    # -- the sending side ----------------------------------------------
    def seal(self, dst: str, body: bytes) -> Sealed:
        with self._lock:
            peer = self._peers.get(dst)
            if peer is None:
                raise AuthorizationError(f"no public key for node {dst!r}")
            peer.counter += 1
            epoch, counter, key = peer.epoch, str(peer.counter), peer.send_key
        nonce = secrets.token_hex(16)  # makes every request, and so every answer to it, unique
        tag = _mac(key, b"request", epoch.encode(), counter.encode(), nonce.encode(), body)
        return Sealed(dst, f"{VERSION} {self.node_id} {epoch} {counter} {nonce} {tag}", tag)

    def open_answer(self, sealed: Sealed, header: str | None, body: bytes) -> bool:
        """True if ``body`` is the peer's answer; False if the peer asks to send again with what it just told us.
        Anything not made by that peer for this very request raises :class:`AuthorizationError`."""
        found = _ANSWER.fullmatch(header or "")
        with self._lock:
            peer = self._peers.get(sealed.dst)
        if found is None or peer is None:
            raise AuthorizationError(f"the answer from {sealed.dst!r} is not authenticated")
        kind, epoch, counter = found["kind"], found["epoch"], found["counter"]
        wanted = _mac(peer.receive_key, *_answer_parts(kind, sealed.tag, epoch, counter), body)
        if not hmac.compare_digest(wanted, found["mac"]) or int(counter) >= _MAX_COUNTER:
            raise AuthorizationError(f"the answer from {sealed.dst!r} is not authenticated")
        with self._lock:
            if self._peers.get(sealed.dst) is not peer:
                raise AuthorizationError(f"the key of {sealed.dst!r} was replaced")
            peer.proved = "key"
            if kind == "reply":
                return True
            peer.epoch = epoch
            peer.counter = max(peer.counter, int(counter))
            return False

    # -- the receiving side --------------------------------------------
    def admit(self, header: str, body: bytes) -> Admitted:
        """Who sent this body. Raises :class:`AuthorizationError` unless it carries the code of a known node."""
        found = _REQUEST.fullmatch(header)
        with self._lock:
            peer = None if found is None else self._peers.get(found["node"])
        if found is None or peer is None:
            raise AuthorizationError("the request names no node of this cluster")
        parts = (found["epoch"].encode(), found["counter"].encode(), found["nonce"].encode())
        wanted = _mac(peer.receive_key, b"request", *parts, body)
        if not hmac.compare_digest(wanted, found["mac"]):
            raise AuthorizationError(f"the request was not made by node {found['node']!r}")
        counter = int(found["counter"])
        with self._lock:
            if self._peers.get(found["node"]) is not peer:
                raise AuthorizationError(f"the key of {found['node']!r} was replaced")
            fresh = (
                hmac.compare_digest(found["epoch"], peer.my_epoch)
                and 0 < counter < _MAX_COUNTER
                and peer.accept(counter)
            )
            if fresh:
                peer.proved = "key"
            return Admitted(found["node"], wanted, fresh)

    def answer(self, request: Admitted, body: bytes) -> str:
        """The header value for the answer to an admitted request."""
        kind = "reply" if request.fresh else "again"
        with self._lock:
            peer = self._peers.get(request.node)
            if peer is None:
                raise AuthorizationError(f"no public key for node {request.node!r}")
            epoch, newest = peer.my_epoch, str(peer.newest)
        tag = _mac(peer.send_key, *_answer_parts(kind, request.tag, epoch, newest), body)
        return f"{VERSION} {kind} {epoch} {newest} {tag}"


def _answer_parts(kind: str, tag: str, epoch: str, counter: str) -> tuple[bytes, ...]:
    return (kind.encode(), tag.encode(), epoch.encode(), counter.encode())


# ----------------------------------------------------------------------
# the cluster file
# ----------------------------------------------------------------------
def check_nodes(nodes: Mapping[str, str]) -> None:
    """Every id is a name and every public key a key of its own."""
    for node_id, public in nodes.items():
        if not isinstance(node_id, str) or not _ID.fullmatch(node_id):
            raise ConfigError(f"node id {node_id!r} must be 1-128 letters, digits or any of _.:@+-")
        if not isinstance(public, str) or not _PUBLIC.fullmatch(public):
            raise ConfigError(f"node {node_id!r}: public_key must be 64 lower-case hex digits")
    if len(set(nodes.values())) != len(nodes):
        raise ConfigError("two nodes have the same public key: each node needs a key of its own")


def load_nodes(path: str | Path) -> dict[str, str]:
    """The ids and public keys in a cluster file. Anything unexpected in it is an error."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_no_duplicates)
    except (OSError, ValueError, RecursionError) as exc:
        raise ConfigError(f"cannot read cluster file {path}: {exc}") from exc
    if not isinstance(doc, dict) or set(doc) != {"nodes"} or not isinstance(doc["nodes"], list):
        raise ConfigError('a cluster file is {"nodes": [ ... ]}')
    nodes: dict[str, str] = {}
    for entry in doc["nodes"]:
        if not isinstance(entry, dict) or set(entry) != {"id", "public_key"}:
            raise ConfigError(
                "every node in a cluster file has an id and a public_key, nothing else"
            )
        if not isinstance(entry["id"], str):
            raise ConfigError(f"node id {entry['id']!r} is not a string")
        if entry["id"] in nodes:
            raise ConfigError(f"node {entry['id']!r} is in the cluster file twice")
        nodes[entry["id"]] = entry["public_key"]
    check_nodes(nodes)
    return nodes


def save_nodes(path: str | Path, nodes: Mapping[str, str]) -> None:
    """Replace a cluster file in one step. Only its owner may write it: whoever can change it decides who is a node."""
    check_nodes(nodes)
    p = Path(path)
    doc = {"nodes": [{"id": n, "public_key": k} for n, k in nodes.items()]}
    tmp = p.with_name(f".{p.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, indent=2)
            fh.write("\n")
        os.replace(tmp, p)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
