"""Transports that move Raft envelopes between nodes.

Two implementations share one interface:

``InProcessTransport``
    Hands dataclasses directly to a peer's :class:`RaftService`.  Used for tests
    and for a single-process multi-replica deployment.

``HttpTransport``
    Encodes envelopes with :mod:`annex.cluster.wire` and POSTs them to a peer's
    ``/v1/raft/message`` endpoint.  Replies come back in the HTTP response body
    and are fed straight back into the local node, so one round trip carries a
    request and its reply.

A transport is deliberately allowed to *drop* messages: Raft is designed for an
unreliable network, so a failed POST is a dropped packet, never an exception
that propagates into the state machine.
"""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import Protocol

from ..errors import AuthorizationError, ConfigError
from .identity import HEADER, NodeAuth
from .raft import Message, NodeId
from .wire import decode_message, encode_message

log = logging.getLogger("annex.cluster.transport")


class Receiver(Protocol):
    """Anything that can accept an envelope and return replies."""

    def receive(self, message: Message) -> list[Message]: ...


class Transport(ABC):
    """Delivers envelopes and returns any replies to feed back locally."""

    #: this node's key and its peers' public keys, if messages are authenticated per node
    auth: NodeAuth | None = None

    @abstractmethod
    def send(self, messages: Iterable[Message]) -> list[Message]:
        """Deliver ``messages``; return replies for the local node to handle."""

    def close(self) -> None:  # pragma: no cover - default no-op
        return


class InProcessTransport(Transport):
    """Direct hand-off between services living in one process."""

    def __init__(self) -> None:
        self.registry: dict[NodeId, Receiver] = {}
        self.dropped: set[NodeId] = set()
        self.delivered = 0

    def register(self, node_id: NodeId, service: Receiver) -> None:
        self.registry[node_id] = service

    def isolate(self, *node_ids: NodeId) -> None:
        """Simulate a partition: traffic to these nodes is silently dropped."""
        self.dropped.update(node_ids)

    def heal(self) -> None:
        self.dropped.clear()

    def send(self, messages: Iterable[Message]) -> list[Message]:
        replies: list[Message] = []
        for msg in messages:
            target = self.registry.get(msg.dst)
            if target is None or msg.dst in self.dropped or msg.src in self.dropped:
                continue
            self.delivered += 1
            replies.extend(target.receive(msg))
        return replies


class HttpTransport(Transport):
    """POSTs envelopes to peers over HTTP.

    ``peers`` maps node ids to base URLs.  ``client_factory`` exists so the tests
    can inject a FastAPI ``TestClient`` instead of opening real sockets - the
    codec and the endpoint are exercised either way.

    With ``auth`` every message is authenticated as this node's own and every answer
    as the peer's (:mod:`annex.cluster.identity`); the server that mounts the service
    asks the same of its callers.  ``api_key`` is the credential all replicas share,
    for clusters without node keys and for the move to them (``accept_shared``).
    """

    def __init__(
        self,
        peers: dict[NodeId, str],
        *,
        client=None,
        timeout: float = 0.5,
        path: str = "/v1/raft/message",
        api_key: str | None = None,
        auth: NodeAuth | None = None,
    ) -> None:
        self.peers = dict(peers)
        if auth is not None:
            if api_key is not None and not auth.accept_shared:
                raise ConfigError(
                    "with node keys the shared api_key is sent only while accept_shared is on"
                )
            unknown = [p for p in self.peers if not auth.knows(p)]
            if unknown:
                raise ConfigError(
                    f"no public key for {', '.join(sorted(unknown))} in the cluster file"
                )
        self.auth = auth
        self._refused: set[NodeId] = set()
        # peers authenticate like any client: an open Raft endpoint would let anyone forge log entries
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.timeout = timeout
        self.path = path
        self.dropped = 0
        if client is None:  # pragma: no cover - exercised in real deployments
            import httpx

            client = httpx.Client(timeout=timeout)
        self.client = client

    def send(self, messages: Iterable[Message]) -> list[Message]:
        replies: list[Message] = []
        for msg in messages:
            base = self.peers.get(msg.dst)
            if base is None:
                continue
            try:
                answer = self._exchange(f"{base.rstrip('/')}{self.path}", msg)
                if answer is None:
                    self.dropped += 1
                    continue
                for raw in answer.get("replies", []):
                    reply = decode_message(raw)
                    if reply.src != msg.dst or reply.dst != msg.src:
                        raise AuthorizationError(
                            f"{msg.dst} answered with a message from {reply.src} to {reply.dst}"
                        )
                    replies.append(reply)
            except Exception as exc:  # noqa: BLE001 - an unreachable peer is a dropped packet
                self.dropped += 1
                log.debug("raft: dropping message to %s: %s", msg.dst, exc)
        return replies

    def _exchange(self, url: str, msg: Message) -> dict | None:
        """One message and its answer; ``None`` if the peer did not take it."""
        if self.auth is None:
            response = self.client.post(url, json=encode_message(msg), headers=self.headers)
            self._note_refusal(msg.dst, response.status_code)
            return None if response.status_code >= 400 else response.json()
        body = json.dumps(encode_message(msg), separators=(",", ":"), allow_nan=False).encode()
        for _ in range(2):  # the second time only if the peer had to tell us its epoch and counter
            sealed = self.auth.seal(msg.dst, body)
            headers = {**self.headers, "Content-Type": "application/json", HEADER: sealed.header}
            response = self.client.post(url, content=body, headers=headers)
            code = response.headers.get(HEADER)
            if code is None and response.status_code < 400 and self.auth.accept_shared:
                self.auth.note_shared(msg.dst)  # a peer that has no key yet
                return response.json()
            self._note_refusal(msg.dst, response.status_code)
            if code is None and response.status_code >= 400:
                return None
            if self.auth.open_answer(sealed, code, response.content):
                return response.json()
        return None

    def _note_refusal(self, peer: NodeId, status: int) -> None:
        """A peer that refuses this node's credential is a mistake in the configuration, not a lost packet: say so,
        once until it is put right."""
        if status not in (401, 403):
            self._refused.discard(peer)
        elif peer not in self._refused:
            self._refused.add(peer)
            log.warning("raft: %s refuses this node's credential (HTTP %d)", peer, status)

    def close(self) -> None:
        closer = getattr(self.client, "close", None)
        if closer is not None:  # pragma: no branch
            closer()
