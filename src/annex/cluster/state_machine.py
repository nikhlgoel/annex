"""Binding a replicated Raft log to an Annex collection.

A command is a small JSON-serialisable dict; applying it to the local collection
is deterministic, so every replica that applies the same committed prefix ends
up byte-identical.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np

from ..db import Collection
from ..errors import ClusterError


def encode_command(op: str, **kwargs: Any) -> dict:
    """Build a replicable command (vectors become plain lists)."""
    if "vector" in kwargs and kwargs["vector"] is not None:
        kwargs["vector"] = np.asarray(kwargs["vector"], dtype=np.float32).tolist()
    return {"op": op, **kwargs}


class CommandError(ClusterError, ValueError):
    """A replicated command the state machine cannot apply.  Also a ``ValueError``, which is what
    ``apply`` raised for an unknown op before commands were checked up front."""


def _text_or_none(value: Any, what: str) -> None:
    if value is not None and not isinstance(value, str):
        raise CommandError(f"{what} must be a string or null, got {type(value).__name__}")


def _check_document(doc: Any, what: str) -> None:
    """The shape ``upsert`` (and a snapshot's documents) are applied from; the dimension is the
    collection's to check."""
    if not isinstance(doc, dict):
        raise CommandError(f"{what} must be a JSON object")
    if not isinstance(doc.get("id"), str) or not doc["id"]:
        raise CommandError(f"{what}.id must be a non-empty string")
    vector = doc.get("vector")
    if (
        not isinstance(vector, list)
        or not vector
        or not all(
            isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
            for x in vector
        )
    ):
        raise CommandError(f"{what}.vector must be a non-empty list of finite numbers")
    if doc.get("metadata") is not None and not isinstance(doc["metadata"], dict):
        raise CommandError(f"{what}.metadata must be an object or null")
    _text_or_none(doc.get("text"), f"{what}.text")


def _check_ids(ids: Any, what: str) -> None:
    if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
        raise CommandError(f"{what} must be a list of strings")


def check_command(command: Any) -> None:
    """Refuse a replicated command the state machine could not apply.

    A committed entry is applied by every replica, so one that fails to apply is not one replica's
    problem but the whole cluster's: it has to be refused before it reaches a log.  Raises
    :class:`ClusterError`.
    """
    if not isinstance(command, dict):
        raise CommandError(
            f"a replicated command must be a JSON object, got {type(command).__name__}"
        )
    op = command.get("op")
    if op == "upsert":
        _check_document(command, "upsert")
    elif op == "delete":
        if not isinstance(command.get("id"), str):
            raise CommandError("delete.id must be a string")
    elif op == "erase":
        _check_ids(command.get("ids"), "erase.ids")
    elif op != "noop":
        raise CommandError(f"unknown replicated op {op!r}")


def check_snapshot(data: Any) -> None:
    """Refuse a snapshot payload :meth:`CollectionStateMachine.restore` could not read."""
    if data is None:
        return
    if not isinstance(data, dict):
        raise CommandError(f"a snapshot must be a JSON object or null, got {type(data).__name__}")
    documents = data.get("documents", [])
    if not isinstance(documents, list):
        raise CommandError("snapshot.documents must be a list")
    for doc in documents:
        _check_document(doc, "snapshot document")
    _check_ids(data.get("erased", []), "snapshot.erased")
    applied = data.get("applied", 0)
    if isinstance(applied, bool) or not isinstance(applied, int) or applied < 0:
        raise CommandError("snapshot.applied must be a non-negative integer")


class CollectionStateMachine:
    """Applies committed commands to a local :class:`Collection` replica."""

    def __init__(self, collection: Collection) -> None:
        self.collection = collection
        self.applied = 0
        #: digests of every id erased through the log, shipped with snapshots so a replica that
        #: catches up by snapshot also erases what it held from before (ids are never shipped)
        self.erased: set[str] = set()
        #: committed upserts that could not be applied (the wrong dimension) and were skipped: every replica skips
        #: the same ones, because the check depends only on the command and the collection's fixed dimension
        self.rejected = 0

    def _digest(self, doc_id: str) -> str:
        return hashlib.sha256(
            f"annex-erasure-v1|{self.collection.name}|{doc_id}".encode()
        ).hexdigest()

    def __call__(self, command: dict) -> None:
        self.apply(command)

    def validate(self, command: Any) -> None:
        """Refuse a command this replica's collection could not apply (pass as ``RaftNode(validate_fn=...)``).

        The shape is :func:`check_command`'s; the vector's length is the collection's dimension, which only the
        state machine knows.
        """
        check_command(command)
        if command.get("op") == "upsert" and len(command["vector"]) != self.collection.config.dim:
            raise CommandError(
                f"upsert.vector has {len(command['vector'])} numbers, the collection holds "
                f"{self.collection.config.dim}-dimensional vectors"
            )

    # -- snapshot / restore -------------------------------------------
    def snapshot(self) -> dict:
        """Serialise every live document - the payload of ``InstallSnapshot``."""
        docs = []
        for doc_id in sorted(self.collection._current):  # noqa: SLF001 - same package
            hit = self.collection.get(doc_id, include_vector=True)
            if hit is None or hit.vector is None:
                continue
            docs.append(
                {
                    "id": hit.id,
                    "vector": np.asarray(hit.vector, dtype=np.float32).tolist(),
                    "metadata": hit.metadata,
                    "text": hit.text,
                }
            )
        return {"documents": docs, "applied": self.applied, "erased": sorted(self.erased)}

    def restore(self, snapshot: dict | None) -> None:
        """Replace local state with a snapshot shipped by the leader.

        Everything held locally that the snapshot does not hold, and every local version of an id
        the cluster erased, is erased (not deleted): a replica catching up must not keep bytes
        the rest of the cluster removed.
        """
        if not snapshot:
            return
        coll = self.collection
        self.erased |= set(snapshot.get("erased", []))
        keep = {doc["id"] for doc in snapshot.get("documents", [])}
        held = coll._traced_ids()  # noqa: SLF001 - same package
        gone = [d for d in held if d not in keep or self._digest(d) in self.erased]
        if gone:
            coll.erase_many(gone)
        for doc in snapshot.get("documents", []):
            if len(doc["vector"]) != coll.config.dim:
                self.rejected += 1  # the same rule as a committed upsert: skipped, never raised
                continue
            self.collection.upsert(
                doc["id"],
                np.asarray(doc["vector"], dtype=np.float32),
                doc.get("metadata") or {},
                doc.get("text"),
            )
        self.collection.vacuum()
        self.applied = int(snapshot.get("applied", self.applied))

    def apply(self, command: dict) -> None:
        check_command(command)
        op = command.get("op")
        if op == "upsert" and len(command["vector"]) != self.collection.config.dim:
            self.rejected += (
                1  # committed, so every replica must treat it alike: as a command that does nothing
            )
        elif op == "upsert":
            self.collection.upsert(
                command["id"],
                np.asarray(command["vector"], dtype=np.float32),
                command.get("metadata") or {},
                command.get("text"),
            )
        elif op == "delete":
            self.collection.delete(command["id"])
        elif op == "erase":
            self.collection.erase_many(command["ids"])
            self.erased |= {self._digest(d) for d in command["ids"]}
        elif op == "noop":
            pass
        self.applied += 1
