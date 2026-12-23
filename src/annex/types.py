"""Core value types shared across the engine.

The engine is deliberately built around a handful of small, immutable value
objects.  Everything on the hot path (vectors, distance matrices) is a raw
``numpy`` array; everything on the control path is a frozen dataclass.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

import numpy as np

VectorLike = Any  # np.ndarray | Sequence[float]
Metadata = dict[str, Any]

#: Sequence numbers are the engine's logical clock. Every mutation bumps it.
Seq = int
DocId = str


class Metric(str, Enum):
    """Supported vector similarity metrics."""

    COSINE = "cosine"
    L2 = "l2"
    DOT = "dot"

    @property
    def normalizes(self) -> bool:
        """Whether vectors are L2-normalised at ingest for this metric."""
        return self is Metric.COSINE


class IndexKind(str, Enum):
    FLAT = "flat"
    HNSW = "hnsw"
    HNSW_PQ = "hnsw_pq"


@dataclass(frozen=True, slots=True)
class Record:
    """A stored document: id, vector, metadata, optional raw text."""

    id: DocId
    vector: np.ndarray
    metadata: Metadata = field(default_factory=dict)
    text: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise ValueError("record id must be a non-empty string")


@dataclass(frozen=True, slots=True)
class Hit:
    """A single search result."""

    id: DocId
    score: float
    metadata: Metadata = field(default_factory=dict)
    text: str | None = None
    vector: np.ndarray | None = None
    #: the version of the record: the writing scope's own serial for a scoped record, else the sequence number of the
    #: write that produced it; pass it back as ``if_version``
    version: int | None = None

    def as_dict(self) -> dict[str, Any]:
        out = {
            "id": self.id,
            "score": float(self.score),
            "metadata": self.metadata,
            "text": self.text,
        }
        if self.version is not None:
            out["version"] = self.version
        return out


@dataclass(frozen=True, slots=True)
class ErasureReceipt:
    """What an erasure removed, how it was checked, and what the engine cannot reach (R19)."""

    seq: int  # log position of the erasure
    documents: int  # requested ids that had any trace in the engine
    versions: int  # stored versions removed: current, held for snapshots, retired from the index
    stage: str  # "purged": memory, log and every file rewritten and scanned; "applied": scan failed
    verified: bool  # the post-purge scan found none of the erased bytes in any file of the store
    files_rewritten: int
    files_shredded: int
    redacted_snapshots: int  # open snapshots that could see an erased version and no longer do
    derived: dict[str, str] = field(
        default_factory=dict
    )  # models built from the data, and their state
    residual: tuple[str, ...] = ()  # copies this engine cannot reach, stated rather than implied
    residual_files: tuple[
        str, ...
    ] = ()  # files the scan still found erased bytes in (empty when verified)
    derived_records_erased: int = 0  # erased because they were made from the requested ones (R27)
    promoted_copies_erased: int = 0  # erased because they were copies of one of these

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class BatchResult:
    """The answers to many queries at once (:meth:`Collection.search_many`): compact, with no metadata or text.

    ``ids[i]``, ``scores[i]`` and ``versions[i]`` are the hits of query ``i``, best first, exactly what
    ``search(queries[i], k=k)`` returns (same ids, same scores, same order); fetch a row's metadata with ``get``.
    """

    ids: list[list[DocId]]
    scores: list[list[float]]
    versions: list[list[int | None]]
    took_ms: float = 0.0
    plan: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.ids)


@dataclass(frozen=True, slots=True)
class SearchResult:
    """Result set plus the observability payload the planner produced."""

    hits: list[Hit]
    took_ms: float = 0.0
    candidates_scanned: int = 0
    plan: dict[str, Any] = field(default_factory=dict)
    certificate: dict[str, Any] | None = None  # set by ``search(..., certify=True)``
    bundle: dict[str, Any] | None = None  # set by ``search(..., certify=True, bundle=True)``

    def __iter__(self):  # pragma: no cover - trivial
        return iter(self.hits)

    def __len__(self) -> int:
        return len(self.hits)

    def __getitem__(self, i: int) -> Hit:
        return self.hits[i]

    def ids(self) -> list[DocId]:
        return [h.id for h in self.hits]
