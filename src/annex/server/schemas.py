"""Pydantic request/response models for the HTTP API."""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import BaseModel, Field, field_validator

FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]


class CreateCollectionRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=64)
    dim: int = Field(..., ge=1, le=16384)
    metric: str = "cosine"
    index: str = "hnsw"
    enable_text_index: bool = True
    #: R23 (authority mode): existing ids cannot be overwritten, only superseded
    immutable: bool = False

    @field_validator("metric")
    @classmethod
    def _metric(cls, v: str) -> str:
        if v not in ("cosine", "l2", "dot"):
            raise ValueError("metric must be one of cosine, l2, dot")
        return v

    @field_validator("index")
    @classmethod
    def _index(cls, v: str) -> str:
        if v not in ("flat", "hnsw", "hnsw_pq"):
            raise ValueError("index must be one of flat, hnsw, hnsw_pq")
        return v


class DocumentIn(BaseModel):
    id: str = Field(..., min_length=1)
    vector: list[float]
    metadata: dict[str, Any] = Field(default_factory=dict)
    text: str | None = None
    #: compare-and-set: apply only if the document is at this version (0: only if absent)
    if_version: int | None = Field(None, ge=0)
    #: the scope this document belongs to (authority mode); defaults to the principal's only one
    scope: str | None = Field(None, max_length=128)
    #: R22 source class: observed, told, inferred or summarised; defaults to inferred
    source: str | None = Field(None, max_length=16)
    #: R24 event time, RFC 3339 with an explicit offset or Z (authority mode)
    time: str | None = Field(None, max_length=40)
    #: R27 (authority mode): the records an inferred or summarised one was made from, as ``{"id", "version"}`` objects,
    #: with the ``"scope"`` if it is another; erasing any of them erases this record. ``version`` is the one a hit
    #: reported (409 if the record has changed since), or ``"new"`` for a record that the same request writes
    derived_from: list[str | dict[str, str | int]] | None = Field(None, max_length=100)


class UpsertRequest(BaseModel):
    documents: list[DocumentIn] = Field(..., min_length=1, max_length=10_000)


class EraseRequest(BaseModel):
    ids: list[str] = Field(..., min_length=1, max_length=10_000)
    refit_models: bool = True
    scope: str | None = Field(None, max_length=128)


class PromoteRequest(BaseModel):
    id: str = Field(..., min_length=1)
    from_scope: str = Field(..., max_length=128)
    to_scope: str = Field(..., max_length=128)
    #: the version that was read; 409 if the record has been replaced since
    version: int | None = Field(None, ge=1, strict=True)


class SupersedeRequest(BaseModel):
    #: the record being corrected, and its scope (defaults to the document's scope or the caller's)
    old_id: str = Field(..., min_length=1)
    old_scope: str | None = Field(None, max_length=128)
    #: the correction: a new id, written into the old record's scope
    document: DocumentIn


class UsedRequest(BaseModel):
    #: R25: records of one scope that the caller used, and the session they were used in
    ids: list[str] = Field(..., min_length=1, max_length=100)
    session: str = Field(..., min_length=1, max_length=128)
    scope: str | None = Field(None, max_length=128)


class UpsertResponse(BaseModel):
    upserted: int
    #: the collection's commit sequence number; ``None`` for a scoped caller, to whom it would show other scopes' writes
    seq: int | None = None


class SearchRequest(BaseModel):
    vector: list[float] | None = None
    text: str | None = Field(None, max_length=1 << 16)
    k: int = Field(10, ge=1, le=1000)
    filter: dict[str, Any] | None = None
    #: limit the search to some of the scopes the caller may read (authority mode)
    scopes: list[str] | None = Field(None, min_length=1, max_length=1000)
    #: limit the search to some R22 source classes (authority mode)
    sources: list[str] | None = Field(None, min_length=1, max_length=4)
    #: R24 event-time range [time_from, time_to) (authority mode); either bound may be omitted
    time_from: str | None = Field(None, max_length=40)
    time_to: str | None = Field(None, max_length=40)
    #: R23 (authority mode): the memory as it stood at this instant (RFC 3339 with an offset)
    as_of: str | None = Field(None, max_length=40)
    #: R23 (authority mode): also search superseded versions
    include_superseded: bool = False
    #: R25 (authority mode): weight of the caller's own activation prior in the ranking, 0 to 1;
    #: 0 is the exact similarity ranking; the principal's ``max_k`` bounds the records it reranks
    prior_weight: float = Field(0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    ef: int | None = Field(None, ge=1, le=4096)
    weights: list[FiniteFloat] = Field(
        default_factory=lambda: [1.0, 1.0], min_length=2, max_length=2
    )
    include_vectors: bool = False
    explain: bool = True
    #: answer exactly and return a certificate that ``/verify`` (or tools/verify_certificate.py) can check; a vector
    #: query, a text query or both; for a scoped caller it covers the rows that caller may read
    certify: bool = False
    #: with ``certify``: also return a self-contained proof bundle (every row of the scope) for
    #: ``tools/verify_certificate.py``; large, so opt-in
    bundle: bool = False
    #: with ``bundle``: the bundle's vectors as base64 of their float32 bytes, about a quarter of the size
    compact: bool = False
    strict: bool = (
        False  # unknown fields, type and case mismatches become 400s instead of diagnostics
    )

    @field_validator("text")
    @classmethod
    def _at_least_one(cls, v, info):
        return v


class HitOut(BaseModel):
    id: str
    score: float
    metadata: dict[str, Any] = Field(default_factory=dict)
    text: str | None = None
    vector: list[float] | None = None
    version: int | None = None
    #: authority mode: who wrote it, where, and who promoted it
    provenance: dict[str, Any] | None = None
    #: R25, present when the search used prior_weight > 0: the search's own score, and the
    #: caller's activation prior of the record (null if never used); ``score`` is then combined
    similarity: float | None = None
    prior: float | None = None


#: most queries in one batch request; the body limit (32 MiB by default) and the engine's dimension limit bound the rest
MAX_BATCH_QUERIES = 1000


class SearchManyRequest(BaseModel):
    """A batch of vector queries answered on one snapshot (``Collection.search_many``)."""

    vectors: list[list[FiniteFloat]] = Field(min_length=1, max_length=MAX_BATCH_QUERIES)
    k: int = Field(10, ge=1, le=1000)
    filter: dict[str, Any] | None = None
    ef: int | None = Field(None, ge=1, le=4096)
    #: authority mode, as for ``SearchRequest``: some of the scopes the caller may read, source classes, an event-time
    #: range, a view of the memory as it stood at an instant, superseded versions too
    scopes: list[str] | None = Field(None, min_length=1, max_length=1000)
    sources: list[str] | None = Field(None, min_length=1, max_length=4)
    time_from: str | None = Field(None, max_length=40)
    time_to: str | None = Field(None, max_length=40)
    as_of: str | None = Field(None, max_length=40)
    include_superseded: bool = False


class SearchManyResponse(BaseModel):
    ids: list[list[str]]
    scores: list[list[float]]
    versions: list[list[int | None]]
    took_ms: float
    plan: dict[str, Any] = Field(default_factory=dict)


class SearchResponse(BaseModel):
    hits: list[HitOut]
    took_ms: float
    candidates_scanned: int
    plan: dict[str, Any] = Field(default_factory=dict)
    certificate: dict[str, Any] | None = None
    bundle: dict[str, Any] | None = None


class VerifyRequest(BaseModel):
    certificate: dict[str, Any]
    vector: list[FiniteFloat] | None = None  # absent for a text-only claim
    #: public keys (hex) the certificate must be signed by; absent: the signature, if any, proves integrity only
    trusted_keys: list[str] | None = None


class ErrorResponse(BaseModel):
    error: str
    detail: str
