"""FastAPI application factory.

Endpoints are versioned under ``/v1``.  Everything the engine can do locally is
reachable over HTTP, including ``EXPLAIN``-style query plans, snapshots stats
and maintenance operations.

Authentication is an optional bearer token (``ANNEX_API_KEY``); when the
variable is unset the server runs open, which is the right default for a local
embedded deployment and the wrong one for anything else - the startup log says
so explicitly.
"""

from __future__ import annotations

import hmac
import logging
import os
import time
import uuid
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse

from .. import __version__
from ..cluster.service import RaftService
from ..cluster.wire import decode_message, encode_message
from ..db import Database
from ..errors import AnnexError, ConfigError, ConflictError, NotFoundError, QueryError, SchemaError
from .schemas import (
    CreateCollectionRequest,
    EraseRequest,
    HitOut,
    SearchRequest,
    SearchResponse,
    UpsertRequest,
    UpsertResponse,
)

log = logging.getLogger("annex.server")

_STATUS = {
    NotFoundError: 404,
    ConfigError: 400,
    SchemaError: 400,
    QueryError: 400,
    ConflictError: 409,
}


_LOOPBACK = {"127.0.0.1", "::1", "localhost", "testclient"}


def create_app(
    db: Database,
    *,
    api_key: str | None = None,
    raft: RaftService | None = None,
    allow_unauthenticated: bool = False,
) -> FastAPI:
    """Build an ASGI app serving ``db``.

    Passing ``raft`` mounts the replication endpoint, turning this process into a
    cluster member: peers POST Raft envelopes to ``/v1/raft/message`` and the
    replies ride back in the response body.

    Without an API key the app runs in *protected mode*: it answers only clients on
    the loopback interface, unless ``allow_unauthenticated`` says otherwise.
    """
    app = FastAPI(
        title="Annex",
        version=__version__,
        description="Embedded, transactional, vector-native search engine.",
    )
    app.state.db = db
    app.state.api_key = api_key or os.getenv("ANNEX_API_KEY")
    protected = not app.state.api_key and not allow_unauthenticated
    if not app.state.api_key:
        log.warning(
            "ANNEX_API_KEY is unset - "
            + (
                "only loopback clients are served"
                if protected
                else "the API is open to anyone who can reach it"
            )
        )

    def require_auth(request: Request, authorization: str | None = Header(default=None)) -> None:
        expected = app.state.api_key
        if not expected:
            host = request.client.host if request.client else ""
            if protected and host not in _LOOPBACK:
                raise HTTPException(
                    status_code=403,
                    detail="no API key is configured, so only loopback clients are served; "
                    "set ANNEX_API_KEY (or allow_unauthenticated)",
                )
            return
        presented = (authorization or "").encode()
        if not hmac.compare_digest(presented, f"Bearer {expected}".encode()):
            raise HTTPException(status_code=401, detail="invalid or missing bearer token")

    auth = [Depends(require_auth)]

    # -- middleware ----------------------------------------------------
    @app.middleware("http")
    async def observability(request: Request, call_next):
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        started = time.perf_counter()
        response = await call_next(request)
        response.headers["x-request-id"] = request_id
        response.headers["x-response-time-ms"] = f"{(time.perf_counter() - started) * 1000:.2f}"
        return response

    @app.exception_handler(AnnexError)
    async def engine_error(_request: Request, exc: AnnexError):
        status = next((s for t, s in _STATUS.items() if isinstance(exc, t)), 500)
        return JSONResponse(
            status_code=status,
            content={"error": type(exc).__name__, "detail": str(exc)},
        )

    def collection(name: str):
        try:
            return db.open_collection(name)
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    # -- routes --------------------------------------------------------
    @app.get("/health", tags=["ops"])
    def health() -> dict[str, Any]:
        return {"status": "ok", "version": __version__, "collections": db.list_collections()}

    @app.get("/v1/stats", tags=["ops"], dependencies=auth)
    def stats() -> dict[str, Any]:
        return db.stats()

    @app.get("/v1/collections", tags=["collections"], dependencies=auth)
    def list_collections() -> dict[str, Any]:
        return {"collections": db.list_collections()}

    @app.post("/v1/collections", status_code=201, tags=["collections"], dependencies=auth)
    def create_collection(body: CreateCollectionRequest) -> dict[str, Any]:
        coll = db.create_collection(
            body.name,
            body.dim,
            metric=body.metric,
            index=body.index,
            enable_text_index=body.enable_text_index,
        )
        return coll.stats()

    @app.get("/v1/collections/{name}", tags=["collections"], dependencies=auth)
    def get_collection(name: str) -> dict[str, Any]:
        return collection(name).stats()

    @app.delete("/v1/collections/{name}", status_code=204, tags=["collections"], dependencies=auth)
    def drop_collection(name: str) -> None:
        db.drop_collection(name)

    @app.post(
        "/v1/collections/{name}/documents",
        response_model=UpsertResponse,
        tags=["documents"],
        dependencies=auth,
    )
    def upsert(name: str, body: UpsertRequest) -> UpsertResponse:
        coll = collection(name)
        count = coll.upsert_many(
            {
                "id": d.id,
                "vector": d.vector,
                "metadata": d.metadata,
                "text": d.text,
                "if_version": d.if_version,
            }
            for d in body.documents
        )
        return UpsertResponse(upserted=count, seq=coll.current_seq)

    @app.get(
        "/v1/collections/{name}/documents/{doc_id:path}", tags=["documents"], dependencies=auth
    )
    def get_document(name: str, doc_id: str, include_vector: bool = False) -> dict[str, Any]:
        hit = collection(name).get(doc_id, include_vector=include_vector)
        if hit is None:
            raise HTTPException(status_code=404, detail=f"no such document: {doc_id}")
        payload = hit.as_dict()
        if include_vector and hit.vector is not None:
            payload["vector"] = hit.vector.tolist()
        return payload

    @app.delete(
        "/v1/collections/{name}/documents/{doc_id:path}",
        status_code=204,
        tags=["documents"],
        dependencies=auth,
    )
    def delete_document(name: str, doc_id: str, if_version: int | None = None) -> None:
        if not collection(name).delete(doc_id, if_version=if_version):
            raise HTTPException(status_code=404, detail=f"no such document: {doc_id}")

    @app.post("/v1/collections/{name}/erase", tags=["documents"], dependencies=auth)
    def erase(name: str, body: EraseRequest) -> dict[str, Any]:
        """Erase documents and every copy the engine holds; returns the erasure receipt.

        Ids travel in the body, never in the path, so no client library can rewrite them.
        """
        receipt = collection(name).erase_many(body.ids, refit_models=body.refit_models)
        return receipt.as_dict()

    @app.post(
        "/v1/collections/{name}/search",
        response_model=SearchResponse,
        tags=["search"],
        dependencies=auth,
    )
    def search(name: str, body: SearchRequest) -> SearchResponse:
        if body.vector is None and not body.text:
            raise HTTPException(status_code=400, detail="supply 'vector', 'text' or both")
        result = collection(name).search(
            body.vector,
            text=body.text,
            k=body.k,
            filter=body.filter,
            ef=body.ef,
            weights=body.weights,
            include_vectors=body.include_vectors,
            explain=body.explain,
            strict=body.strict,
        )
        return SearchResponse(
            hits=[
                HitOut(
                    id=h.id,
                    score=h.score,
                    metadata=h.metadata,
                    text=h.text,
                    vector=None if h.vector is None else h.vector.tolist(),
                    version=h.version,
                )
                for h in result.hits
            ],
            took_ms=result.took_ms,
            candidates_scanned=result.candidates_scanned,
            plan=result.plan,
        )

    @app.post("/v1/collections/{name}/vacuum", tags=["maintenance"], dependencies=auth)
    def vacuum(name: str) -> dict[str, int]:
        return {"reclaimed": collection(name).vacuum()}

    @app.post("/v1/collections/{name}/rebuild", tags=["maintenance"], dependencies=auth)
    def rebuild(name: str) -> dict[str, Any]:
        coll = collection(name)
        coll.rebuild_index()
        return coll.stats()

    @app.post("/v1/collections/{name}/flush", tags=["maintenance"], dependencies=auth)
    def flush(name: str) -> dict[str, Any]:
        coll = collection(name)
        coll.flush()
        return coll.stats()["storage"]

    # -- replication ---------------------------------------------------
    if raft is not None:
        app.state.raft = raft

        @app.post("/v1/raft/message", tags=["cluster"], dependencies=auth)
        def raft_message(envelope: dict[str, Any]) -> dict[str, Any]:
            """Accept one Raft envelope and return the replies it produced."""
            message = decode_message(envelope)
            if message.dst != raft.id:
                raise HTTPException(
                    status_code=421, detail=f"envelope addressed to {message.dst}, not {raft.id}"
                )
            return {"replies": [encode_message(m) for m in raft.receive(message)]}

        @app.get("/v1/raft/status", tags=["cluster"], dependencies=auth)
        def raft_status() -> dict[str, Any]:
            return raft.state()

        @app.post("/v1/raft/members/{node_id}", tags=["cluster"], dependencies=auth)
        def raft_add(node_id: str) -> dict[str, Any]:
            index = raft.add_server(node_id)
            return {"appended_at": index, **raft.state()}

        @app.delete("/v1/raft/members/{node_id}", tags=["cluster"], dependencies=auth)
        def raft_remove(node_id: str) -> dict[str, Any]:
            index = raft.remove_server(node_id)
            return {"appended_at": index, **raft.state()}

        @app.post("/v1/raft/compact", tags=["cluster"], dependencies=auth)
        def raft_compact() -> dict[str, Any]:
            return {"discarded": raft.compact(), **raft.state()}

    return app


def create_default_app() -> FastAPI:
    """Factory for ``uvicorn annex.server.app:create_default_app --factory``."""
    logging.basicConfig(level=os.getenv("ANNEX_LOG_LEVEL", "INFO"))
    return create_app(Database(os.getenv("ANNEX_DATA_DIR", ".annex-data")))
