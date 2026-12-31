"""FastAPI application factory.

Endpoints are versioned under ``/v1``.  Everything the engine can do locally is
reachable over HTTP, including ``EXPLAIN``-style query plans, snapshots stats
and maintenance operations.

Authentication is a bearer token (``ANNEX_API_KEY``). Without one the server runs
in *protected mode* and serves only requests that provably come from this machine:
a loopback peer address, a loopback ``Host`` (no DNS rebinding), a loopback
``Origin`` if any (no cross-site browser requests) and no proxy headers (a local
reverse proxy would otherwise relay the whole network). Request bodies are capped
(``ANNEX_MAX_BODY_BYTES``, 32 MiB by default) in every mode. One collection may have only a share of the worker
threads busy at once (``ANNEX_MAX_INFLIGHT_PER_COLLECTION``, three quarters of the pool by default): the
handlers are synchronous, so requests parked on a held collection lock (a long erasure, rebuild or verify)
would otherwise take every worker and stall the other collections and ``/health`` (limit L32).
"""

from __future__ import annotations

import hmac
import ipaddress
import json
import logging
import math
import os
import re
import time
import uuid
from typing import Any

import anyio.to_thread
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.exception_handlers import http_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .. import __version__
from ..authority import Authority, Principal, RateLimiter, open_scoped
from ..cluster.identity import HEADER as NODE_AUTH_HEADER
from ..cluster.service import RaftService
from ..cluster.wire import decode_message, encode_message
from ..db import Database
from ..errors import (
    AnnexError,
    AuthorizationError,
    ClusterError,
    ConfigError,
    ConflictError,
    NotFoundError,
    QueryError,
    QuotaExceeded,
    RateLimited,
    SchemaError,
)
from .schemas import (
    CreateCollectionRequest,
    EraseRequest,
    HitOut,
    PromoteRequest,
    SearchManyRequest,
    SearchManyResponse,
    SearchRequest,
    SearchResponse,
    SupersedeRequest,
    UpsertRequest,
    UpsertResponse,
    UsedRequest,
    VerifyRequest,
)

log = logging.getLogger("annex.server")

_STATUS = {
    NotFoundError: 404,
    ConfigError: 400,
    SchemaError: 400,
    QueryError: 400,
    ConflictError: 409,
    ClusterError: 400,
    AuthorizationError: 403,
    RateLimited: 429,
    QuotaExceeded: 429,  # no Retry-After: a full quota does not heal with time
}


MAX_BODY_BYTES = 32 << 20
_LOCAL_NAMES = {"localhost"}
#: headers a reverse proxy adds; a request carrying one was relayed, so its peer address says nothing
_PROXY_HEADERS = ("forwarded", "x-forwarded-for", "x-forwarded-host", "x-real-ip", "via")


def _is_loopback(host: str) -> bool:
    """True for a loopback IP literal (127.0.0.0/8, ::1) or the name localhost."""
    host = host.strip().lower().rstrip(".")
    if host in _LOCAL_NAMES:
        return True
    try:
        ip = ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        return False
    # a dual-stack socket reports a local IPv4 client as ::ffff:127.0.0.1; not every Python
    # version counts that as loopback, so check the mapped address explicitly
    mapped = getattr(ip, "ipv4_mapped", None)
    return ip.is_loopback or (mapped is not None and mapped.is_loopback)


def _hostname(authority: str) -> str:
    """The host part of a Host header or URL authority: 'a:1' -> 'a', '[::1]:2' -> '::1'."""
    authority = authority.strip()
    if authority.startswith("["):
        return authority[1 : authority.find("]")] if "]" in authority else authority
    return authority.rsplit(":", 1)[0] if authority.count(":") == 1 else authority


def _local_refusal(request: Request) -> str | None:
    """Why a request cannot be trusted as coming from this machine, or None."""
    peer = request.client.host if request.client else ""
    if not _is_loopback(peer):
        return "peer is not on the loopback interface"
    present = [h for h in _PROXY_HEADERS if h in request.headers]
    if present:
        return f"request was relayed by a proxy ({', '.join(present)})"
    if not _is_loopback(_hostname(request.headers.get("host", ""))):
        return "Host header is not a loopback name (possible DNS rebinding)"
    origin = request.headers.get("origin")
    if origin is not None:
        authority = origin.split("://", 1)[-1].split("/", 1)[0]
        if not _is_loopback(_hostname(authority)):
            return "Origin is a foreign site (cross-site browser request)"
    return None


def _envelope(body: bytes) -> Any:
    """The JSON of a Raft message, parsed only once its sender is known."""
    try:
        return json.loads(body)
    except (ValueError, RecursionError) as exc:
        raise ClusterError("a Raft message must be a JSON object") from exc


class BodyLimit:
    """Refuse request bodies over ``limit`` bytes (413), declared or streamed."""

    def __init__(self, app: ASGIApp, limit: int) -> None:
        self.app, self.limit = app, limit

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        declared = dict(scope.get("headers", [])).get(b"content-length")
        if declared is not None and (not declared.isdigit() or int(declared) > self.limit):
            response = JSONResponse(
                status_code=413,
                content={"error": "PayloadTooLarge", "detail": f"body exceeds {self.limit} bytes"},
            )
            await response(scope, receive, send)
            return
        seen = 0

        async def limited() -> Message:
            nonlocal seen
            message = await receive()
            if message["type"] == "http.request":
                seen += len(message.get("body", b""))
                if seen > self.limit:
                    raise HTTPException(status_code=413, detail=f"body exceeds {self.limit} bytes")
            return message

        await self.app(scope, limited, send)


_COLLECTION_PATH = re.compile(r"^/v1/collections/([^/]+)")
_POOL_SHARE = (3, 4)  # a collection may keep this fraction of the worker pool busy


class AdmissionGate:
    """How many requests for each collection are in flight, and how many one collection may have.

    The count is touched only on the event loop, between two awaits, so it needs no lock.
    """

    def __init__(self, cap: int | None = None) -> None:
        if cap is None and (raw := os.getenv("ANNEX_MAX_INFLIGHT_PER_COLLECTION")):
            try:
                cap = int(raw)
            except ValueError:
                cap = 0
            if cap < 1:
                raise ConfigError(
                    f"ANNEX_MAX_INFLIGHT_PER_COLLECTION must be a whole number of at least 1, got {raw!r}"
                )
        elif cap is not None and cap < 1:
            raise ConfigError(f"max_inflight_per_collection must be at least 1, got {cap}")
        self._explicit = cap
        self._in_flight: dict[str, int] = {}

    def cap(self) -> int:
        """The most requests one collection may have in flight. Without a setting, three quarters of the worker pool
        (read from the running event loop), and never fewer than one."""
        if self._explicit is not None:
            return self._explicit
        workers = int(anyio.to_thread.current_default_thread_limiter().total_tokens)
        return max(1, workers * _POOL_SHARE[0] // _POOL_SHARE[1])

    def in_flight(self, name: str) -> int:
        return self._in_flight.get(name, 0)

    def enter(self, name: str) -> bool:
        n = self._in_flight.get(name, 0)
        if n >= self.cap():
            return False
        self._in_flight[name] = n + 1
        return True

    def leave(self, name: str) -> None:
        left = self._in_flight.get(name, 1) - 1
        if left > 0:
            self._in_flight[name] = left
        else:
            self._in_flight.pop(name, None)


class Admission:
    """Refuse (503, Retry-After) a request for a collection that already has its share of the workers busy."""

    def __init__(self, app: ASGIApp, gate: AdmissionGate) -> None:
        self.app, self.gate = app, gate

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        match = _COLLECTION_PATH.match(scope["path"]) if scope["type"] == "http" else None
        if match is None:
            await self.app(scope, receive, send)
            return
        name = match.group(1)
        if not self.gate.enter(name):
            response = JSONResponse(
                status_code=503,
                headers={"Retry-After": "1"},
                content={
                    "error": "Busy",
                    "detail": f"collection {name!r} already has {self.gate.cap()} requests in progress; retry shortly",
                },
            )
            await response(scope, receive, send)
            return
        try:
            await self.app(scope, receive, send)
        finally:
            self.gate.leave(name)


def create_app(
    db: Database,
    *,
    api_key: str | None = None,
    raft: RaftService | None = None,
    allow_unauthenticated: bool = False,
    max_body_bytes: int | None = None,
    authority: Authority | None = None,
    limiter: RateLimiter | None = None,
    max_inflight_per_collection: int | None = None,
) -> FastAPI:
    """Build an ASGI app serving ``db``.

    Passing ``raft`` mounts the replication endpoint, turning this process into a
    cluster member: peers POST Raft envelopes to ``/v1/raft/message`` and the
    replies ride back in the response body. If the service's transport has node keys
    (``HttpTransport(auth=...)``) that endpoint accepts a message only from the node it
    names, proved by that node's key; no other credential opens it.

    Without an API key the app runs in *protected mode*: it answers only clients on
    the loopback interface, unless ``allow_unauthenticated`` says otherwise.

    With an ``authority`` (a principals file, or ``ANNEX_PRINCIPALS``) every request names a
    principal by its key, documents belong to scopes, and what a caller reads, writes, erases or
    promotes is limited to the scopes that principal holds (PROVE R20, ``annex.authority``), and
    by the principal's optional ``limits`` (request and write rates, record quota, largest k).
    """
    key_file = os.environ.get("ANNEX_SIGNING_KEY_FILE")
    if key_file and db.signing_key is None:
        from ..signing import load_or_create

        db.signing_key = load_or_create(key_file)  # certificates this server returns are signed
    app = FastAPI(
        title="Annex",
        version=__version__,
        description="Embedded, transactional, vector-native search engine.",
    )
    app.state.db = db
    if authority is None and os.getenv("ANNEX_PRINCIPALS"):
        authority = Authority.load(os.environ["ANNEX_PRINCIPALS"])
    if authority is not None and (api_key or os.getenv("ANNEX_API_KEY")):
        raise ConfigError("use ANNEX_API_KEY or a principals file, not both")
    app.state.authority = authority
    limiter = limiter or RateLimiter()
    limit = max_body_bytes or int(os.getenv("ANNEX_MAX_BODY_BYTES", str(MAX_BODY_BYTES)))
    app.add_middleware(BodyLimit, limit=limit)
    gate = AdmissionGate(max_inflight_per_collection)
    app.state.admission = gate
    app.add_middleware(Admission, gate=gate)
    app.state.api_key = api_key or os.getenv("ANNEX_API_KEY")
    protected = not app.state.api_key and not allow_unauthenticated
    if authority is not None:
        log.info("authority mode: %d principals; documents are scoped", len(authority.principals()))
    elif not app.state.api_key:
        log.warning(
            "ANNEX_API_KEY is unset - "
            + (
                "only loopback clients are served"
                if protected
                else "the API is open to anyone who can reach it"
            )
        )

    def retry_later(exc: RateLimited) -> HTTPException:
        return HTTPException(
            status_code=429,
            detail=str(exc),
            headers={"Retry-After": str(max(1, math.ceil(exc.retry_after)))},
        )

    def throttle(principal: Principal, kind: str, n: int = 1) -> None:
        try:
            limiter.charge(principal, kind, n)
        except RateLimited as exc:
            raise retry_later(exc) from exc

    def charge_batch(principal: Principal, queries: int) -> None:
        try:
            limiter.charge_batch(principal, queries)  # the same account as the MCP batch tool
        except RateLimited as exc:
            raise retry_later(exc) from exc

    def require_auth(
        request: Request, authorization: str | None = Header(default=None)
    ) -> Principal | None:
        if authority is not None:
            token = (
                authorization[7:] if authorization and authorization.startswith("Bearer ") else None
            )
            principal = authority.authenticate(token)
            if principal is None:
                raise HTTPException(status_code=401, detail="invalid or missing bearer token")
            throttle(principal, "requests")
            return principal
        expected = app.state.api_key
        if not expected:
            reason = _local_refusal(request) if protected else None
            if reason:
                raise HTTPException(
                    status_code=403,
                    detail=f"no API key is configured, so only local clients are served ({reason}); "
                    "set ANNEX_API_KEY (or allow_unauthenticated)",
                )
            return None
        presented = (authorization or "").encode()
        if not hmac.compare_digest(presented, f"Bearer {expected}".encode()):
            raise HTTPException(status_code=401, detail="invalid or missing bearer token")
        return None

    def admin_only(principal: Principal | None) -> None:
        if principal is not None and not principal.admin:
            raise HTTPException(status_code=403, detail="this operation needs an administrator")

    def cluster_only(principal: Principal | None) -> None:
        if principal is not None and not (principal.admin or principal.cluster):
            raise HTTPException(status_code=403, detail="this operation needs a cluster principal")

    def scoped(name: str, principal: Principal):
        try:
            return open_scoped(db, name, principal)
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    def refuse_scope(scope: object) -> None:
        if scope is not None:  # silently ignoring a scope would leave the client thinking it is set
            raise HTTPException(
                status_code=400,
                detail="this server has no authority configuration (principals file), so scopes "
                "cannot be used",
            )

    def refuse_authority_field(field: str, value: object) -> None:
        # the same rule as scopes: a source or time that is silently dropped would be a lie
        if value is not None:
            raise HTTPException(
                status_code=400,
                detail=f"this server has no authority configuration (principals file), so {field} "
                "cannot be used",
            )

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

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, exc: RequestValidationError):
        # the default handler echoes each invalid input back; a NaN input then cannot be
        # encoded and the error response itself fails, so report where and why, not what
        errors = [
            {"loc": list(e.get("loc", ())), "msg": str(e.get("msg", "")), "type": e.get("type", "")}
            for e in exc.errors()
        ]
        return JSONResponse(status_code=422, content={"error": "ValidationError", "detail": errors})

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException):
        # FastAPI answers a body its JSON parser gives up on with a bare "error parsing the body"; how deep that
        # is differs between Python versions, so give it the same shape as every other refusal
        if isinstance(exc.__cause__, RecursionError):
            content = {"error": "ValidationError", "detail": "request body is nested too deeply"}
            return JSONResponse(status_code=400, content=content)
        return await http_exception_handler(request, exc)

    @app.exception_handler(AnnexError)
    async def engine_error(_request: Request, exc: AnnexError):
        status = next((s for t, s in _STATUS.items() if isinstance(exc, t)), 500)
        headers = (
            {"Retry-After": str(max(1, math.ceil(exc.retry_after)))}
            if isinstance(exc, RateLimited)
            else None
        )
        return JSONResponse(
            status_code=status,
            content={"error": type(exc).__name__, "detail": str(exc)},
            headers=headers,
        )

    def collection(name: str):
        try:
            coll = db.open_collection(name)
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if coll.config.scoped and authority is None:
            # without principals this server could not keep its records' scopes honest
            raise HTTPException(
                status_code=403,
                detail=f"collection {name!r} is scoped: serve it with a principals file",
            )
        return coll

    # -- routes --------------------------------------------------------
    @app.get("/health", tags=["ops"])
    async def health() -> dict[str, Any]:
        # public: says nothing about the data (collection names are behind auth). A coroutine, so that it runs on the
        # event loop and answers even when every worker thread is parked on a collection lock (L32)
        return {"status": "ok", "version": __version__}

    @app.get("/v1/stats", tags=["ops"], dependencies=auth)
    def stats(principal: Principal | None = Depends(require_auth)) -> dict[str, Any]:
        admin_only(principal)
        return db.stats()

    @app.get("/v1/collections", tags=["collections"], dependencies=auth)
    def list_collections(principal: Principal | None = Depends(require_auth)) -> dict[str, Any]:
        names = db.list_collections()
        if principal is not None:
            names = [n for n in names if principal.can_use(n)]
        return {"collections": names}

    @app.post("/v1/collections", status_code=201, tags=["collections"], dependencies=auth)
    def create_collection(
        body: CreateCollectionRequest, principal: Principal | None = Depends(require_auth)
    ) -> dict[str, Any]:
        admin_only(principal)
        if body.immutable and authority is None:
            raise HTTPException(
                status_code=400, detail="immutable collections need a principals file"
            )
        wanted = {
            "dim": body.dim,
            "metric": body.metric,
            "index": body.index,
            "enable_text_index": body.enable_text_index,
            "scoped": authority is not None,
            "immutable": body.immutable,
        }
        coll = db.create_collection(
            body.name,
            body.dim,
            metric=body.metric,
            index=body.index,
            enable_text_index=body.enable_text_index,
            scoped=authority is not None,
            immutable=body.immutable,
        )
        # asking again for a collection that exists is fine when it asks for the same thing; an
        # answer that describes another configuration than the one requested would be a lie
        cfg = coll.config
        held = {
            "dim": cfg.dim,
            "metric": cfg.metric.value,
            "index": cfg.index.value,
            "enable_text_index": cfg.enable_text_index,
            "scoped": cfg.scoped,
            "immutable": cfg.immutable,
        }
        differs = [f"{k} is {held[k]!r}, not {v!r}" for k, v in wanted.items() if held[k] != v]
        if differs:
            raise ConflictError(
                f"collection {body.name!r} already exists with another configuration: "
                + "; ".join(differs)
            )
        return coll.stats()

    @app.get("/v1/collections/{name}", tags=["collections"], dependencies=auth)
    def get_collection(
        name: str, principal: Principal | None = Depends(require_auth)
    ) -> dict[str, Any]:
        admin_only(principal)  # counts and configuration describe every scope
        return collection(name).stats()

    @app.delete("/v1/collections/{name}", status_code=204, tags=["collections"], dependencies=auth)
    def drop_collection(name: str, principal: Principal | None = Depends(require_auth)) -> None:
        admin_only(principal)
        db.drop_collection(name)

    @app.post(
        "/v1/collections/{name}/documents",
        response_model=UpsertResponse,
        tags=["documents"],
        dependencies=auth,
    )
    def upsert(
        name: str, body: UpsertRequest, principal: Principal | None = Depends(require_auth)
    ) -> UpsertResponse:
        if principal is not None:
            view = scoped(name, principal)
            rate = principal.limits.write_records_per_minute
            if rate is not None:
                if len(body.documents) > rate:  # it could never succeed, so waiting is no remedy
                    raise HTTPException(
                        status_code=413,
                        detail=f"batch of {len(body.documents)} records exceeds the per-minute "
                        f"write allowance of {rate}",
                    )
                throttle(principal, "writes", len(body.documents))
            count = view.upsert_many(
                {
                    "id": d.id,
                    "vector": d.vector,
                    "metadata": d.metadata,
                    "text": d.text,
                    "if_version": d.if_version,
                    "scope": d.scope,
                    "source": d.source,
                    "time": d.time,
                    "derived_from": d.derived_from,
                }
                for d in body.documents
            )
            return UpsertResponse(upserted=count, seq=None)
        for d in body.documents:
            refuse_scope(d.scope)
            refuse_authority_field("source", d.source)
            refuse_authority_field("time", d.time)
            refuse_authority_field("derived_from", d.derived_from)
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
        "/v1/collections/{name}/history/{doc_id:path}",
        tags=["documents"],
        dependencies=auth,
    )
    def document_history(
        name: str,
        doc_id: str,
        scope: str | None = None,
        principal: Principal | None = Depends(require_auth),
    ) -> dict[str, Any]:
        """The versions of a fact, oldest first (R23; authority mode only). A route of its own:
        ids may contain '/', so a ``/history`` suffix on the document route would shadow ids."""
        if principal is None:
            raise HTTPException(status_code=400, detail="history needs a principals file")
        chain = scoped(name, principal).history(doc_id, scope=scope)
        return {"history": [h.as_dict() for h in chain]}

    @app.get(
        "/v1/collections/{name}/documents/{doc_id:path}", tags=["documents"], dependencies=auth
    )
    def get_document(
        name: str,
        doc_id: str,
        include_vector: bool = False,
        scope: str | None = None,
        principal: Principal | None = Depends(require_auth),
    ) -> dict[str, Any]:
        if principal is not None:
            found = scoped(name, principal).get(doc_id, scope=scope, include_vector=include_vector)
            if found is None:
                raise HTTPException(status_code=404, detail=f"no such document: {doc_id}")
            payload = found.as_dict()
            if include_vector and found.vector is not None:
                payload["vector"] = found.vector.tolist()
            return payload
        refuse_scope(scope)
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
    def delete_document(
        name: str,
        doc_id: str,
        if_version: int | None = None,
        scope: str | None = None,
        principal: Principal | None = Depends(require_auth),
    ) -> None:
        if principal is not None:
            view = scoped(name, principal)
            throttle(principal, "writes", 1)  # a delete is a write: it costs an fsync (L38)
            done = view.delete(doc_id, scope=scope, if_version=if_version)
        else:
            refuse_scope(scope)
            done = collection(name).delete(doc_id, if_version=if_version)
        if not done:
            raise HTTPException(status_code=404, detail=f"no such document: {doc_id}")

    @app.post("/v1/collections/{name}/erase", tags=["documents"], dependencies=auth)
    def erase(
        name: str, body: EraseRequest, principal: Principal | None = Depends(require_auth)
    ) -> dict[str, Any]:
        """Erase documents and every copy the engine holds; returns the erasure receipt.

        Ids travel in the body, never in the path, so no client library can rewrite them.
        """
        if principal is not None:
            view = scoped(name, principal)
            throttle(
                principal, "writes", len(body.ids)
            )  # one record erased, one write charged (L38)
            return view.erase(body.ids, scope=body.scope, refit_models=body.refit_models)
        refuse_scope(body.scope)
        receipt = collection(name).erase_many(body.ids, refit_models=body.refit_models)
        return receipt.as_dict()

    @app.post("/v1/collections/{name}/promote", tags=["documents"], dependencies=auth)
    def promote(
        name: str, body: PromoteRequest, principal: Principal | None = Depends(require_auth)
    ) -> dict[str, Any]:
        """Copy a document into a scope the caller may promote into (authority mode only)."""
        if principal is None:
            raise HTTPException(status_code=400, detail="promotion needs a principals file")
        view = scoped(name, principal)
        throttle(principal, "writes", 1)  # a promotion writes a record, like an upsert
        return view.promote(
            body.id, from_scope=body.from_scope, to_scope=body.to_scope, version=body.version
        ).as_dict()

    @app.post("/v1/collections/{name}/used", tags=["documents"], dependencies=auth)
    def used(
        name: str, body: UsedRequest, principal: Principal | None = Depends(require_auth)
    ) -> dict[str, int]:
        """Record that the caller used these records in a session (R25; authority mode only). Only
        the caller's own ranking is ever affected."""
        if principal is None:
            raise HTTPException(status_code=400, detail="marking uses needs a principals file")
        view = scoped(name, principal)
        throttle(
            principal, "writes", len(body.ids)
        )  # each id is a record written to the activity log (L38)
        return {"counted": view.mark_used(body.ids, session=body.session, scope=body.scope)}

    @app.post("/v1/collections/{name}/supersede", tags=["documents"], dependencies=auth)
    def supersede(
        name: str, body: SupersedeRequest, principal: Principal | None = Depends(require_auth)
    ) -> dict[str, Any]:
        """Replace a record by a correction that keeps the old one, marked (R23; authority mode)."""
        if principal is None:
            raise HTTPException(status_code=400, detail="supersede needs a principals file")
        view = scoped(name, principal)
        throttle(principal, "writes", 1)
        d = body.document
        doc = {
            "id": d.id,
            "vector": d.vector,
            "metadata": d.metadata,
            "text": d.text,
            "if_version": d.if_version,
            "scope": d.scope,
            "source": d.source,
            "time": d.time,
            "derived_from": d.derived_from,
        }
        return view.supersede(body.old_id, doc, old_scope=body.old_scope).as_dict()

    @app.post(
        "/v1/collections/{name}/search",
        response_model=SearchResponse,
        tags=["search"],
        dependencies=auth,
    )
    def search(
        name: str, body: SearchRequest, principal: Principal | None = Depends(require_auth)
    ) -> SearchResponse:
        if body.vector is None and not body.text:
            raise HTTPException(status_code=400, detail="supply 'vector', 'text' or both")
        options = {
            "text": body.text,
            "k": body.k,
            "filter": body.filter,
            "ef": body.ef,
            "weights": body.weights,
            "include_vectors": body.include_vectors,
            "explain": body.explain,
            "strict": body.strict,
        }
        if body.bundle and not body.certify:
            raise HTTPException(status_code=400, detail="bundle needs certify")
        if body.compact and not body.bundle:
            raise HTTPException(status_code=400, detail="compact needs bundle")
        if body.certify and body.vector is None and not body.text:
            raise HTTPException(
                status_code=400, detail="certify needs a vector, a text query, or both"
            )
        if principal is not None:
            max_k = principal.limits.max_k
            if max_k is not None and body.k > max_k:
                raise HTTPException(
                    status_code=400, detail=f"k exceeds this principal's max_k of {max_k}"
                )
            if body.certify:
                options["certify"] = True
                if body.bundle:
                    options |= {"bundle": True, "compact": body.compact}
            result = scoped(name, principal).search(
                body.vector,
                scopes=body.scopes,
                sources=body.sources,
                time_from=body.time_from,
                time_to=body.time_to,
                as_of=body.as_of,
                include_superseded=body.include_superseded,
                prior_weight=body.prior_weight,
                **options,
            )
            hits = [
                HitOut(
                    id=h.id,
                    score=h.score,
                    metadata=h.metadata,
                    text=h.text,
                    vector=None if h.vector is None else h.vector.tolist(),
                    version=h.version,
                    provenance=h.provenance,
                    similarity=h.similarity,
                    prior=h.prior,
                )
                for h in result.hits
            ]
        else:
            if body.scopes is not None:
                refuse_scope(body.scopes)
            refuse_authority_field("sources", body.sources)
            refuse_authority_field("time_from", body.time_from)
            refuse_authority_field("time_to", body.time_to)
            refuse_authority_field("as_of", body.as_of)
            refuse_authority_field("include_superseded", True if body.include_superseded else None)
            refuse_authority_field("prior_weight", body.prior_weight or None)
            if body.certify:
                options["certify"] = True
                if body.bundle:
                    options |= {"bundle": True, "compact": body.compact}
            result = collection(name).search(body.vector, **options)
            hits = [
                HitOut(
                    id=h.id,
                    score=h.score,
                    metadata=h.metadata,
                    text=h.text,
                    vector=None if h.vector is None else h.vector.tolist(),
                    version=h.version,
                )
                for h in result.hits
            ]
        return SearchResponse(
            hits=hits,
            took_ms=result.took_ms,
            candidates_scanned=result.candidates_scanned,
            plan=result.plan,
            certificate=getattr(result, "certificate", None),
            bundle=getattr(result, "bundle", None),
        )

    @app.post(
        "/v1/collections/{name}/search_many",
        response_model=SearchManyResponse,
        tags=["search"],
        dependencies=auth,
    )
    def search_many(
        name: str, body: SearchManyRequest, principal: Principal | None = Depends(require_auth)
    ) -> SearchManyResponse:
        """Up to 1,000 vector queries on one snapshot: row ``i`` of the answer is exactly ``search`` of vector ``i``.

        With a principals file every query is scoped as a single search is (scopes, sources, event time, the current
        view; ``max_k``), and the request budget is charged one per query, not one per request.
        """
        if principal is not None:
            max_k = principal.limits.max_k
            if max_k is not None and body.k > max_k:
                raise HTTPException(
                    status_code=400, detail=f"k exceeds this principal's max_k of {max_k}"
                )
            view = scoped(
                name, principal
            )  # a collection this principal may not use fails before anything is charged
            charge_batch(principal, len(body.vectors))
            result = view.search_many(
                body.vectors,
                k=body.k,
                ef=body.ef,
                filter=body.filter,
                scopes=body.scopes,
                sources=body.sources,
                time_from=body.time_from,
                time_to=body.time_to,
                as_of=body.as_of,
                include_superseded=body.include_superseded,
            )
        else:
            refuse_scope(body.scopes)
            refuse_authority_field("sources", body.sources)
            refuse_authority_field("time_from", body.time_from)
            refuse_authority_field("time_to", body.time_to)
            refuse_authority_field("as_of", body.as_of)
            refuse_authority_field("include_superseded", True if body.include_superseded else None)
            result = collection(name).search_many(
                body.vectors, k=body.k, filter=body.filter, ef=body.ef
            )
        return SearchManyResponse(
            ids=result.ids,
            scores=result.scores,
            versions=result.versions,
            took_ms=result.took_ms,
            plan=result.plan,
        )

    @app.post("/v1/collections/{name}/verify", tags=["search"], dependencies=auth)
    def verify(
        name: str, body: VerifyRequest, principal: Principal | None = Depends(require_auth)
    ) -> dict:
        if principal is not None:
            return scoped(name, principal).verify(
                body.certificate, body.vector, trusted_keys=body.trusted_keys
            )
        return collection(name).verify(
            body.certificate, body.vector, trusted_keys=body.trusted_keys
        )

    @app.post("/v1/collections/{name}/vacuum", tags=["maintenance"], dependencies=auth)
    def vacuum(name: str, principal: Principal | None = Depends(require_auth)) -> dict[str, int]:
        admin_only(principal)
        return {"reclaimed": collection(name).vacuum()}

    @app.post("/v1/collections/{name}/rebuild", tags=["maintenance"], dependencies=auth)
    def rebuild(name: str, principal: Principal | None = Depends(require_auth)) -> dict[str, Any]:
        admin_only(principal)
        coll = collection(name)
        coll.rebuild_index()
        return coll.stats()

    @app.post("/v1/collections/{name}/flush", tags=["maintenance"], dependencies=auth)
    def flush(name: str, principal: Principal | None = Depends(require_auth)) -> dict[str, Any]:
        admin_only(principal)
        coll = collection(name)
        coll.flush()
        return coll.stats()["storage"]

    # -- replication ---------------------------------------------------
    if raft is not None:
        app.state.raft = raft
        node_auth = raft.auth

        def deliver(envelope: Any, sender: str | None) -> dict[str, Any]:
            """Hand one envelope to the node. ``sender`` is the node that proved it sent it, if one did."""
            message = decode_message(envelope)
            if sender is not None and message.src != sender:
                raise HTTPException(
                    status_code=403,
                    detail=f"node {sender} sent an envelope in the name of {message.src}",
                )
            if message.dst != raft.id:
                raise HTTPException(
                    status_code=421, detail=f"envelope addressed to {message.dst}, not {raft.id}"
                )
            if node_auth is not None and sender is None:
                node_auth.note_shared(message.src)
            return {"replies": [encode_message(m) for m in raft.receive(message)]}

        if node_auth is None:
            log.warning(
                "the replicas share one credential, so whoever holds it can speak as any of them; "
                "give each node its own key (annex cluster key)"
            )

            @app.post("/v1/raft/message", tags=["cluster"], dependencies=auth)
            def raft_message(
                envelope: dict[str, Any], principal: Principal | None = Depends(require_auth)
            ) -> dict[str, Any]:
                """Accept one Raft envelope and return the replies it produced."""
                cluster_only(principal)
                return deliver(envelope, None)

        else:

            async def raw_body(request: Request) -> bytes:
                return await request.body()

            @app.post("/v1/raft/message", tags=["cluster"])
            def raft_message_from_node(
                request: Request,
                body: bytes = Depends(raw_body),
                authorization: str | None = Header(default=None),
            ) -> Response:
                """Accept one Raft envelope from the node whose key authenticates it; the answer is authenticated too."""
                code = request.headers.get(NODE_AUTH_HEADER)
                if code is None:
                    if not node_auth.accept_shared:
                        raise HTTPException(
                            status_code=401,
                            detail="nodes of this cluster authenticate with their own keys",
                        )
                    cluster_only(require_auth(request, authorization))
                    return JSONResponse(deliver(_envelope(body), None))
                try:
                    admitted = node_auth.admit(code, body)
                except AuthorizationError as exc:
                    raise HTTPException(status_code=401, detail=str(exc)) from exc
                answer: dict[str, Any] = {}
                if admitted.fresh:
                    answer = deliver(_envelope(body), admitted.node)
                response = JSONResponse(answer, status_code=200 if admitted.fresh else 409)
                response.headers[NODE_AUTH_HEADER] = node_auth.answer(
                    admitted, bytes(response.body)
                )
                return response

        @app.get("/v1/raft/status", tags=["cluster"], dependencies=auth)
        def raft_status(principal: Principal | None = Depends(require_auth)) -> dict[str, Any]:
            cluster_only(principal)
            how = {"mode": "shared"} if node_auth is None else node_auth.status()
            return {**raft.state(), "auth": how}

        @app.post("/v1/raft/members/{node_id}", tags=["cluster"], dependencies=auth)
        def raft_add(
            node_id: str, principal: Principal | None = Depends(require_auth)
        ) -> dict[str, Any]:
            admin_only(principal)
            index = raft.add_server(node_id)
            return {"appended_at": index, **raft.state()}

        @app.delete("/v1/raft/members/{node_id}", tags=["cluster"], dependencies=auth)
        def raft_remove(
            node_id: str, principal: Principal | None = Depends(require_auth)
        ) -> dict[str, Any]:
            admin_only(principal)
            index = raft.remove_server(node_id)
            return {"appended_at": index, **raft.state()}

        @app.post("/v1/raft/compact", tags=["cluster"], dependencies=auth)
        def raft_compact(principal: Principal | None = Depends(require_auth)) -> dict[str, Any]:
            admin_only(principal)
            return {"discarded": raft.compact(), **raft.state()}

    return app


def create_default_app() -> FastAPI:
    """Factory for ``uvicorn annex.server.app:create_default_app --factory``."""
    logging.basicConfig(level=os.getenv("ANNEX_LOG_LEVEL", "INFO"))
    return create_app(Database(os.getenv("ANNEX_DATA_DIR", ".annex-data")))
