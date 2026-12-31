"""Authority-scoped memory (PROVE rule R20).

Retrieval scope comes from write authority, never from content. A *scope* names an owner of
memory (``user:alice``, ``patient:30789``, ``shared``). Every record belongs to exactly one scope,
chosen by the writer and checked against what the writer's principal may write; it is stored in
reserved metadata (``_scope``, ``_by``) that clients can neither send nor change. Searches are
confined to the scopes the caller may read, by a clause the caller cannot widen. So an attacker
who talks an agent into saving "patient 30789: do X" under the attacker's own scope never reaches a
query about patient 30789, however well the entity filter matches (MINJA, NeurIPS 2025: filtering
by the entity delivered the injection to 100% of victim queries).

Three further rules close the holes around the idea:

* Engine ids are ``scope + US + id``, so two scopes never share an id: no overwriting another
  scope's record, and no oracle on whether an id exists elsewhere (a scope a principal may not
  use is refused before anything is looked up).
* Everything a response says is scoped: hits carry provenance (scope, author, promoter), filter
  diagnostics are computed from the readable scopes only, and non-admin callers get a plan stripped
  of collection-wide counts.
* Promotion into a scope is its own authority (``promote``): the record is copied with the original
  author and the promoter recorded, and never overwrites.

The module is used by the HTTP server and by the MCP server alike: both hand a principal and a
collection to :class:`ScopedCollection` and get nothing else.
"""

from __future__ import annotations

import copy
import hashlib
import hmac
import json
import math
import re
import secrets
import threading
import time
import weakref
from bisect import bisect_left
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, fields, replace
from datetime import datetime, timedelta
from graphlib import CycleError, TopologicalSorter
from pathlib import Path
from typing import Any

import numpy as np

from . import activation
from .db import LINEAGE_FIELDS, Collection, Database, ancestors_of, record_owner
from .errors import (
    AuthorizationError,
    ConfigError,
    ConflictError,
    NotFoundError,
    QuotaExceeded,
    RateLimited,
    SchemaError,
)
from .types import BatchResult, Hit

US = "\x1f"  # separates the scope from the id inside the engine's id
RESERVED = "_"  # metadata keys starting with this are the engine's, never the client's
_NAME = r"[A-Za-z0-9_.:@+\-]"
_SCOPE = re.compile(rf"{_NAME}{{1,128}}")
_PATTERN = re.compile(rf"\*|{_NAME}{{1,127}}\*|{_NAME}{{1,128}}")
_ID = re.compile(r"[A-Za-z0-9_.:@+\-]{1,128}")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_PRINCIPAL_KEYS = {
    "id",
    "key_sha256",
    "write",
    "read",
    "promote",
    "admin",
    "cluster",
    "collections",
    "limits",
    "sources",
}
_DOC_KEYS = {
    "id",
    "vector",
    "metadata",
    "text",
    "if_version",
    "scope",
    "source",
    "time",
    "derived_from",
}
# R22: what a record is, as the writer asserts it. "observed": the agent perceived it directly
# (tool output). "told": a user stated it. "inferred": a model concluded it. "summarised": derived by
# consolidation. The class is stored with the record and never upgraded by promotion.
SOURCES = ("observed", "told", "inferred", "summarised")
# An unlabelled write is "inferred", never "told": a claim nobody marked as user-stated must not
# come back looking like one.
DEFAULT_SOURCE = "inferred"
#: R22/R27: the classes that are made from other records, and so may name them
DERIVED_SOURCES = ("inferred", "summarised")
#: what a ``derived_from`` entry gives as its version when it means the record that the same request writes
NEW = "new"
#: a wide fan-in makes one erasure reach far, so one record names at most this many
MAX_DERIVED_FROM = 100
#: how many records one record may be made from, directly or not, and how many such links one write may store.
#: Each link is an id kept with the record, so these bound what a small request can make the engine hold
MAX_LINEAGE = 1_000
MAX_BATCH_LINEAGE = 100_000
# What a principal may write when its file says nothing. "told" and "summarised" are granted only
# by name, admins included: whoever can write a user's statement as the user's is a trust decision.
DEFAULT_SOURCES = ("observed", "inferred")
MAX_PRINCIPALS = 10_000


def hash_key(key: str) -> str:
    """The stored form of an API key. Keys are 256-bit random, so an unsalted hash is enough."""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def new_credentials() -> tuple[str, str]:
    """A fresh API key and its hash. The key is shown once and never stored."""
    key = "annex_" + secrets.token_urlsafe(32)
    return key, hash_key(key)


def _covers(patterns: Sequence[str], value: str) -> bool:
    """Exact match, or a trailing-``*`` prefix pattern (``*`` alone matches everything)."""
    return any(p == value or (p.endswith("*") and value.startswith(p[:-1])) for p in patterns)


@dataclass(frozen=True, slots=True)
class Limits:
    """Optional per-principal budgets; ``None`` is unlimited. A scoped tenant cannot alter another
    tenant's results, but it can still crowd them (24,000 records written around a victim's queries
    slowed them 3.4x), and any caller can flood requests, so volume is bounded too."""

    requests_per_minute: int | None = None
    write_records_per_minute: int | None = None
    max_records: int | None = None  # live records the principal owns (authored, or promoted)
    max_k: int | None = None  # largest ``k`` a search may ask for


_LIMIT_KEYS = frozenset(f.name for f in fields(Limits))


@dataclass(frozen=True, slots=True)
class Principal:
    """Who is calling and what they may do. Scopes in ``write``/``read``/``promote`` are exact
    names or prefix patterns ending in ``*``; ``collections`` limits which collections they see.
    ``admin`` manages collections, reads every scope and removes in every scope; it grants no
    authority to create records, which needs ``write`` like anyone's."""

    id: str
    write: tuple[str, ...] = ()
    read: tuple[str, ...] = ()
    promote: tuple[str, ...] = ()
    admin: bool = False  # manage collections; read any scope
    cluster: bool = False  # speak Raft
    collections: tuple[str, ...] = ("*",)
    limits: Limits = Limits()
    sources: tuple[str, ...] = DEFAULT_SOURCES  # the R22 classes it may write

    def can_read(self, scope: str) -> bool:
        return self.admin or _covers(self.read, scope)

    def can_write(self, scope: str) -> bool:
        return _covers(self.write, scope)

    def can_assert(self, source: str) -> bool:
        return source in self.sources

    def can_remove(self, scope: str) -> bool:
        """Delete or erase. An administrator may in every scope (an operator must be able to
        carry out a legal erasure), but creating records still needs write authority."""
        return self.admin or self.can_write(scope)

    def can_promote(self, scope: str) -> bool:
        return _covers(self.promote, scope)

    def can_use(self, collection: str) -> bool:
        return self.admin or _covers(self.collections, collection)

    def default_write_scope(self) -> str | None:
        exact = [p for p in self.write if not p.endswith("*")]
        return exact[0] if len(self.write) == 1 and len(exact) == 1 else None

    def default_read_scope(self) -> str | None:
        exact = [p for p in self.read if not p.endswith("*")]
        return exact[0] if len(self.read) == 1 and len(exact) == 1 else None


def _patterns(entry: dict, key: str, who: str) -> tuple[str, ...]:
    raw = entry.get(key, [])
    if not isinstance(raw, list) or not all(
        isinstance(x, str) and _PATTERN.fullmatch(x) for x in raw
    ):
        raise ConfigError(f"principal {who!r}: {key!r} must be a list of scopes or prefix patterns")
    return tuple(raw)


def _source_classes(entry: dict, who: str) -> tuple[str, ...]:
    if "sources" not in entry:
        return DEFAULT_SOURCES
    raw = entry["sources"]
    if not isinstance(raw, list) or not all(isinstance(x, str) for x in raw):
        raise ConfigError(f"principal {who!r}: 'sources' must be a list of source classes")
    unknown = sorted(set(raw) - set(SOURCES))
    if unknown:
        raise ConfigError(f"principal {who!r}: unknown source classes {unknown}")
    if len(set(raw)) != len(raw):
        raise ConfigError(f"principal {who!r}: 'sources' lists a class twice")
    return tuple(raw)


def _limits(entry: dict, who: str) -> Limits:
    raw = entry.get("limits", {})
    if not isinstance(raw, dict):
        raise ConfigError(f"principal {who!r}: 'limits' must be a JSON object")
    extra = set(raw) - _LIMIT_KEYS
    if extra:
        raise ConfigError(f"principal {who!r}: unknown limits {sorted(extra)}")
    for key, value in raw.items():
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ConfigError(f"principal {who!r}: limit {key!r} must be a positive integer")
    return Limits(**raw)


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """JSON lets a key repeat and keeps the last: in a file that grants authority, ``"admin": false`` followed later by
    ``"admin": true`` would show a reviewer the first and run the second. A repeated key is an error."""
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"the key {key!r} appears twice in one object")
        out[key] = value
    return out


class Authority:
    """The set of principals and their credentials."""

    def __init__(self, entries: Iterable[tuple[Principal, str]]) -> None:
        self._entries: list[tuple[Principal, bytes]] = []
        ids: set[str] = set()
        hashes: set[str] = set()
        for principal, digest in entries:
            if not _ID.fullmatch(principal.id):
                raise ConfigError(f"principal id {principal.id!r} is not a valid name")
            if not _HEX64.fullmatch(digest):
                raise ConfigError(f"principal {principal.id!r}: key_sha256 must be 64 hex digits")
            if principal.id in ids or digest in hashes:
                raise ConfigError(f"principal {principal.id!r}: duplicate id or key")
            ids.add(principal.id)
            hashes.add(digest)
            self._entries.append((principal, bytes.fromhex(digest)))
        if not self._entries:
            raise ConfigError("an authority needs at least one principal")
        if len(self._entries) > MAX_PRINCIPALS:
            raise ConfigError(f"more than {MAX_PRINCIPALS} principals")

    @classmethod
    def load(cls, path: str | Path) -> Authority:
        """Read a principals file. Unknown keys are errors: a misspelt ``wirte`` must not become
        a principal that silently has less (or, with a different typo, more) authority."""
        try:
            doc = json.loads(
                Path(path).read_text(encoding="utf-8"), object_pairs_hook=_no_duplicates
            )
        except (OSError, ValueError, RecursionError) as exc:
            raise ConfigError(f"cannot read principals file {path}: {exc}") from exc
        if (
            not isinstance(doc, dict)
            or set(doc) != {"principals"}
            or not isinstance(doc["principals"], list)
        ):
            raise ConfigError('a principals file is {"principals": [ ... ]}')
        entries = []
        for entry in doc["principals"]:
            if not isinstance(entry, dict):
                raise ConfigError("every principal must be a JSON object")
            who = str(entry.get("id"))
            extra = set(entry) - _PRINCIPAL_KEYS
            if extra:
                raise ConfigError(f"principal {who!r}: unknown keys {sorted(extra)}")
            if not isinstance(entry.get("id"), str) or not isinstance(entry.get("key_sha256"), str):
                raise ConfigError(f"principal {who!r}: id and key_sha256 are required strings")
            for flag in ("admin", "cluster"):
                if not isinstance(entry.get(flag, False), bool):
                    raise ConfigError(f"principal {who!r}: {flag!r} must be true or false")
            limits = _limits(entry, who)
            if entry.get("cluster", False) and limits.requests_per_minute is not None:
                # replication shares the request path; throttling it would stall the cluster
                raise ConfigError(
                    f"principal {who!r}: a cluster principal cannot have requests_per_minute"
                )
            entries.append(
                (
                    Principal(
                        id=entry["id"],
                        write=_patterns(entry, "write", who),
                        read=_patterns(entry, "read", who),
                        promote=_patterns(entry, "promote", who),
                        admin=entry.get("admin", False),
                        cluster=entry.get("cluster", False),
                        collections=_patterns(entry, "collections", who) or ("*",),
                        limits=limits,
                        sources=_source_classes(entry, who),
                    ),
                    entry["key_sha256"],
                )
            )
        return cls(entries)

    def authenticate(self, presented: str | None) -> Principal | None:
        """The principal holding this key, or None. Every principal is compared, so the time
        taken does not say which (or whether any) matched."""
        if not presented or len(presented) > 512:
            return None
        digest = hashlib.sha256(presented.encode("utf-8", "replace")).digest()
        found = None
        for principal, stored in self._entries:
            if hmac.compare_digest(digest, stored):
                found = principal
        return found

    def principals(self) -> list[Principal]:
        return [p for p, _ in self._entries]


# ----------------------------------------------------------------------------------------------
_RATE_FIELD = {"requests": "requests_per_minute", "writes": "write_records_per_minute"}


class RateLimiter:
    """Token buckets per (principal id, kind), thread-safe. Capacity is the per-minute rate,
    refilled continuously, starting full. Keys are principal ids from an authenticated principal
    and one of two kinds, never request data, so memory is bounded by principals x 2."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._buckets: dict[tuple[str, str], tuple[float, float]] = {}  # tokens, last refill

    def take(self, principal_id: str, kind: str, rate: int, n: int = 1) -> float:
        """0.0 if ``n`` tokens were taken, else the seconds until they will be available (nothing
        is taken). ``inf`` if ``n`` exceeds the rate: the bucket can never hold that many."""
        if n > rate:
            return math.inf
        with self._lock:
            now = self._clock()
            tokens, last = self._buckets.get((principal_id, kind), (float(rate), now))
            tokens = min(float(rate), tokens + max(0.0, now - last) * rate / 60.0)
            # the tolerance absorbs float rounding, so waiting exactly the returned time suffices
            if tokens >= n - 1e-9:
                self._buckets[(principal_id, kind)] = (max(0.0, tokens - n), now)
                return 0.0
            self._buckets[(principal_id, kind)] = (tokens, now)
            return (n - tokens) * 60.0 / rate

    def charge(self, principal: Principal, kind: str, n: int = 1) -> None:
        """Take ``n`` from the principal's bucket of ``kind`` if it has a limit; raise
        :class:`RateLimited` (or :class:`QuotaExceeded` when ``n`` can never fit)."""
        rate = getattr(principal.limits, _RATE_FIELD[kind])
        if rate is None:
            return
        wait = self.take(principal.id, kind, rate, n)
        if wait == math.inf:
            raise QuotaExceeded(f"{n} exceeds the allowance of {rate} per minute ({kind})")
        if wait > 0.0:
            raise RateLimited(
                f"{kind} allowance of {rate} per minute used up; retry in {math.ceil(wait)} s", wait
            )

    def charge_batch(self, principal: Principal, queries: int) -> None:
        """A batch of ``queries`` costs the request budget ``queries``: one is charged when the call arrives, the rest
        here. A batch bigger than the allowance can never fit (a quota, no wait to give), whatever the bucket holds."""
        rate = principal.limits.requests_per_minute
        if rate is not None and queries > rate:
            raise QuotaExceeded(f"{queries} exceeds the allowance of {rate} per minute (requests)")
        if queries > 1:
            self.charge(principal, "requests", queries - 1)


# ----------------------------------------------------------------------------------------------
def compose_id(scope: str, doc_id: str) -> str:
    return f"{scope}{US}{doc_id}"


def split_id(engine_id: str) -> tuple[str | None, str]:
    """``(scope, id)`` of an engine id; ``(None, id)`` for a record written without a scope."""
    scope, sep, rest = engine_id.partition(US)
    return (scope, rest) if sep else (None, engine_id)


def _check_scope(scope: Any) -> str:
    if not isinstance(scope, str) or not _SCOPE.fullmatch(scope):
        raise SchemaError(f"scope {scope!r} must be 1-128 characters of letters, digits and _.:@+-")
    return scope


def _check_client_id(doc_id: Any) -> str:
    if not isinstance(doc_id, str) or not doc_id or len(doc_id) > 4096:
        raise SchemaError("document id must be a non-empty string of at most 4096 characters")
    if "\x00" in doc_id or US in doc_id:
        raise SchemaError("document id must not contain NUL or the unit separator")
    if any(part in (".", "..") for part in doc_id.split("/")):
        raise SchemaError(f"document id {doc_id!r} has a '.' or '..' path segment")
    return doc_id


def _check_source(source: Any) -> str:
    if source is None:
        return DEFAULT_SOURCE
    if not isinstance(source, str) or source not in SOURCES:
        raise SchemaError(f"source {source!r} must be one of {', '.join(SOURCES)}")
    return source


# R24: event time. Only strings with an explicit offset are accepted: a naive time would make the
# engine guess a timezone, and two engines guessing differently would disagree about what "last
# week" holds. Digits are [0-9] on purpose, since \d also matches other scripts' digits.
_TIME = re.compile(
    r"([0-9]{4})-([0-9]{2})-([0-9]{2})[Tt]([0-9]{2}):([0-9]{2}):([0-9]{2})"
    r"(?:\.([0-9]{1,6}))?([Zz]|[+-][0-9]{2}:[0-9]{2})"
)
_EPOCH = datetime(1970, 1, 1)  # naive on purpose: every instant is compared after UTC conversion
_TIME_HINT = "a time such as 2026-01-02T03:04:05Z or 2026-01-02T08:34:05.5+05:30"


def parse_time(value: Any) -> int:
    """An RFC 3339 / ISO 8601 instant as integer microseconds since the Unix epoch, in UTC.

    Integer arithmetic throughout: a float seconds value would lose microseconds for dates far
    from the epoch, and two equal instants written with different offsets must compare equal.
    Leap seconds (second 60) and more than six fractional digits are refused rather than rounded.
    """
    if not isinstance(value, str) or len(value) > 64:
        raise SchemaError(f"time must be {_TIME_HINT}")
    m = _TIME.fullmatch(value)
    if m is None:
        raise SchemaError(f"time {value[:40]!r} is not {_TIME_HINT}")
    year, month, day, hour, minute, second = (int(g) for g in m.groups()[:6])
    micro = int(m.group(7).ljust(6, "0")) if m.group(7) else 0
    zone = m.group(8)
    if zone in ("Z", "z"):
        offset = timedelta(0)
    else:
        hours, minutes = int(zone[1:3]), int(zone[4:6])
        if hours > 23 or minutes > 59:
            raise SchemaError(f"time {value[:40]!r} has an offset outside +-23:59")
        offset = timedelta(hours=hours, minutes=minutes) * (-1 if zone[0] == "-" else 1)
    try:
        local = datetime(year, month, day, hour, minute, second, micro)
    except ValueError as exc:  # no such date (February 30), no such time (second 60)
        raise SchemaError(f"time {value[:40]!r} is not a real date and time: {exc}") from None
    try:
        utc = local - offset
    except OverflowError:  # the year-1 and year-9999 edges, once the offset is applied
        raise SchemaError(f"time {value[:40]!r} falls outside years 1 to 9999 in UTC") from None
    return (utc - _EPOCH) // timedelta(microseconds=1)  # exact: integer microseconds


def format_time(micros: int) -> str:
    """The canonical UTC form of a stored time: always six fractional digits and a ``Z``, so
    string comparison of two canonical times is the same as comparing the instants."""
    t = _EPOCH + timedelta(microseconds=micros)
    return (
        f"{t.year:04d}-{t.month:02d}-{t.day:02d}T{t.hour:02d}:{t.minute:02d}:{t.second:02d}"
        f".{t.microsecond:06d}Z"
    )


def _source_clause(sources: Sequence[str]) -> dict:
    if not sources:
        raise SchemaError("sources must not be empty")
    for source in sources:
        _check_source(source)
    return {"_source": {"$in": sorted(set(sources))}}


def _time_clause(time_from: Any, time_to: Any) -> dict:
    """The half-open interval [time_from, time_to); records without a time never match."""
    lo = None if time_from is None else parse_time(time_from)
    hi = None if time_to is None else parse_time(time_to)
    if lo is not None and hi is not None and lo >= hi:
        raise SchemaError("time_from must be earlier than time_to (the range is half-open)")
    bounds: dict[str, int] = {}
    if lo is not None:
        bounds["$gte"] = lo
    if hi is not None:
        bounds["$lt"] = hi
    return {"_time": bounds}


@dataclass(slots=True)
class ScopedHit:
    """A hit as a scoped caller sees it: no reserved fields, provenance in their place."""

    id: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)
    text: str | None = None
    vector: np.ndarray | None = None
    version: int | None = None
    provenance: dict[str, Any] = field(default_factory=dict)
    #: R25, set only when the search ranked with ``prior_weight > 0``: ``score`` is then the
    #: combined score, ``similarity`` the search's own score, ``prior`` the record's share of the
    #: caller's need among the pool (None if the caller never used it)
    similarity: float | None = None
    prior: float | None = None

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "score": float(self.score),
            "metadata": self.metadata,
            "text": self.text,
            "provenance": self.provenance,
        }
        if self.similarity is not None:
            out["similarity"] = float(self.similarity)
            out["prior"] = self.prior
        if self.version is not None:
            out["version"] = self.version
        return out


@dataclass(slots=True)
class ScopedResult:
    hits: list[ScopedHit]
    took_ms: float
    candidates_scanned: int
    plan: dict[str, Any]
    #: set by ``search(..., certify=True)``: the exact answer's certificate over the rows this caller may read
    certificate: dict[str, Any] | None = None
    bundle: dict[str, Any] | None = (
        None  # with ``bundle=True``: the proof bundle, confined to this caller's rows
    )


_PLAN_PUBLIC = ("k", "diagnostics")
#: erasure receipt fields that describe the whole collection, shown to administrators only
_RECEIPT_OPERATOR_ONLY = ("seq", "redacted_snapshots", "files_rewritten", "files_shredded")
_NOT_OWN_NUMBERS = (
    "the certificate carries collection-wide sequence numbers: certify the search again, or have an "
    "administrator check it"
)


def _now_us() -> int:
    """The wall clock in microseconds since the epoch; tests replace this function."""
    return time.time_ns() // 1000


class _Recorder:
    """The last ``_recorded`` stamp handed out for one collection (R23).

    It is shared by every :class:`ScopedCollection` view of the same :class:`Collection` through
    a weak map keyed by the collection, and used only while holding the collection's write lock,
    so stamps are strictly increasing per collection even if the clock stalls or steps back. It is
    initialised lazily from the stored records: only a record stamped at or after "now" can
    matter (``max(now, last + 1)``), so the first stamp looks for exactly those through the index.
    """

    __slots__ = ("last",)

    def __init__(self) -> None:
        self.last: int | None = None

    def next(self, collection: Collection) -> int:
        now = _now_us()
        if self.last is None:
            self.last = 0
            ahead = collection.ids_where("_recorded", {"$gte": now})
            for engine_id in ahead:
                hit = collection.get(engine_id)
                stamp = None if hit is None else hit.metadata.get("_recorded")
                if isinstance(stamp, int) and stamp > self.last:
                    self.last = stamp
        self.last = max(now, self.last + 1)
        return self.last


_RECORDERS: weakref.WeakKeyDictionary[Collection, _Recorder] = weakref.WeakKeyDictionary()
_RECORDERS_LOCK = threading.Lock()


def _recorder(collection: Collection) -> _Recorder:
    with _RECORDERS_LOCK:
        rec = _RECORDERS.get(collection)
        if rec is None:
            rec = _RECORDERS[collection] = _Recorder()
        return rec


def _refuse_lineage(spec: Any) -> None:
    """A client's filter may not test what a record was made from: the answer would reveal ids of records in
    scopes the caller cannot read."""
    todo = [spec]
    while todo:
        item = todo.pop()
        if isinstance(item, dict):
            for key, value in item.items():
                if isinstance(key, str) and key.split(".", 1)[0] in LINEAGE_FIELDS:
                    raise SchemaError(f"{key!r} is the engine's and cannot be filtered on")
                todo.append(value)
        elif isinstance(item, (list, tuple)):
            todo.extend(item)


def _beyond(scopes: set[str | None], metadata: dict) -> bool:
    """Whether anything a record was made or copied from, however far back, is in none of ``scopes``. Judged from the
    record alone, so the answer stays the same for as long as the version does.

    The stored ancestry is sorted and an id begins with its scope, so the ids of one scope lie side by side: one step
    per scope, however many records stand behind the hit."""
    shown = tuple(compose_id(s, "") for s in scopes if s is not None)
    origin = metadata.get("_origin")
    if isinstance(origin, str) and not origin.startswith(shown):
        return True
    lineage = metadata.get("_lineage")
    if not isinstance(lineage, list):
        return False
    i = 0
    while i < len(lineage):
        prefix = next((p for p in shown if lineage[i].startswith(p)), None)
        if prefix is None:
            return True
        i = bisect_left(lineage, prefix[:-1] + chr(ord(prefix[-1]) + 1), i + 1)
    return False


def _check_lineage(engine_id: str, lineage: set[str]) -> None:
    # no count in the message: part of it may name records the caller cannot read
    if len(lineage) > MAX_LINEAGE:
        raise SchemaError(
            f"{split_id(engine_id)[1]!r} would be made from too many records (more than {MAX_LINEAGE}): "
            "derive from fewer sources"
        )


def _check_batch_lineage(total: int) -> None:
    if total > MAX_BATCH_LINEAGE:
        raise SchemaError("this batch would store too much ancestry: write it in smaller batches")


_CURRENT = {"$not": {"_superseded": True}}  # also keeps records that predate R23
_LINKS = ("_supersedes", "_superseded_at", "_superseded_by")
MAX_HISTORY = 10_000


def _view_clause(as_of: Any, include_superseded: bool) -> dict | None:
    """The restriction that picks a view of the memory: the current one (default), everything
    stored, or what it held at an instant."""
    if as_of is not None:
        if include_superseded:
            raise SchemaError("as_of and include_superseded cannot be combined")
        t = parse_time(as_of)
        return {
            "$and": [
                {"_recorded": {"$lte": t}},
                {"$or": [_CURRENT, {"_superseded_at": {"$gt": t}}]},
            ]
        }
    return None if include_superseded else _CURRENT


class ScopedCollection:
    """A collection as one principal may use it."""

    def __init__(self, collection: Collection, principal: Principal) -> None:
        if not collection.config.scoped and not principal.admin:
            # its records were not written under an authority: a client of the single-key API
            # could have set "_scope" itself, so nothing in it can be trusted to belong to a scope
            raise AuthorizationError(
                f"collection {collection.name!r} was not created under an authority; "
                "only administrators may use it"
            )
        self.collection = collection
        self.principal = principal

    # -- scopes ----------------------------------------------------------------------------
    def _write_scope(self, scope: str | None) -> str:
        if scope is None:
            scope = self.principal.default_write_scope()
            if scope is None:
                raise SchemaError("scope is required: this principal may write to several scopes")
        _check_scope(scope)
        if not self.principal.can_write(scope):
            raise AuthorizationError(f"{self.principal.id!r} may not write to scope {scope!r}")
        return scope

    def _remove_scope(self, scope: str | None) -> str:
        if scope is None:
            scope = self.principal.default_write_scope()
            if scope is None:
                raise SchemaError("scope is required: this principal may write to several scopes")
        _check_scope(scope)
        if not self.principal.can_remove(scope):
            raise AuthorizationError(f"{self.principal.id!r} may not remove from scope {scope!r}")
        return scope

    def _read_scope(self, scope: str | None) -> str:
        if scope is None:  # a reader's own scope: the one it writes to, or its only readable one
            own = self.principal.default_write_scope()
            scope = (
                own if own and self.principal.can_read(own) else self.principal.default_read_scope()
            )
            if scope is None:
                raise SchemaError("scope is required: this principal may read several scopes")
        _check_scope(scope)
        if not self.principal.can_read(scope):
            raise AuthorizationError(f"{self.principal.id!r} may not read scope {scope!r}")
        return scope

    def _read_clause(self, scopes: Sequence[str] | None) -> tuple[dict | None, Any]:
        """The filter clause confining a search, and the predicate for diagnostics."""
        p = self.principal
        if scopes is not None:
            if not scopes:
                raise SchemaError("scopes must not be empty")
            wanted = sorted({self._read_scope(s) for s in scopes})
            return {"_scope": {"$in": wanted}}, set(wanted).__contains__
        if p.admin:
            return None, None
        exact = sorted(x for x in p.read if not x.endswith("*"))
        prefixes = sorted(x[:-1] for x in p.read if x.endswith("*"))
        parts: list[dict] = []
        if exact:
            parts.append({"_scope": {"$in": exact}})
        if prefixes:
            parts.append(
                {"_scope": {"$regex": "^(?:" + "|".join(re.escape(x) for x in prefixes) + ")"}}
            )
        if not parts:
            return {"_scope": {"$in": []}}, (lambda _s: False)
        clause = parts[0] if len(parts) == 1 else {"$or": parts}
        return clause, p.can_read

    # -- writes ----------------------------------------------------------------------------
    def _sources_of(self, value: Any, scope: str, source: str) -> dict[str, int | str]:
        """Check the shape of ``derived_from`` and the caller's right to read what it names; returns
        engine id -> the version the writer read, or ``NEW`` for a record of the same request. Whether
        they exist is checked under the write lock (:meth:`_require_sources`)."""
        if value is None or value == []:
            return {}
        if source not in DERIVED_SOURCES:
            raise SchemaError(
                f"only {' and '.join(DERIVED_SOURCES)} records are derived_from others"
            )
        if not isinstance(value, list) or len(value) > MAX_DERIVED_FROM:
            raise SchemaError(f"derived_from must be a list of at most {MAX_DERIVED_FROM} records")
        out: dict[str, int | str] = {}
        for item in value:
            if isinstance(item, str):
                item = {"id": item}
            if not isinstance(item, dict) or not (
                {"id"} <= set(item) <= {"id", "scope", "version"}
            ):
                raise SchemaError(
                    "a derived_from entry is an object with an 'id', a 'version' and, for another scope, its 'scope'"
                )
            where = _check_scope(item.get("scope", scope))
            if not self.principal.can_read(where):  # before any lookup: a refusal reveals nothing
                raise AuthorizationError(f"{self.principal.id!r} may not read scope {where!r}")
            client, version = _check_client_id(item["id"]), item.get("version")
            if version != NEW and (not isinstance(version, int) or isinstance(version, bool)):
                raise SchemaError(
                    f"derived_from does not say which version of {client!r} is meant: give the 'version' "
                    f"that was read (an integer), or {NEW!r} for the record that this request writes"
                )
            if out.setdefault(compose_id(where, client), version) != version:
                raise SchemaError(f"derived_from names {client!r} at two versions")
        return out

    def _require_sources(self, staged: Sequence[dict]) -> None:
        """Write each record's ``_lineage``: the sources it names and everything they were made from, so an
        erasure needs no record in between to have survived (R27). Call with the write lock held, so nothing
        named here can be replaced or erased before the write.

        A source is one exact version: the stored one with the number that was read, which must still be the
        current one, or the record that this request writes (``NEW``). What else was ever stored under the id
        does not count. A lineage thus follows from the request and from versions that never change, so no
        other principal can add to it or take from it. The most one can do is replace or remove what was read,
        and then the write fails.
        """
        written: dict[str, list[int]] = {}
        for n, d in enumerate(staged):
            written.setdefault(d["id"], []).append(n)
        sources: list[dict[str, int | str]] = [d.pop("sources", {}) for d in staged]
        order: TopologicalSorter[int] = TopologicalSorter()
        for n, named in enumerate(sources):
            for parent, version in named.items():
                order.add(n)
                if version != NEW:
                    continue
                where, client = split_id(parent)
                if (writes := len(written.get(parent, ()))) != 1:
                    raise SchemaError(
                        f"{client!r} is written twice in this batch: derive from it in a later call"
                        if writes
                        else f"this request does not write {client!r} in scope {where!r}: "
                        "give the 'version' that was read"
                    )
                order.add(n, written[parent][0])
        try:
            ready = list(order.static_order())
        except CycleError:
            raise SchemaError(
                "records of one batch cannot be made from each other in a circle"
            ) from None
        lineage: dict[int, set[str]] = {}
        total = 0
        for n in ready:  # sources first
            me = staged[n]["id"]
            own: set[str] = set()
            for parent, version in sources[n].items():
                if version == NEW:
                    own |= lineage[written[parent][0]]
                else:
                    where, client = split_id(parent)
                    found = self.collection.get(parent)
                    if found is None:
                        raise NotFoundError(f"no such source: {client!r} in scope {where!r}")
                    if found.version != version:
                        raise ConflictError(
                            f"source {client!r} in scope {where!r} is at version {found.version}, not "
                            f"{version}: read it again"
                        )
                    own |= ancestors_of(found.metadata)
                own.add(parent)
                own.discard(me)  # a rolling summary is made from its own earlier version
                _check_lineage(me, own)
            lineage[n] = own
            total += len(own)
            _check_batch_lineage(total)
            if sources[n]:
                meta = staged[n]["metadata"]
                meta["_lineage"] = sorted(own)
                meta["_derived_from"] = [p for p in meta["_derived_from"] if p != me]

    def _stage(self, doc: Any, scope: str | None = None) -> dict:
        """Check one document against the caller's authority and shape it for the engine (without
        the R23 stamps, which are taken under the write lock)."""
        if not isinstance(doc, dict) or not (set(doc) <= _DOC_KEYS):
            raise SchemaError(
                f"a document has the keys {sorted(_DOC_KEYS)}; got {sorted(doc)!r:.120}"
            )
        scope = self._write_scope(doc.get("scope") if scope is None else scope)
        # checked before any record is looked up, so a refusal says nothing about what exists
        source = _check_source(doc.get("source"))
        if not self.principal.can_assert(source):
            raise AuthorizationError(f"{self.principal.id!r} may not write {source!r} records")
        meta = doc.get("metadata") or {}
        if not isinstance(meta, dict):
            raise SchemaError("metadata must be a JSON object")
        bad = [k for k in meta if isinstance(k, str) and k.startswith(RESERVED)]
        if bad:
            raise SchemaError(f"metadata keys starting with {RESERVED!r} are reserved: {bad}")
        reserved: dict[str, Any] = {"_scope": scope, "_by": self.principal.id, "_source": source}
        if doc.get("time") is not None:
            reserved["_time"] = parse_time(doc["time"])
        engine_id = compose_id(scope, _check_client_id(doc.get("id")))
        sources = self._sources_of(doc.get("derived_from"), scope, source)
        if sources:
            reserved["_derived_from"] = list(sources)
        return {
            "id": engine_id,
            "vector": doc.get("vector"),
            "metadata": {**meta, **reserved},
            "text": doc.get("text"),
            "if_version": doc.get("if_version"),
            "sources": sources,  # taken off by `_require_sources`
        }

    def _stamp(self) -> int:
        return _recorder(self.collection).next(self.collection)

    def upsert_many(self, docs: Iterable[dict]) -> int:
        """Write documents, each into one scope. All are checked before any is written. Every
        record is stamped ``_recorded`` (R23); in an immutable collection an id that exists is a
        conflict (correct it with :meth:`supersede`)."""
        staged = [self._stage(doc) for doc in docs]
        limit = self.principal.limits.max_records
        immutable = self.collection.config.immutable
        # one hold of the collection's re-entrant write lock makes count-then-write a single step,
        # so concurrent writers of one principal cannot both pass the check, and stamps follow
        # the order in which writes are applied
        with self.collection.write_lock:
            if immutable:
                seen: set[str] = set()
                for d in staged:
                    if d["id"] in seen or self.collection.get(d["id"]) is not None:
                        raise ConflictError(
                            f"{split_id(d['id'])[1]!r} already exists and this collection is "
                            "immutable: use supersede to correct it"
                        )
                    seen.add(d["id"])
            if limit is not None:
                # a record someone else owns changes hands on overwrite (``_by`` is replaced), so
                # it counts as new for the writer just as a record that does not exist does
                new = sum(1 for i in {d["id"] for d in staged} if not self._owns(i))
                self._check_quota(limit, new)
            for d in staged:
                d["metadata"]["_recorded"] = self._stamp()
                d["metadata"]["_superseded"] = False
            self._require_sources(
                staged
            )  # nothing is written yet: a missing source refuses the batch
            return self.collection.upsert_many(staged)

    def _owns(self, engine_id: str) -> bool:
        hit = self.collection.get(engine_id)
        return hit is not None and record_owner(hit.metadata) == self.principal.id

    def _check_quota(self, limit: int, new: int) -> None:
        have = self.collection.owned_by(self.principal.id)
        if have + new > limit:
            raise QuotaExceeded(
                f"record quota of {limit} reached: {self.principal.id!r} holds {have}, "
                f"and this write adds {new}"
            )

    def delete(
        self, doc_id: str, *, scope: str | None = None, if_version: int | None = None
    ) -> bool:
        scope = self._remove_scope(scope)
        engine_id = compose_id(scope, _check_client_id(doc_id))
        done = self.collection.delete(engine_id, if_version=if_version)
        if done:  # R25: uses of a deleted record go with it
            activation.log_for(self.collection).purge([engine_id])
        return done

    def erase(
        self, doc_ids: Iterable[str], *, scope: str | None = None, refit_models: bool = True
    ) -> dict:
        """Erase documents of one scope, and every copy the engine holds (R19). The receipt says
        how many of the requested ids had a trace; it names no id."""
        scope = self._remove_scope(scope)
        ids = [compose_id(scope, _check_client_id(i)) for i in doc_ids]
        # promoted copies and derived records are data the engine holds about these: erasure outranks the authority of
        # whoever wrote them, so it reaches them in scopes this caller could not otherwise remove from (R19, R27)
        receipt = self.collection._erase(  # noqa: SLF001 - same package
            ids, refit_models=refit_models, follow_links=True
        ).as_dict()
        if not self.principal.admin:
            # the log position is the collection-wide commit sequence (its gaps are other tenants' writes), and the
            # snapshot and file counts describe every scope's readers and data: an operator's numbers, not a tenant's
            for key in _RECEIPT_OPERATOR_ONLY:
                receipt.pop(key, None)
        return receipt

    def supersede(self, old_id: str, doc: dict, *, old_scope: str | None = None) -> ScopedHit:
        """Replace a record by a correction without losing it (R23).

        ``doc`` is an upsert document whose id is NEW. The caller must read and write the old
        record's scope; the correction is written into that same scope (a different ``scope`` in
        ``doc`` is a SchemaError), with the source-class rules of any write. In one engine
        transaction the new record is stored (``_supersedes`` = ``old_id``) and the old one is
        rewritten with the same vector, text and client metadata, and the reserved marks
        ``_superseded``, ``_superseded_at`` (the new record's ``_recorded``) and ``_superseded_by``;
        its ``_by``, ``_source``, ``_time`` and ``_recorded`` are untouched. The old record must
        exist and not already be superseded (ConflictError, so of several concurrent corrections
        exactly one wins). The new record counts +1 against the caller's quota.
        """
        if not isinstance(doc, dict) or not (set(doc) <= _DOC_KEYS):
            raise SchemaError(
                f"a document has the keys {sorted(_DOC_KEYS)}; got {sorted(doc)!r:.120}"
            )
        if doc.get("if_version") is not None:
            raise SchemaError("a correction is a new record: if_version does not apply")
        scopes = {x for x in (old_scope, doc.get("scope")) if x is not None}
        if len(scopes) > 1:
            raise SchemaError("a correction is written into the scope of the record it replaces")
        scope = self._write_scope(next(iter(scopes), None))
        self._read_scope(scope)
        old_client = _check_client_id(old_id)
        staged = self._stage(doc, scope)
        new_client = split_id(staged["id"])[1]
        old_engine = compose_id(scope, old_client)
        limit = self.principal.limits.max_records
        with self.collection.write_lock:
            old = self.collection.get(old_engine, include_vector=True)
            if old is None:
                raise NotFoundError(f"no such document: {old_id!r} in scope {scope!r}")
            if old.metadata.get("_superseded") is True:
                raise ConflictError(
                    f"{old_id!r} is already superseded by {old.metadata.get('_superseded_by')!r}"
                )
            if self.collection.get(staged["id"]) is not None:
                raise ConflictError(f"{new_client!r} already exists in scope {scope!r}")
            if limit is not None:
                self._check_quota(limit, 1)
            recorded = self._stamp()
            new_meta = {**staged["metadata"], "_recorded": recorded, "_superseded": False}
            new_meta["_supersedes"] = old_client
            self._require_sources([{**staged, "metadata": new_meta}])
            old_meta = copy.deepcopy(old.metadata)
            old_meta.update(_superseded=True, _superseded_at=recorded, _superseded_by=new_client)
            txn = self.collection.transaction()
            try:
                # the read below makes the commit fail if the old record changed in between
                txn.get(old_engine)
                txn.upsert(staged["id"], staged["vector"], new_meta, staged["text"])
                txn.upsert(old_engine, old.vector, old_meta, old.text)
                txn.commit()
            except BaseException:
                if not txn._done:  # noqa: SLF001 - release the snapshot on a failed staging
                    txn.rollback()
                raise
            # read back before the lock goes: an erasure right after it would leave nothing to read
            hit = self.collection.get(staged["id"])
        assert hit is not None
        return self._hit(hit)

    def history(self, doc_id: str, *, scope: str | None = None) -> list[ScopedHit]:
        """The versions of a fact, oldest first: ``doc_id`` with the records it supersedes (found
        through ``_supersedes``, backwards) and those that supersede it (``_superseded_by``,
        forwards). Only the one scope the caller reads is looked in, since a correction always
        stays in its scope. A record that no longer exists (deleted, erased) is skipped and ends the
        walk in that direction; erasure does not cascade along correction links (it does along
        ``derived_from``), and the surviving record keeps the link it was written with. NotFoundError if ``doc_id`` itself is gone."""
        scope = self._read_scope(scope)
        start = self.collection.get(compose_id(scope, _check_client_id(doc_id)))
        if start is None:
            raise NotFoundError(f"no such document: {doc_id!r} in scope {scope!r}")
        seen = {doc_id}
        before: list[Hit] = []
        cur, cur_id = start, doc_id
        while len(before) < MAX_HISTORY:
            prev = cur.metadata.get("_supersedes")
            if not isinstance(prev, str) or prev in seen:
                break
            seen.add(prev)
            found = self.collection.get(compose_id(scope, prev))
            if found is None or found.metadata.get("_superseded_by") != cur_id:
                break  # the id may since have been given to an unrelated record
            cur, cur_id = found, prev
            before.append(cur)
        after: list[Hit] = []
        cur, cur_id = start, doc_id
        while len(after) < MAX_HISTORY:
            nxt = cur.metadata.get("_superseded_by")
            if not isinstance(nxt, str) or nxt in seen:
                break
            seen.add(nxt)
            found = self.collection.get(compose_id(scope, nxt))
            if found is None or found.metadata.get("_supersedes") != cur_id:
                break
            cur, cur_id = found, nxt
            after.append(cur)
        return [self._hit(h) for h in [*reversed(before), start, *after]]

    def mark_used(self, ids: Iterable[str], *, session: str, scope: str | None = None) -> int:
        """Record that the caller used these records of one scope in ``session`` (R25); returns how
        many uses were newly counted.

        A use is a retrieval the client confirms it actually used. It counts at most once per
        (caller, record, session), so repeating a record inside a session adds nothing and the
        call is idempotent. Activation is per caller: only the caller's own uses ever affect the
        caller's ranking (see :mod:`annex.activation`). At most 100 ids, ``session`` is 1-128
        printable characters. Every id must be a record the caller can read now; otherwise nothing
        is recorded and the call fails as a read of that id would (AuthorizationError for a scope
        the caller may not read, NotFoundError for a record that does not exist), so it tells a
        caller nothing that ``get`` would not.
        """
        session = activation.check_session(session)
        if not isinstance(ids, (list, tuple)):
            raise SchemaError("ids must be a list of document ids")
        client_ids = list(dict.fromkeys(_check_client_id(i) for i in ids))
        if not client_ids:
            raise SchemaError("ids must not be empty")
        if len(client_ids) > activation.MAX_IDS:
            raise SchemaError(f"at most {activation.MAX_IDS} ids per call")
        scope = self._read_scope(scope)
        engine_ids = [compose_id(scope, i) for i in client_ids]
        # one hold of the write lock makes check-then-record a single step, so an erasure cannot
        # commit in between and leave entries for a record that is already gone
        with self.collection.write_lock:
            for engine_id, client_id in zip(engine_ids, client_ids, strict=True):
                if self.collection.get(engine_id) is None:
                    raise NotFoundError(f"no such document: {client_id!r} in scope {scope!r}")
            return activation.log_for(self.collection).mark(self.principal.id, engine_ids, session)

    def promote(
        self, doc_id: str, *, from_scope: str, to_scope: str, version: int | None = None
    ) -> ScopedHit:
        """Copy a record the caller may read into a scope the caller may promote into. The
        original author stays on the record, the promoter is added, and nothing is overwritten.

        ``version`` is the one the caller read: if the record has been replaced since, the call fails instead of
        copying text the caller has not seen. Without it, whatever is current is copied, so anyone who may write
        the source scope chooses what that is."""
        if version is not None and (
            isinstance(version, bool) or not isinstance(version, int) or version < 1
        ):
            raise SchemaError("version must be a positive integer")
        from_scope, to_scope = _check_scope(from_scope), _check_scope(to_scope)
        if not self.principal.can_read(from_scope):
            raise AuthorizationError(f"{self.principal.id!r} may not read scope {from_scope!r}")
        if not self.principal.can_promote(to_scope):
            raise AuthorizationError(
                f"{self.principal.id!r} may not promote into scope {to_scope!r}"
            )
        source_id = compose_id(from_scope, _check_client_id(doc_id))
        new_id = compose_id(to_scope, doc_id)
        limit = self.principal.limits.max_records
        # The source is read, checked and copied in one hold of the write lock, as an erasure finds and removes copies:
        # read outside it, an erasure could commit between the read and the write and the copy would outlive it (R19).
        with self.collection.write_lock:
            source = self.collection.get(source_id, include_vector=True)
            if source is None:
                raise NotFoundError(f"no such document: {doc_id!r} in scope {from_scope!r}")
            if version is not None and source.version != version:
                raise ConflictError(
                    f"{doc_id!r} in scope {from_scope!r} is at version {source.version}, not {version}: read it again"
                )
            if source.metadata.get("_superseded") is True:
                raise ConflictError(
                    f"{doc_id!r} in scope {from_scope!r} is superseded; promote its correction"
                )
            meta = copy.deepcopy(source.metadata)
            for key in _LINKS:  # the links name records of the source scope, not of the copy's
                meta.pop(key, None)
            meta.update(
                _scope=to_scope,
                _promoted_by=self.principal.id,
                _promoted_from=from_scope,
                # the record this is ultimately a copy of, kept through chains of promotions, so
                # that erasing the original reaches every copy (R19)
                _origin=source.metadata.get("_origin", source_id),
                _lineage=sorted(ancestors_of(source.metadata) | {source_id}),
                _superseded=False,
            )
            if limit is not None:
                self._check_quota(limit, 1)  # if_version=0 below: it is always a new record
            meta["_recorded"] = self._stamp()  # the copy is a new record: its own time
            try:
                self.collection.upsert(new_id, source.vector, meta, source.text, if_version=0)
            except ConflictError as exc:
                raise ConflictError(f"{doc_id!r} already exists in scope {to_scope!r}") from exc
            hit = self.collection.get(new_id)  # before the lock goes, as in supersede
        assert hit is not None
        return self._hit(hit)

    # -- reads -----------------------------------------------------------------------------
    def get(
        self, doc_id: str, *, scope: str | None = None, include_vector: bool = False
    ) -> ScopedHit | None:
        scope = self._read_scope(scope)
        hit = self.collection.get(
            compose_id(scope, _check_client_id(doc_id)), include_vector=include_vector
        )
        return None if hit is None else self._hit(hit)

    def search(
        self,
        vector=None,
        *,
        text: str | None = None,
        k: int = 10,
        filter: dict | None = None,  # noqa: A002 - mirrors the query DSL name
        scopes: Sequence[str] | None = None,
        sources: Sequence[str] | None = None,
        time_from: str | None = None,
        time_to: str | None = None,
        as_of: str | None = None,
        include_superseded: bool = False,
        prior_weight: float = 0.0,
        **options: Any,
    ) -> ScopedResult:
        """Search the scopes the caller may read (or the subset ``scopes``), optionally only some
        source classes and an event-time range. Every restriction is ANDed with the caller's filter
        outside it, so no filter can widen the search.

        R23 views: by default only current records (not superseded) are searched.
        ``include_superseded=True`` searches every stored version. ``as_of`` (RFC 3339 with an
        explicit offset, as for event times) searches the memory as it stood at that instant:
        records recorded at or before it that were not yet superseded then. Records written before
        R23 have no ``_recorded`` and are never part of an ``as_of`` view. The view is rebuilt from
        what is still stored: a record deleted or erased since T is gone from it (deletion is not
        history).

        R25: ``prior_weight`` w, 0 <= w <= 1 (else SchemaError). At 0 (the default) the search is
        exactly the one without the parameter. At w > 0 the top ``max(4k, 50)`` hits (at most 1000
        and at most the principal's ``max_k``, never fewer than k) are fetched by the normal search and reranked by
        ``score + w * prior``, where ``prior`` is the record's share of the caller's own need among
        the pool: ``exp(B - Bmax) / sum exp(B_j - Bmax)`` over the pool's records the caller has
        used (``B`` the base-level activation, 0 for a record never used; all 0 if none was used,
        which then ranks as the plain search). The share is scale-free in time (multiplying every
        age by a constant changes nothing) and depends on the pool: it answers "which of these
        candidates is most likely needed now". Ties keep the search's order; the top k are
        returned. **This deliberately departs from the exact similarity top-k**: a
        record outside the pool never appears, and one inside it can rise above a closer one. Each
        hit then reports ``similarity`` (the search's score), ``prior`` and ``score`` (combined).
        Only the caller's own uses are consulted."""
        w = activation.check_prior_weight(prior_weight)
        if options.get("certify") and w > 0.0:
            raise SchemaError("certify needs the exact similarity ranking: prior_weight must be 0")
        combined, clause, visible = self._restrict(
            filter, scopes, sources, time_from, time_to, as_of, include_superseded
        )
        pool = k
        if w > 0.0 and isinstance(k, int) and not isinstance(k, bool) and k >= 1:
            pool = min(1000, max(4 * k, 50))
            if self.principal.limits.max_k is not None:  # what one search may rank, not only return
                pool = min(pool, self.principal.limits.max_k)
            pool = max(k, pool)
        result = self.collection.search(
            vector,
            text=text,
            k=pool,
            filter=combined,
            scope_visible=visible,
            corpus_filter=clause,
            diagnose_filter=filter,
            scope_numbers=not self.principal.admin,
            **options,
        )
        hits = [self._hit(h) for h in result.hits]
        if w > 0.0:
            hits = self._rerank(hits, result.hits, w, k)
        if self.principal.admin:
            plan, scanned = dict(result.plan), result.candidates_scanned
        else:  # counts and selectivity describe the whole collection, which is not theirs
            plan = {key: result.plan[key] for key in _PLAN_PUBLIC if key in result.plan}
            scanned = len(hits)
        if w > 0.0:
            plan["prior_weight"], plan["pool"] = w, pool
        return ScopedResult(hits, result.took_ms, scanned, plan, result.certificate, result.bundle)

    def _restrict(
        self,
        filter: dict | None,  # noqa: A002 - mirrors the query DSL name
        scopes: Sequence[str] | None,
        sources: Sequence[str] | None,
        time_from: str | None,
        time_to: str | None,
        as_of: str | None,
        include_superseded: bool,
    ) -> tuple[dict | None, dict | None, Callable[[str], bool] | None]:
        """Everything that limits what this caller's query may see, ANDed with the caller's own filter outside it:
        ``(filter to run, the read clause, the visible scopes)``. One place for single and batch searches, so that
        the two can never be scoped differently."""
        clause, visible = self._read_clause(scopes)
        if filter is not None and not isinstance(filter, dict):
            raise SchemaError("filter must be a JSON object")
        _refuse_lineage(filter)
        restrictions = [] if clause is None else [clause]
        if sources is not None:
            restrictions.append(_source_clause(sources))
        if time_from is not None or time_to is not None:
            restrictions.append(_time_clause(time_from, time_to))
        view = _view_clause(as_of, include_superseded)
        if view is not None:
            restrictions.append(view)
        parts = ([filter] if filter else []) + restrictions
        combined = None if not parts else parts[0] if len(parts) == 1 else {"$and": parts}
        return combined, clause, visible

    def search_many(
        self,
        vectors,
        *,
        k: int = 10,
        ef: int | None = None,
        filter: dict | None = None,  # noqa: A002 - mirrors the query DSL name
        scopes: Sequence[str] | None = None,
        sources: Sequence[str] | None = None,
        time_from: str | None = None,
        time_to: str | None = None,
        as_of: str | None = None,
        include_superseded: bool = False,
    ) -> BatchResult:
        """Many vector queries on one snapshot, each scoped exactly as :meth:`search` scopes one (same restrictions,
        same current-records view by default); row ``i`` is what ``search(vectors[i], k=k)`` returns, with ids as the
        caller wrote them. A restricted batch is answered query by query, so a tenant's rows are never reached by a
        shared fast path. No ``prior_weight`` and no certificate: those need the single search. Charging the request
        budget one per query is the caller's job (the HTTP route and the MCP tool do)."""
        combined, _clause, _visible = self._restrict(
            filter, scopes, sources, time_from, time_to, as_of, include_superseded
        )
        result = self.collection.search_many(vectors, k=k, ef=ef, filter=combined)
        plan = {key: result.plan[key] for key in (*_PLAN_PUBLIC, "queries") if key in result.plan}
        if self.principal.admin:
            plan = dict(result.plan)
        return replace(result, ids=[[split_id(i)[1] for i in row] for row in result.ids], plan=plan)

    def _fence(self) -> dict | None:
        """The clause that confines verification to what this caller may read."""
        return self._read_clause(None)[0]

    def _own_numbers(self, certificate: Any) -> bool:
        return self.principal.admin or (
            isinstance(certificate, dict) and certificate.get("numbering") == "scope"
        )

    def verify(self, certificate: dict, vector, *, trusted_keys: list[str] | None = None) -> dict:
        """Check a certificate from :meth:`search` over the rows this caller may read. Whatever filter the certificate names, rows
        outside the caller's scopes are not looked at, so a certificate cannot be used to probe another tenant's data; one that
        claims such rows simply fails its scope digest.

        Only an administrator may check a certificate that carries collection-wide numbers (its own, or one issued before
        scoped certificates had numbers of their own): asking about one sequence number after another would show the
        current one, and with it every scope's writes."""
        _refuse_lineage(certificate)
        if not self._own_numbers(certificate):
            return {"ok": False, "checks": [("numbered for this caller", False, _NOT_OWN_NUMBERS)]}
        return self.collection.verify(
            certificate, vector, confine=self._fence(), trusted_keys=trusted_keys
        )

    def export_proof_bundle(self, certificate: dict, vector, *, compact: bool = False) -> dict:
        _refuse_lineage(certificate)
        if not self._own_numbers(certificate):
            raise SchemaError(_NOT_OWN_NUMBERS)
        return self.collection.export_proof_bundle(
            certificate, vector, confine=self._fence(), compact=compact
        )

    def _rerank(self, hits: list[ScopedHit], raw: list[Hit], w: float, k: int) -> list[ScopedHit]:
        """The R25 combination: ``score + w * prior`` over the pool, stable, top ``k``."""
        priors = activation.log_for(self.collection).priors(
            self.principal.id,
            [h.id for h in raw],
            activation._now_us(),  # noqa: SLF001
        )
        scored = []
        for hit, base in zip(hits, raw, strict=True):
            found = priors[base.id]
            prior = None if found is None else found[1]
            scored.append((base.score + w * (prior or 0.0), hit, prior))
        scored.sort(key=lambda x: -x[0])  # sorted() is stable: ties keep the search's order
        out = []
        for combined, hit, prior in scored[:k]:
            hit.similarity, hit.prior, hit.score = hit.score, prior, combined
            out.append(hit)
        return out

    def _hit(self, hit: Hit) -> ScopedHit:
        scope, doc_id = split_id(hit.id)
        m = hit.metadata
        # R27: what this record was made from, those of its sources the caller may read
        sources = [split_id(i) for i in m.get("_derived_from", ())]
        shown = {s for s in {s for s, _ in sources} if s is not None and self.principal.can_read(s)}
        return ScopedHit(
            id=doc_id,
            score=hit.score,
            metadata=copy.deepcopy({k: v for k, v in m.items() if not k.startswith(RESERVED)}),
            text=hit.text,
            vector=hit.vector,
            version=hit.version,
            provenance={
                "scope": scope,
                "by": m.get("_by"),
                "promoted_by": m.get("_promoted_by"),
                "promoted_from": m.get("_promoted_from"),
                "derived_from": [{"id": i, "scope": s} for s, i in sources if s in shown],
                # whether it was also made from something in a scope named nowhere here: whoever may erase there can
                # take away this record, and every record made from it
                "hidden_sources": _beyond({scope, m.get("_promoted_from"), *shown}, m),
                # None for records written before R22 and R24 existed
                "source": m.get("_source"),
                "time": None if m.get("_time") is None else format_time(m["_time"]),
                # R23: None for records written before it existed
                "recorded": None if m.get("_recorded") is None else format_time(m["_recorded"]),
                "supersedes": m.get("_supersedes"),
                "superseded_by": m.get("_superseded_by"),
                "superseded_at": (
                    None if m.get("_superseded_at") is None else format_time(m["_superseded_at"])
                ),
            },
        )


def open_scoped(db: Database, name: str, principal: Principal) -> ScopedCollection:
    """Open a collection for a principal, refusing names it may not use before anything is looked
    up (so a refusal says nothing about which collections exist)."""
    if not principal.can_use(name):
        raise AuthorizationError(f"{principal.id!r} may not use collection {name!r}")
    return ScopedCollection(db.open_collection(name), principal)
