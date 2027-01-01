"""The public engine API: :class:`Database`, :class:`Collection`, transactions.

This module wires together every other layer:

    Database  ->  Collection  ->  { LSMStore, VectorIndex, BM25Index, MVCC }

Design notes
------------
*Internal keys are dense integers.*  Every document version gets one; the vector
index, the BM25 index and the MVCC version table are all keyed by it, so the
three subsystems stay in lock-step without any string hashing on the hot path.

*Visibility is a predicate, not a rebuild.*  Updating a document does not touch
the graph; it allocates a new key and marks the old version dead.  Reads pass a
visibility predicate into the index, so old snapshots keep working and writers
never block readers.

*Everything is crash-safe.*  A mutation is durable in the WAL before it is
acknowledged, and reopening a collection replays segments then the WAL tail and
rebuilds the in-memory indexes deterministically, except that a graph saved by
this machine is brought up to date instead of built (:mod:`annex.graph_file`).
"""

from __future__ import annotations

import bisect
import contextlib
import copy
import errno
import functools
import itertools
import json
import logging
import math
import operator
import os
import random
import shutil
import socket
import sys
import threading
import time
import unicodedata
import weakref
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any, TypeVar, cast

import numpy as np

from .certify import (
    ScopeDigests,
    build_certificate,
    certificate_filter,
    export_proof_bundle,
    require_certifiable,
    verify_certificate,
)
from .config import PRIVATE_DIR, CollectionConfig, StorageConfig, check_name
from .errors import (
    ConfigError,
    ConflictError,
    CorruptionError,
    DatabaseLockedError,
    IndexError_,
    NotFoundError,
    QueryError,
    SchemaError,
    TransactionError,
)
from .graph_file import GraphFile
from .index import build_index
from .index.space import PQSpace
from .kernel import info as kernel_info
from .mvcc import INF, Snapshot, SnapshotNames, SnapshotRegistry, Version
from .query.diagnostics import FieldStats
from .query.filter import Filter, compile_filter
from .query.fusion import reciprocal_rank_fusion
from .query.index_plan import index_mask, index_set
from .query.payload import PayloadIndex, intersect_sorted
from .query.planner import PlannedQuery, QueryPlanner, Strategy
from .signing import SigningKey, sign_certificate
from .storage import LSMStore, StoredRecord
from .storage.sealed import read_sealed, write_sealed
from .storage.shred import fsync_dir, shred
from .text import BM25Index, Tokenizer
from .types import (
    BatchResult,
    DocId,
    ErasureReceipt,
    Hit,
    IndexKind,
    Metadata,
    Metric,
    Record,
    SearchResult,
    Seq,
)
from .util.fsmode import is_link, private_opener, require_own_directory, warn_if_shared
from .util.math import (
    NORM_FLOOR,
    checked_norm,
    l2_normalize,
    normalize_checked,
    score_from_distance,
    scores_from_distances,
    validate_vector,
)
from .util.timing import Stopwatch

_R = TypeVar("_R")  # what a read returns: a SearchResult, or a BatchResult

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl

CONFIG_FILE = "collection.json"
#: where a collection is built before it takes its name (an atomic import). No collection can be called this: a name
#: holds no dot. It holds only work in progress, and what a crash left there is removed at the next open
STAGING_DIR = ".import-staging"
#: per-scope version serials: the highest number each scope may have issued (see `Collection._next_scope_version`)
SCOPE_VERSIONS_FILE = "scope_versions.json"
#: the directory lock. It lives in the database root, never in a collection directory, and it is
#: never deleted: removing a lock file that a holder has open lets a second holder lock a new inode.
_log = logging.getLogger("annex.db")

LOCK_FILE = "annex.lock"
MAX_ID_CHARS = 4096
#: how far from 1 a vector's norm may be and still be taken as unit length: float32 normalisation leaves a norm within
#: about 1.2e-7 of 1 (checked for dimensions 2 to 4,096 in tests/test_reopen_bits.py), and this is twice that
UNIT_TOLERANCE = 2.4e-7
#: limits that keep every stored record readable back over JSON: deeper nesting breaks encoders
#: (a 500-deep document made every read that returned it fail), and one record must not be able to
#: exhaust memory for the readers that return it
MAX_METADATA_DEPTH = 32
MAX_METADATA_BYTES = 1 << 20
MAX_TEXT_CHARS = 1 << 20
#: a query's text is scored token by token (~1.5 s per MB); real queries are far shorter
MAX_QUERY_TEXT_CHARS = 1 << 16


def _depth(value: Any) -> int:
    """Nesting depth of a JSON-like value, computed without recursion."""
    deepest, stack = 0, [(value, 1)]
    while stack:
        node, level = stack.pop()
        if isinstance(node, dict):
            node = list(node.values())
        if isinstance(node, (list, tuple)):
            deepest = max(deepest, level)
            if level > MAX_METADATA_DEPTH:
                return level
            stack.extend((child, level + 1) for child in node)
    return deepest


def _check_id(doc_id: Any) -> None:
    """A delete names its document by a string id; anything else (a list, a number) is the caller's mistake."""
    if not isinstance(doc_id, str):
        raise SchemaError(f"document id must be a string, not {type(doc_id).__name__}")


def _is_utf8(s: str) -> bool:
    """Whether ``s`` encodes to UTF-8, i.e. holds no lone surrogate."""
    try:
        s.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


#: metadata naming the records a record was made from. A client's filter may not use it and filter diagnostics do
#: not count it: the ids in it can belong to scopes the reader may not read
LINEAGE_FIELDS = ("_lineage", "_derived_from", "_origin")


def ancestors_of(metadata: Metadata) -> set[str]:
    """Every record this one was made from, directly or not (R27): the set written with it (``_lineage``) and, for a
    promoted copy, its original. Ids only, because an erasure removes every version of an id."""
    lineage = metadata.get("_lineage")
    out = {i for i in lineage if isinstance(i, str)} if isinstance(lineage, list) else set()
    origin = metadata.get("_origin")
    if isinstance(origin, str):
        out.add(origin)
    return out


def _countable(metadata: Metadata) -> Metadata:
    """``metadata`` as filter diagnostics may see it."""
    if not any(k in metadata for k in LINEAGE_FIELDS):
        return metadata
    return {k: v for k, v in metadata.items() if k not in LINEAGE_FIELDS}


def _scope_group(metadata: Metadata) -> str | None:
    """The confinement group of a document for lexical statistics: its string ``_scope``."""
    scope = metadata.get("_scope")
    return scope if isinstance(scope, str) else None


_ATOMS = frozenset((str, int, float, bool, type(None)))


def _copy_json(value):
    """A copy no caller can use to change what is stored.  Metadata is JSON (checked on write), so a scalar is shared
    (it is immutable) and only dicts and lists are rebuilt: about three times faster than ``copy.deepcopy`` (0.45 against 1.28
    microseconds for a five-key dict, measured 2026-12-16), and a search makes one copy per hit."""
    kind = type(value)
    if kind is str or kind is int or kind is float or kind is bool or value is None:
        return value
    if kind is dict:
        return {k: v if type(v) in _ATOMS else _copy_json(v) for k, v in value.items()}
    if kind is list:
        return [_copy_json(v) for v in value]
    return copy.deepcopy(value)


def _check_record(doc_id: DocId, metadata: Metadata, text: str | None = None) -> Metadata:
    """Reject records clients could not address or read back, before any write.

    Ids must survive URLs; metadata must be strict JSON (no NaN or Infinity, which strict
    parsers reject), at most MAX_METADATA_DEPTH deep and MAX_METADATA_BYTES long; text is capped.
    Every string must be valid Unicode (no lone surrogate), because the log stores UTF-8 and
    every reader returns UTF-8: such a string was accepted, then failed the write half-way (which
    stopped all writes) or every later read of the record.
    """
    if not isinstance(doc_id, str) or not doc_id:
        raise SchemaError("document id must be a non-empty string")
    if len(doc_id) > MAX_ID_CHARS or "\x00" in doc_id:
        raise SchemaError(
            f"document id must be at most {MAX_ID_CHARS} characters and contain no NUL"
        )
    if not _is_utf8(doc_id):
        raise SchemaError(f"document id {doc_id!r} is not valid Unicode (a lone surrogate)")
    if any(part in (".", "..") for part in doc_id.split("/")):
        raise SchemaError(
            f"document id {doc_id!r} has a '.' or '..' path segment, which HTTP clients rewrite"
        )
    if not isinstance(metadata, dict):
        raise SchemaError(f"metadata of {doc_id!r} must be a JSON object")
    if _depth(metadata) > MAX_METADATA_DEPTH:
        raise SchemaError(f"metadata of {doc_id!r} is nested deeper than {MAX_METADATA_DEPTH}")
    try:
        encoded = json.dumps(metadata, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise SchemaError(f"metadata of {doc_id!r} is not strict JSON: {exc}") from exc
    if len(encoded) > MAX_METADATA_BYTES:
        raise SchemaError(f"metadata of {doc_id!r} exceeds {MAX_METADATA_BYTES} bytes as JSON")
    # ``encoded`` escapes every non-ASCII character, so it hides a lone surrogate; the raw form
    # shows one, in a key or a value at any depth
    if not _is_utf8(json.dumps(metadata, ensure_ascii=False)):
        raise SchemaError(
            f"metadata of {doc_id!r} holds a string that is not valid Unicode (a lone surrogate)"
        )
    if text is not None and (not isinstance(text, str) or len(text) > MAX_TEXT_CHARS):
        raise SchemaError(
            f"text of {doc_id!r} must be a string of at most {MAX_TEXT_CHARS} characters"
        )
    if text is not None and not _is_utf8(text):
        raise SchemaError(f"text of {doc_id!r} is not valid Unicode (a lone surrogate)")
    # the engine keeps its own copy, equal to what recovery would read back: a caller that
    # mutates its dict after the write must not change stored state or stale the payload index
    return json.loads(encoded)


class Transaction:
    """Buffered, atomically-applied group of writes with conflict detection.

    Writes are staged in memory and applied under the collection lock at commit
    time.  If any document staged by this transaction was modified by another
    committed transaction after this one started, the commit raises
    :class:`ConflictError` (optimistic concurrency control, first-committer-wins).
    """

    def __init__(self, collection: Collection) -> None:
        self.collection = collection
        with collection._lock:  # noqa: SLF001 - same module
            self.start_seq: Seq = collection.current_seq
            self._handle = collection._snapshots.acquire(self.start_seq)  # noqa: SLF001
        # a transaction dropped without commit, rollback or a with block would pin vacuum forever
        weakref.finalize(self, collection._snapshots.release, self._handle)  # noqa: SLF001
        self._ops: list[tuple[str, tuple[Any, ...]]] = []
        self._touched: set[DocId] = set()
        self._reads: dict[DocId, Seq] = {}  # doc -> visible sequence when this transaction read it
        self._done = False

    # -- reads ----------------------------------------------------------
    def get(self, doc_id: DocId, *, include_vector: bool = False) -> Hit | None:
        """Read the latest committed version; commit fails if it changes before then.

        Read-modify-write through this method cannot lose a concurrent update, even when the
        transaction was opened long before the read.
        """
        self._check_open()
        coll = self.collection
        with coll._lock:  # noqa: SLF001 - same module
            self._reads[doc_id] = coll.current_seq
            return coll.get(doc_id, include_vector=include_vector)

    # -- staging --------------------------------------------------------
    def upsert(
        self,
        doc_id: DocId,
        vector,
        metadata: Metadata | None = None,
        text: str | None = None,
    ) -> Transaction:
        self._check_open()
        _check_id(doc_id)
        self._ops.append(("upsert", (doc_id, vector, metadata or {}, text)))
        self._touched.add(doc_id)
        return self

    def delete(self, doc_id: DocId) -> Transaction:
        self._check_open()
        _check_id(doc_id)
        self._ops.append(("delete", (doc_id,)))
        self._touched.add(doc_id)
        return self

    def _check_open(self) -> None:
        if self._done:
            raise TransactionError("transaction already finished")

    # -- lifecycle ------------------------------------------------------
    def commit(self) -> int:
        self._check_open()
        try:
            applied = self.collection._commit_transaction(self)  # noqa: SLF001
        finally:
            self._done = True
            self.collection._snapshots.release(self._handle)  # noqa: SLF001
        return applied

    def rollback(self) -> None:
        self._ops.clear()
        self._done = True
        self.collection._snapshots.release(self._handle)  # noqa: SLF001

    def __len__(self) -> int:
        return len(self._ops)

    def __enter__(self) -> Transaction:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None:
            self.rollback()
        elif not self._done:
            self.commit()


def record_owner(meta: Metadata) -> str | None:
    """Whose quota a record counts against: its promoter, else its author, else nobody."""
    for key in ("_promoted_by", "_by"):
        who = meta.get(key)
        if isinstance(who, str):
            return who
    return None


class _LiveView:
    """Which keys a snapshot sees, for one state of the visibility arrays (read-only).

    ``gen`` and ``snap`` say what it was computed from, so it can be reused for as long as the
    arrays have not changed; ``log`` and ``end`` say how much of the write log they held then, so the
    next view can start from this one (:func:`_patched_mask`).  ``bits`` indexes the mask as Python
    bools (cheaper per call than a NumPy scalar); ``keys`` is the ascending array of visible keys,
    built on first use, and :meth:`with_text` those of them that carry text, likewise.
    """

    __slots__ = ("gen", "snap", "mask", "bits", "log", "end", "_keys", "_texted")

    def __init__(self, gen: int, snap: Seq, mask: np.ndarray, log: _WriteLog, end: int) -> None:
        mask.flags.writeable = False
        self.gen, self.snap, self.mask = gen, snap, mask
        self.log, self.end = log, end
        # a memoryview of a bool array yields Python bools; typeshed types its items as int
        self.bits = cast("memoryview[bool]", memoryview(mask))
        self._keys: np.ndarray | None = None
        self._texted: np.ndarray | None = None

    @property
    def keys(self) -> np.ndarray:
        keys = self._keys
        if keys is None:
            keys = np.flatnonzero(self.mask)
            keys.flags.writeable = False
            self._keys = keys
        return keys

    def with_text(self, versions: dict[int, Version]) -> np.ndarray:
        """The visible keys whose version has text, ascending: the documents BM25 statistics are over."""
        keys = self._texted
        if keys is None:
            # (a version erased or renumbered under us: that moves ``gen``, so this view is not used again, and the epoch,
            # so `_consistent_read` runs the search that asked again)
            found = [
                key
                for key in self.keys.tolist()
                if (ver := versions.get(key)) is not None and ver.text
            ]
            keys = np.array(found, dtype=np.int64)
            keys.flags.writeable = False
            self._texted = keys
        return keys


#: ``(floor, entries)``: an entry ``(seq, key)`` for each change to the visibility arrays with a sequence number above
#: ``floor``, ascending, only ever appended to. A new log is begun rather than this one cut.
_WriteLog = tuple[Seq, list[tuple[Seq, int]]]


def _patched_mask(
    view: _LiveView,
    snap: Seq,
    born: np.ndarray,
    dead: np.ndarray,
    n: int,
    log: _WriteLog,
    end: int,
) -> np.ndarray | None:
    """``view``'s mask brought to ``snap`` and to ``born`` / ``dead`` by looking again only at the keys that can differ,
    or ``None`` when the log cannot name them or a full pass is cheaper."""
    floor, entries = log
    low = min(view.snap, snap)
    if view.log is not log or view.end > end or low < floor:
        return None
    # written since the view was made, or born or dead between its sequence number and ``snap``
    start = min(view.end, bisect.bisect_left(entries, (low + 1,), 0, end))
    if end - start > max(64, n >> 6):
        return None
    keys = np.array([key for _, key in entries[start:end]], dtype=np.int64)
    keys = keys[keys < n]  # (a write cut off between its entry and the arrays)
    mask = np.zeros(n, dtype=bool)
    mask[: len(view.mask)] = view.mask  # a copy: a reader may still hold the old one
    mask[keys] = (born[keys] <= snap) & (snap < dead[keys])
    return mask


def _mask_test(mask: np.ndarray) -> Callable[[int], bool]:
    """The per-key test that reads ``mask``; the mask goes along, so a native graph search needs no callback."""
    # a memoryview of a bool array yields Python bools; typeshed types its items as int
    bits = cast("memoryview[bool]", memoryview(mask))

    def allow(key: int) -> bool:
        try:
            return bits[key]
        except IndexError:  # a version being written right now: born after the snapshot
            return False

    allow.mask = mask  # type: ignore[attr-defined]
    return allow


def _finite_number(value: object) -> bool:
    if type(value) is float:  # the common case, asked twice per search
        return math.isfinite(value)
    if isinstance(value, bool) or not isinstance(value, int | float | np.integer | np.floating):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


#: ``diagnose_filter`` left out: diagnose the search's own filter
_OWN_FILTER: Any = object()


class Collection:
    """A set of vectors sharing one dimensionality, metric and index."""

    _lock_token: object = None  # keeps its Database's lock (see _Held)

    def __init__(
        self,
        directory: str | Path,
        config: CollectionConfig,
        *,
        erasures: dict[str, Seq] | None = None,
    ) -> None:
        self.dir = Path(directory)
        require_own_directory(self.dir)
        self.dir.mkdir(mode=PRIVATE_DIR, parents=True, exist_ok=True)
        self.config = config
        self._lock = threading.RLock()
        self._snapshots = SnapshotRegistry()
        self._scope_digests = ScopeDigests()  # of the scopes certified lately; see the class
        self.planner = QueryPlanner()

        self._store = LSMStore(self.dir / "data", config.dim, config.storage, erasures=erasures)
        self._index = build_index(config, capacity=max(1024, len(self._store) * 2))
        self._graph_file = GraphFile(self._store, config)
        self._loaded_rows = 0  # of the graph this open found saved; the rest it built
        self._bm25 = BM25Index(Tokenizer()) if config.enable_text_index else None

        self._versions: dict[int, Version] = {}
        self._vis_init()
        self._payload = PayloadIndex(self._lock)  # readers build its lists lazily, under this lock
        self._fields = FieldStats()  # value kinds per metadata field, for filter diagnostics
        #: the same, per ``_scope`` value, so a caller confined to some scopes is diagnosed from
        #: those scopes alone (a suggestion or a quoted value must not come from another tenant)
        self._fields_by_scope: dict[str, FieldStats] = {}
        #: live records per owner (see :func:`record_owner`); zero entries are deleted, so memory
        #: is bounded by the number of owners
        self._owner_counts: Counter[str] = Counter()
        self._sample: list[int] = []  # reservoir of keys for selectivity estimation
        self._sample_seen = 0
        self._sample_rng = random.Random(0)
        self._current: dict[DocId, int] = {}
        self._deleted_at: dict[DocId, Seq] = {}  # for write-write conflicts on deleted ids
        self._broken: str | None = None  # set when a commit failed half-way (e.g. disk full)
        self._closed = False  # see `close`
        #: index rows of vacuumed versions, still navigable in the graph; erasure must reach them
        self._retired: dict[DocId, list[int]] = {}
        #: everything any version of an id seen since the open was made from, vacuumed versions included: an erasure
        #: must find the index rows they left (never what a new record is made from: that names its versions)
        self._seen_ancestors: dict[DocId, set[str]] = {}
        #: per scope written since the open: the sequence of the last write, delete or erasure that changed its rows, and
        #: the last birth, death or erasure of a version that is no longer in the table (see `_last_change`)
        self._scope_changed: dict[str, Seq] = {}
        self._scope_dropped: dict[str, Seq] = {}
        #: what a snapshot is called in a confined caller's certificate
        self._snapshot_names = SnapshotNames(self._store.digest("snapshot\x00"))
        self._redactions: list[
            Seq
        ] = []  # sequence numbers of erasures, reported to older snapshots
        self._next_key = 0
        self._erase_listeners: list[Callable[[list[DocId]], object]] = []
        # per-scope version serials (see `_next_scope_version`): the next to issue, the highest the disk allows
        self._scope_next: dict[str, int] = {}
        self._scope_ceiling: dict[str, int] = {}
        self._scope_file = self.dir / SCOPE_VERSIONS_FILE
        self._scope_disk: dict[str, int] = self._load_scope_ceilings()
        self._rebuild_from_store()
        self._visible_seq: Seq = self._store.seq
        if self._bm25 is not None:
            self._bm25.restart(self._visible_seq)
        self._opened_at: Seq = self._store.seq
        self._finish_lineage()
        self._save_graph()

    # ------------------------------------------------------------------
    # construction / persistence
    # ------------------------------------------------------------------
    @property
    def name(self) -> str:
        return self.config.name

    @property
    def metric(self) -> Metric:
        return self.config.metric

    @property
    def current_seq(self) -> Seq:
        """The last sequence number whose write is complete: snapshots never see half a transaction."""
        return self._visible_seq

    def __len__(self) -> int:
        return len(self._current)

    def __contains__(self, doc_id: object) -> bool:
        return doc_id in self._current

    def _write_config(self) -> None:
        write_sealed(self.dir / CONFIG_FILE, self.config.to_dict())

    # ------------------------------------------------------------------
    # per-scope version serials (T041)
    # ------------------------------------------------------------------
    #: serials are reserved from disk this many at a time, so a crash can skip at most this many numbers
    SCOPE_SERIAL_BLOCK = 64

    def _load_scope_ceilings(self) -> dict[str, int]:
        if not self._scope_file.exists():
            return {}
        payload, _ = read_sealed(self._scope_file)
        return {str(k): int(v) for k, v in payload.get("scopes", {}).items()}

    def _save_scope_ceilings(self, ceilings: dict[str, int]) -> None:
        self._scope_disk = dict(ceilings)
        write_sealed(self._scope_file, {"scopes": ceilings})

    def _scope_label(self, scope: str) -> str:
        """The name a scope goes by in ``scope_versions.json``: a keyed digest, so that the file never holds the scope's
        own name (a tenant or data-subject identifier that an erasure is meant to leave no trace of)."""
        return self._store.digest("scope\x00" + scope).hex()

    def _next_scope_version(self, scope: str) -> int:
        """The next version serial of ``scope``: 1, 2, 3 ... counting only that scope's own writes.

        Record versions used to be the collection-wide commit sequence, so a tenant reading its versions back saw
        gaps that equalled other tenants' writes. The serial never goes backwards and is never reused, across
        restarts too: numbers are reserved from disk in blocks, and a clean close writes the exact next number, so a
        restart is gapless and a crash skips at most ``SCOPE_SERIAL_BLOCK`` numbers (which shows a scope that the
        process crashed, nothing about anyone else). Callers hold the collection lock.
        """
        label = self._scope_label(scope)
        n = self._scope_next.get(label)
        if n is None:
            n = self._scope_disk.get(label, 0) + 1  # above everything a past run could have issued
            self._scope_ceiling[label] = n - 1
        if n > self._scope_ceiling[label]:
            self._scope_ceiling[label] = n + self.SCOPE_SERIAL_BLOCK - 1
            self._save_scope_ceilings({**self._scope_disk, **self._scope_ceiling})
        self._scope_next[label] = n + 1
        return n

    def _rebuild_from_store(self) -> None:
        """Reconstruct MVCC tables and in-memory indexes after a restart."""
        records = sorted(
            (r for r in self._store.iter_live() if r.vector is not None), key=lambda r: r.seq
        )
        if not records:
            return
        saved = dict(self._scope_disk)
        space = self._index.space
        if isinstance(space, PQSpace):
            space.train(np.stack([r.vector for r in records if r.vector is not None]))
        bulk, first = False, 0
        if self.config.index is IndexKind.HNSW:
            vectors = np.stack([self._restore(r.vector) for r in records])
            seqs = np.array([r.seq for r in records], dtype=np.int64)
            found = self._graph_file.load(seqs, vectors)
            if found is not None:
                self._index, self._loaded_rows = found
            bulk, first = self._index.bulk_build, self._loaded_rows
            # the graph is built in planned batches on every core, before any record is registered
            if bulk and first < len(records):
                self._index.add_many(np.arange(first, len(records)), vectors[first:])
        for rec in records:
            key = self._next_key
            self._next_key += 1
            if not bulk and key >= first:
                self._index.add(key, self._restore(rec.vector))
            if self._bm25 is not None and rec.text:
                self._bm25.add(key, rec.text, group=_scope_group(rec.metadata))
            self._versions[key] = Version(key, rec.id, rec.seq, INF, rec.metadata, rec.text)
            self._note_serial(self._versions[key])
            self._vis_set(key, rec.seq, INF)
            self._payload.add(key, rec.metadata)
            self._stats_add(rec.metadata)
            self._owner_add(rec.metadata)
            self._note_ancestors(rec.id, rec.metadata)
            self._note_sample(key)
            self._current[rec.id] = key
        if self._scope_disk != saved:
            # kept now, not at close: the old record may be deleted in a session that writes nothing else
            with contextlib.suppress(OSError):
                self._save_scope_ceilings(dict(self._scope_disk))

    def _note_serial(self, ver: Version) -> None:
        """A record read back from disk: its version raises the floor for its scope (belt and braces beside the file, but
        not for a record older than the serials: it shows its commit sequence, and no later version may be that number)."""
        scope = ver.metadata.get("_scope")
        if isinstance(scope, str):
            label = self._scope_label(scope)
            if ver.version > self._scope_disk.get(label, 0):
                self._scope_disk[label] = ver.version

    def _prepare(self, vector) -> np.ndarray:
        vec = validate_vector(vector, self.config.dim, self.config.dtype)
        if not self.metric.normalizes:
            return vec
        norm32 = checked_norm(
            vec
        )  # a zero, too short or too long vector would be stored off unit length
        wide = vec.astype(np.float64)
        norm = float(np.sqrt(np.dot(wide, wide)))
        if abs(norm - 1.0) <= UNIT_TOLERANCE:
            # Already unit length up to float32 rounding, which is what a vector read back from this engine (an export,
            # a copy, a replica's snapshot) is. float32 normalisation is not idempotent: scaling it again moves the
            # last bits of about a third of such rows, so an export followed by an import would not give the same
            # collection. Keeping it makes writing the same vector twice give the same bits.
            return vec
        return normalize_checked(vec, norm32)  # l2_normalize(vec) without a second norm

    def _prepare_rows(self, matrix: np.ndarray) -> np.ndarray:
        """:meth:`_prepare` of every row of a float32 ``(n, dim)`` matrix at once, bit for bit, as a new array. A batch
        with a row that ``_prepare`` would refuse goes row by row, so the error is the same one."""
        given = np.array(
            matrix, dtype=np.float32, order="C"
        )  # our copy: the walk reads it without the GIL

        def one_by_one() -> np.ndarray:
            return np.array([self._prepare(row) for row in given], dtype=np.float32)

        if self.config.dtype != "float32" or not np.isfinite(given).all():
            return one_by_one()
        if not self.metric.normalizes:
            return given
        with np.errstate(over="ignore", under="ignore"):
            norms = np.linalg.norm(given, axis=-1, keepdims=True)
        usable = (norms[:, 0].astype(np.float64) >= NORM_FLOOR) & np.isfinite(norms[:, 0])
        if not (usable.all() and given.any(axis=1).all()):
            return one_by_one()
        wide = given.astype(np.float64)
        off = np.abs(np.sqrt(np.einsum("ij,ij->i", wide, wide)) - 1.0)
        rows = given.copy()
        scale = off > UNIT_TOLERANCE
        rows[scale] = normalize_checked(given[scale], norms[scale])
        # ``einsum`` may sum in another order than ``_prepare``'s ``dot``: a row on the line is asked of ``_prepare``
        for i in np.flatnonzero(np.abs(off - UNIT_TOLERANCE) < 1e-9).tolist():
            rows[i] = self._prepare(given[i])
        return rows

    def _restore(self, vector) -> np.ndarray:
        """A vector read back from the store. Writes store the prepared (for cosine, normalised) vector, and float32
        normalisation is not idempotent: normalising it again on reopen changed the last bits of some rows, and with them
        scores and certificates made before the restart. So a unit vector is kept bit for bit; only a row that is not unit
        length (none is written today) is normalised as a write would."""
        vec = validate_vector(vector, self.config.dim, self.config.dtype)
        if self.metric.normalizes and vec.any():
            norm = float(np.sqrt(np.dot(vec.astype(np.float64), vec.astype(np.float64))))
            if abs(norm - 1.0) > 1e-4:
                return l2_normalize(vec)
        return vec

    # ------------------------------------------------------------------
    # writes
    # ------------------------------------------------------------------
    def upsert(
        self,
        doc_id: DocId,
        vector,
        metadata: Metadata | None = None,
        text: str | None = None,
        *,
        if_version: int | None = None,
    ) -> Seq:
        """Insert or replace one document; returns the commit sequence number.

        ``if_version`` makes the write conditional (compare-and-set): it applies only if the
        document is still at that version (``0``: only if it does not exist). Stateless agents
        read a version with :meth:`get` and send it back, so a concurrent update is a
        :class:`ConflictError`, never a silent overwrite.
        """
        with self._lock:
            self._check_writable()
            self._check_version(doc_id, if_version)
            owned = _check_record(doc_id, metadata or {}, text)
            self._write([("upsert", (doc_id, self._prepare(vector), owned, text))], txn=False)
            return self._store.seq

    def _check_writable(self) -> None:
        if self._broken:
            raise CorruptionError(self._broken)

    def _outcome(self) -> str:
        """What became of a write that failed to reach the log."""
        if self._store.wal.failed:
            return "could not be removed from the log, so reopening may find it"
        return "was rolled back"

    def _break(self, reason: str) -> None:
        """Refuse writes until reopen; the store refuses too, so nothing in memory is flushed."""
        self._broken = self._broken or reason
        self._store.failed = self._store.failed or reason

    def _write(
        self, ops: Sequence[tuple[str, tuple[Any, ...]]], *, txn: bool, bulk: bool = False
    ) -> int:
        """Log validated ``ops`` (upserts and deletes) in one append, then apply them in memory.

        Nothing in memory changes until the log holds the whole write, so a write that fails to
        log leaves no trace: the log is cut back to where it was, and no index, sequence number or
        scope serial keeps anything of it. An I/O error still refuses later writes until reopen,
        which replays what the disk really holds. A failure after the log (a bug, memory) withdraws
        the frames again, so the write stays failed after a restart too. Returns the number of
        operations applied (a delete of an absent id is none). Callers hold the lock and have
        validated every record.
        """
        self._check_writable()
        serials = dict(self._scope_next), dict(self._scope_ceiling), dict(self._scope_disk)
        mark = self._store.log_mark()
        try:
            planned = self._plan(ops)
            if not planned:
                return 0
            records = [
                StoredRecord(p[1], None, {}, None, p[2], True)
                if p[0] == "delete"
                else StoredRecord(p[1], np.asarray(p[2], dtype=np.float32), p[3], p[4], p[5])
                for p in planned
            ]
            self._store.log(records, txn=txn)
        except BaseException as exc:
            self._scope_next, self._scope_ceiling, self._scope_disk = serials
            if not isinstance(exc, Exception):  # interrupted: the frames may be in the log already
                self._store.unlog(mark)
            if isinstance(exc, OSError) or self._store.failed:
                self._break(
                    f"a write failed on an I/O error and {self._outcome()} ({exc!r}); reopen the "
                    "collection to write again"
                )
            raise
        try:
            self._apply_planned(planned, records, bulk=bulk)
        except BaseException as exc:
            self._store.unlog(mark)
            self._break(
                f"a write failed after it was logged ({exc!r}); it was withdrawn from the log, "
                "but memory may hold part of it: reopen the collection"
            )
            raise
        if self._bm25 is not None:
            # before the sequence is published: a reader of the old one takes this write off the statistics either way
            self._bm25.commit(self._store.seq, [*self._snapshots.seqs(), self._visible_seq])
        self._visible_seq = self._store.seq
        # the write is committed: what follows is upkeep, and a failure there is not this write's.
        # It is reported to the next writer, as a refusal to write until reopen.
        try:
            self._store.maybe_flush()
            if txn:
                self._store.checkpoint(fsync=False)  # the commit was synced by `log`
            self._save_graph()
        except Exception as exc:  # noqa: BLE001 - see above
            self._break(f"a flush after a committed write failed ({exc!r}); reopen the collection")
        return len(planned)

    def _plan(self, ops: Sequence[tuple[str, tuple[Any, ...]]]) -> list[tuple[Any, ...]]:
        """Number each operation: ``("upsert", id, vec, meta, text, seq)`` or ``("delete", id, seq)``.

        A scoped upsert gets its scope's next serial as its version (one carried over from another
        record, a promotion or a correction, is replaced); a delete of an id that is absent at that
        point of the write drops out, as it did when deletes were applied one by one.
        """
        planned: list[tuple[Any, ...]] = []
        present: dict[DocId, bool] = {}
        seq = self._store.seq
        for op, args in ops:
            if op == "upsert":
                doc_id, vec, metadata, text = args
                scope = metadata.get("_scope")
                if isinstance(scope, str):
                    metadata = {**metadata, "_sv": self._next_scope_version(scope)}
                seq += 1
                planned.append(("upsert", doc_id, vec, metadata, text, seq))
                present[doc_id] = True
            else:
                doc_id = args[0]
                if not present.get(doc_id, doc_id in self._current):
                    continue
                seq += 1
                planned.append(("delete", doc_id, seq))
                present[doc_id] = False
        return planned

    def _apply_planned(
        self, planned: list[tuple[Any, ...]], records: list[StoredRecord], *, bulk: bool
    ) -> None:
        # More than a few documents into an index that builds in bulk: the vectors go into the index first, planned in
        # batches on every core, under the keys the versions are about to take. Nothing can see a version before its row
        # is written: visibility is set per record below, after this.
        bulk = bulk and self._index.bulk_build and len(planned) > 1
        if bulk:
            first = self._next_key
            self._index.add_many(
                np.arange(first, first + len(planned)), np.stack([p[2] for p in planned])
            )
        for p, rec in zip(planned, records, strict=True):
            self._store.apply(rec)
            if p[0] == "upsert":
                self._apply_upsert(*p[1:], indexed=bulk)
            else:
                self._apply_delete(p[1], p[2])

    def _apply_upsert(
        self,
        doc_id: DocId,
        vec: np.ndarray,
        metadata: Metadata,
        text: str | None,
        seq: Seq,
        *,
        indexed: bool = False,
    ) -> None:
        """Enter one logged upsert into the in-memory tables and indexes."""
        self._deleted_at.pop(doc_id, None)
        old_key = self._current.get(doc_id)
        if old_key is not None:
            self._versions[old_key].dead = seq
            if self._bm25 is not None:
                self._bm25.uncount(old_key)
            self._vis_set(old_key, self._versions[old_key].born, seq)
            self._owner_sub(self._versions[old_key].metadata)
            self._note_change(self._versions[old_key].metadata, seq)

        key = self._next_key
        self._next_key += 1
        if not indexed:  # a bulk write has put its vectors in the index already
            self._maybe_train(vec)
            self._index.add(key, vec)
        if self._bm25 is not None and text:
            self._bm25.add(key, text, group=_scope_group(metadata))
        self._versions[key] = Version(key, doc_id, seq, INF, dict(metadata), text)
        self._vis_set(key, seq, INF)
        self._payload.add(key, metadata)
        self._stats_add(metadata)
        self._owner_add(metadata)
        self._note_ancestors(doc_id, metadata)
        self._note_change(metadata, seq)
        self._note_sample(key)
        self._current[doc_id] = key

    def _apply_delete(self, doc_id: DocId, seq: Seq) -> None:
        """Enter one logged delete into the in-memory tables and indexes."""
        key = self._current.pop(doc_id)
        self._versions[key].dead = seq
        if self._bm25 is not None:
            self._bm25.uncount(key)
        self._vis_set(key, self._versions[key].born, seq)
        self._owner_sub(self._versions[key].metadata)
        self._note_change(self._versions[key].metadata, seq)
        self._deleted_at[doc_id] = seq

    def _maybe_train(self, vec: np.ndarray) -> None:
        """Train the product quantiser once enough vectors have accumulated."""
        space = getattr(self._index, "space", None)
        if not isinstance(space, PQSpace) or space.is_trained:
            return
        pending = len(space._pending)  # noqa: SLF001 - same package
        if pending + 1 >= min(self.config.pq.train_sample, 256 * 4):
            sample = np.stack([*space._pending.values(), vec])  # noqa: SLF001
            with (
                self._rewriting()
            ):  # rows move from pending copies to codes: a search over that moment runs again
                space.train(sample)

    def _check_version(self, doc_id: DocId, expected: int | None) -> None:
        if expected is None:
            return
        key = self._current.get(doc_id)
        have = self._versions[key].version if key is not None else 0
        if have != expected:
            raise ConflictError(f"document {doc_id!r} is at version {have}, not {expected}")

    def upsert_many(self, records: Iterable[Record | dict]) -> int:
        """Batch upsert.  Returns the number of documents written.

        The batch is applied all-or-nothing. A dict record may carry ``if_version``; one failed
        condition rejects the whole batch.
        """
        staged = []
        conditions: list[tuple[DocId, int]] = []
        for rec in records:  # validate the whole batch first: it is applied all-or-nothing
            if isinstance(rec, dict):
                try:
                    if rec.get("if_version") is not None:
                        conditions.append((rec["id"], int(rec["if_version"])))
                    rec = Record(
                        id=rec["id"],
                        vector=rec["vector"],
                        metadata=rec.get("metadata") or {},
                        text=rec.get("text"),
                    )
                except KeyError as exc:
                    raise SchemaError(f"a record has no {exc.args[0]!r}") from exc
                except (TypeError, ValueError) as exc:
                    raise SchemaError(f"if_version must be an integer: {exc}") from exc
            elif not isinstance(rec, Record):
                raise SchemaError(f"a record must be a Record or a dict, not {type(rec).__name__}")
            owned = _check_record(rec.id, rec.metadata, rec.text)
            staged.append(("upsert", (rec.id, self._prepare(rec.vector), owned, rec.text)))
        with self._lock:
            self._check_writable()
            for doc_id, expected in conditions:
                self._check_version(doc_id, expected)
            self._write(staged, txn=True, bulk=True)
        return len(staged)

    def delete(self, doc_id: DocId, *, if_version: int | None = None) -> bool:
        """Delete a document.  Returns ``False`` if it was not present.

        ``if_version`` makes the delete conditional, as for :meth:`upsert`.
        """
        _check_id(doc_id)
        with self._lock:
            self._check_writable()
            self._check_version(doc_id, if_version)
            return bool(self._write([("delete", (doc_id,))], txn=False))

    def transaction(self) -> Transaction:
        """Open an optimistic, atomically-applied write transaction."""
        return Transaction(self)

    def _commit_transaction(self, txn: Transaction) -> int:
        staged = []
        for op, args in txn._ops:  # noqa: SLF001 - validate everything before the first write
            if op == "upsert":
                doc_id, vector, metadata, text = args
                owned = _check_record(doc_id, metadata, text)
                staged.append((op, (doc_id, self._prepare(vector), owned, text)))
            else:
                staged.append((op, args))
        with self._lock:
            self._check_writable()
            checks = dict.fromkeys(txn._touched, txn.start_seq)  # noqa: SLF001 - same module
            checks.update(txn._reads)  # noqa: SLF001 - a read is checked from the moment it was made
            for doc_id, since in checks.items():
                key = self._current.get(doc_id)
                written = (
                    self._versions[key].born if key is not None else self._deleted_at.get(doc_id, 0)
                )
                if written > since:
                    raise ConflictError(
                        f"document {doc_id!r} was modified concurrently "
                        f"(written at {written} > read at {since})"
                    )
            return self._write(staged, txn=True)

    # ------------------------------------------------------------------
    # reads
    # ------------------------------------------------------------------
    def get(self, doc_id: DocId, *, include_vector: bool = False) -> Hit | None:
        with self._lock:  # never observe a transaction half-applied
            key = self._current.get(doc_id)
            if key is None:
                return None
            ver = self._versions[key]
            vec = None
            if include_vector:
                rec = self._store.get(doc_id)
                vec = None if rec is None else rec.vector
            return Hit(doc_id, 1.0, _copy_json(ver.metadata), ver.text, vec, ver.version)

    def snapshot(self) -> Snapshot:
        """Pin a consistent read view of the collection."""
        # the sequence is read inside the registry's lock, so a concurrent vacuum cannot slip in between (see
        # `SnapshotRegistry.acquire_current`)
        snap = Snapshot(self._snapshots, self._seq_now, self)
        # a snapshot dropped without close() would hold the vacuum horizon for the life of the process
        weakref.finalize(snap, self._snapshots.release, snap._handle)  # noqa: SLF001 - same package
        return snap

    # ------------------------------------------------------------------
    # visibility arrays
    # ------------------------------------------------------------------
    # ``born`` / ``dead`` mirror ``Version.born`` / ``Version.dead`` of ``_versions``, indexed by
    # key, so "which versions does snapshot s see" is two vectorised comparisons instead of one
    # Python call per version.  A slot that holds no version (never used, vacuumed, erased) reads
    # born=INF, dead=0: no snapshot can see it.  Every place that creates a Version, sets its
    # ``dead`` or removes it calls one of the ``_vis_*`` helpers; ``_check_visibility_arrays``
    # verifies the two stay in step.
    #
    # Readers take no lock, so the arrays are published as one tuple ``(born, dead, n, gen, log, end)``
    # that is replaced on every change: a reader that grabbed a tuple works on arrays that agree with
    # each other, and ``gen`` names exactly the state a cached answer was computed from.  A
    # writer only ever changes entries a reader at an older snapshot cannot see as different
    # (new keys are born after it, a key dies after it), so in-place writes need no copy.
    #
    # ``log[:end]`` (see ``_WriteLog``) names the keys changed, so a mask over every key is brought up
    # to date instead of built again.  A dropped key changes at no sequence number: it begins a new log.
    _VIS_MIN_CAPACITY = 1024

    def _vis_init(self, versions: dict[int, Version] | None = None) -> None:
        versions = versions or {}
        n = max(versions, default=-1) + 1
        cap = max(self._VIS_MIN_CAPACITY, n * 2)
        self._born = np.full(cap, INF, dtype=np.int64)
        self._dead = np.zeros(cap, dtype=np.int64)
        for key, ver in versions.items():
            self._born[key] = ver.born
            self._dead[key] = ver.dead
        self._vis_n = n
        #: the highest sequence number in the arrays
        self._vis_high: Seq = max(
            (v.born if v.dead == INF else v.dead for v in versions.values()), default=0
        )
        self._vis_log: _WriteLog = (self._vis_high, [])
        self._vis_gen = getattr(self, "_vis_gen", 0)
        self._live_cache: _LiveView | None = None
        self._text_asked: tuple[int, Seq] = (-1, -1)  # see `_text_visibility`
        # masks of broad range filters, valid for one state of the visibility arrays (see `_broad_range_mask`)
        self._range_masks: dict[tuple, np.ndarray] = {}
        self._range_mask_gen = -1
        self._range_asks: dict[str, int] = {}
        self._vis_publish()

    def _vis_publish(self) -> None:
        self._vis_gen += 1
        log = self._vis_log
        self._vis = (self._born, self._dead, self._vis_n, self._vis_gen, log, len(log[1]))

    def _vis_set(self, key: int, born: Seq, dead: Seq) -> None:
        if key >= self._born.shape[0]:  # grow by doubling: amortised O(1) per new version
            cap = max(self._born.shape[0] * 2, key + 1)
            born_arr = np.full(cap, INF, dtype=np.int64)
            dead_arr = np.zeros(cap, dtype=np.int64)
            born_arr[: self._vis_n] = self._born[: self._vis_n]
            dead_arr[: self._vis_n] = self._dead[: self._vis_n]
            self._born, self._dead = born_arr, dead_arr
        seq = born if dead == INF else dead
        if len(self._vis_log[1]) >= max(1024, self._vis_n >> 4):  # bounded memory
            self._vis_log = (self._vis_high, [])
        # logged before the arrays change: a write cut off in between is still looked at again
        self._vis_log[1].append((seq, key))
        self._vis_high = max(self._vis_high, seq)
        self._born[key] = born
        self._dead[key] = dead
        if key >= self._vis_n:
            self._vis_n = key + 1
        self._vis_publish()

    def _vis_drop(self, key: int) -> None:
        if 0 <= key < self._vis_n:
            self._vis_log = (self._vis_high, [])
            self._born[key] = INF
            self._dead[key] = 0
            self._vis_publish()

    def _check_visibility_arrays(self) -> None:
        """Debug aid for tests: recompute the arrays from ``_versions`` and compare."""
        born, dead, n, *_ = self._vis
        assert n > max(self._versions, default=-1), "n below the highest key"
        want_born = np.full(n, INF, dtype=np.int64)
        want_dead = np.zeros(n, dtype=np.int64)
        for key, ver in self._versions.items():
            want_born[key] = ver.born
            want_dead[key] = ver.dead
        assert np.array_equal(born[:n], want_born), "born array out of step with _versions"
        assert np.array_equal(dead[:n], want_dead), "dead array out of step with _versions"
        assert not (born[n:] != INF).any() and not dead[n:].any(), "slot past n is not empty"
        keys = list(self._versions)
        assert keys == sorted(keys), "_versions is no longer in ascending key order"
        # what lets a verifier with no database apply the engine's tie rule (see `annex.certify`)
        births = [ver.born for ver in self._versions.values()]
        assert all(a < b for a, b in zip(births, births[1:], strict=False)), (
            "keys out of birth order"
        )

    def _live_view(self, snap: Seq) -> _LiveView:
        """Visibility at ``snap``, cached until the next write (any write changes the arrays), then brought up to date."""
        born, dead, n, gen, log, end = self._vis
        view = self._live_cache
        if view is not None and view.gen == gen and view.snap == snap:
            return view
        mask = None if view is None else _patched_mask(view, snap, born, dead, n, log, end)
        if mask is None:
            mask = (born[:n] <= snap) & (snap < dead[:n])
        view = _LiveView(gen, snap, mask, log, end)
        self._live_cache = view  # one store: a concurrent reader sees the old or the new view
        return view

    def _text_visibility(self, snap: Seq, filt: Filter, walked: int) -> Callable[[int], bool]:
        """The visibility test for a text search that walks ``walked`` postings: the mask over every version when it is
        made already or worth making (asked for twice running, so it will serve again, or about many keys), else one key
        at a time. Writes change the arrays, so beside a writer a mask would be made for every search."""
        gen = self._vis[3]
        view = self._live_cache
        made = view is not None and view.gen == gen and view.snap == snap
        repeat = self._text_asked == (gen, snap)
        self._text_asked = (gen, snap)
        if made or repeat or 8 * walked >= len(self._versions):
            return self._visibility(snap, filt)
        return self._visible_key(snap)

    def _visible_key(self, snap: Seq) -> Callable[[int], bool]:
        """Whether ``snap`` sees a key, read from the visibility arrays one key at a time."""
        born, dead, n, *_ = self._vis
        born_at = cast("memoryview[int]", memoryview(born))
        dead_at = cast("memoryview[int]", memoryview(dead))
        # (a key past ``n`` is being written right now: born after ``snap``)
        return lambda key: key < n and born_at[key] <= snap < dead_at[key]

    def _visibility(self, snap: Seq, filt: Filter, exact: set[int] | np.ndarray | None = None):
        """The per-key test the graph walk and the lexical scan call.

        ``exact`` is the payload candidate set when it equals the match set (see ``_narrow``):
        the predicate is then a lookup, in the set or in a mask made from the ascending keys.
        """
        if isinstance(exact, np.ndarray):
            visible = self._live_view(snap).mask
            keys = exact[: exact.searchsorted(len(visible))]  # the rest: born after ``snap``
            mask = np.zeros(len(visible), dtype=bool)
            mask[keys] = visible[keys]
            return _mask_test(mask)
        if exact is not None:
            bits = self._live_view(snap).bits

            def allow_exact(key: int) -> bool:
                if key not in exact:
                    return False
                try:
                    return bits[key]
                except IndexError:  # born after ``snap``, as in `_mask_test`
                    return False

            return allow_exact
        if filt.always_true:
            return _mask_test(self._live_view(snap).mask)

        if (
            self.BROAD_RANGE_MASK
            and filt.pure_index
            and filt.clauses == 1
            and len(filt.ranges) == 1
            and (range_mask := self._broad_range_mask(snap, filt)) is not None
        ):
            return _mask_test(range_mask)

        versions = self._versions

        def allow(key: int) -> bool:
            ver = versions.get(key)
            if ver is None or not ver.visible_at(snap):
                return False
            return filt.predicate(ver.metadata)

        return allow

    SAMPLE_SIZE = 256
    #: ranges matching more than this fraction of versions are left to the predicate
    RANGE_NARROW_FRACTION = 0.3
    #: answer a broad single-range filter with a boolean mask (no Python call per visited node); ``False`` keeps the
    #: predicate, which is what the mask is tested against
    BROAD_RANGE_MASK = True
    #: the key array behind the mask costs O(n) in Python to build, so it is built on this many broad-range queries
    #: about the same field, not on the first one; after that it is kept current by every write
    RANGE_MASK_AFTER = 2
    #: masks kept per state of the visibility arrays (oldest dropped first): each is one byte per key
    RANGE_MASK_CACHE = 16

    def _broad_range_mask(self, snap: Seq, filt: Filter) -> np.ndarray | None:
        """Which keys ``filt`` (one numeric range, more than ``RANGE_NARROW_FRACTION`` of the versions) lets through at
        ``snap``, as a boolean array indexed by key; ``None`` when the predicate should decide instead.

        The payload index holds the matching keys themselves (``Filter.pure_index``, the reasoning of ``_narrow``), so the
        mask is those keys AND'ed with the keys visible at ``snap``: exactly what the predicate computes node by node,
        for a few microseconds. Masks are cached per state of the visibility arrays, which any write replaces.
        """
        ((field, bounds),) = filt.ranges.items()
        view = self._live_view(snap)
        if self._range_mask_gen != view.gen:
            self._range_masks = {}
            self._range_mask_gen = view.gen
        hit = self._range_masks.get((view.gen, snap, field, bounds))
        if hit is not None:
            return hit
        with self._lock:  # a write must not move the sorted list under the slice
            # read again: while this waited for the lock a rebuild may have renumbered the keys
            view = self._live_view(snap)
            if not self._payload.has_range(field):
                return None
            if not self._payload.has_key_array(field):
                asks = self._range_asks.get(field, 0) + 1
                self._range_asks[field] = asks
                if asks < self.RANGE_MASK_AFTER:
                    return None
            keys = self._payload.range_key_array(field, bounds)
            assert keys is not None
            mask = np.zeros(len(view.mask), dtype=bool)
            mask[keys[keys < len(mask)]] = True
            mask &= view.mask
        mask.flags.writeable = False
        if (
            len(self._range_masks) >= self.RANGE_MASK_CACHE
        ):  # a caller that varies the bounds must not grow memory
            # (two readers may evict at once: the second finds the key gone, or the cache emptied)
            oldest = next(iter(self._range_masks), None)
            if oldest is not None:
                self._range_masks.pop(oldest, None)
        self._range_masks[(view.gen, snap, field, bounds)] = mask
        return mask

    def _note_sample(self, key: int) -> None:
        """Reservoir sampling (Algorithm R): O(1) per write, uniform over all keys seen."""
        self._sample_seen += 1
        if len(self._sample) < self.SAMPLE_SIZE:
            self._sample.append(key)
        else:
            j = self._sample_rng.randrange(self._sample_seen)
            if j < self.SAMPLE_SIZE:
                self._sample[j] = key

    def _estimate_selectivity(
        self, filt: Filter, cands: set[int] | np.ndarray | None
    ) -> float | None:
        """Fraction of live documents the filter keeps, measured rather than guessed.

        ``None`` for a trivial filter.  Exact when the payload index covers every
        clause; otherwise the pass rate over a sample, with a half-count floor so a
        filter that happened to match nothing in the sample is not priced as free.
        """
        if filt.is_trivial:
            return None
        total = max(1, len(self._versions))
        if cands is not None:
            if filt.clauses == len(set(filt.equalities) | set(filt.ranges)) and not filt.ranges:
                return len(cands) / total
            probe = list(itertools.islice(cands, 64))
            if not probe:
                return 0.0
            # ``get``: a candidate may be a dead version that a concurrent vacuum drops while this counts
            versions = self._versions
            hits = sum(
                1
                for k in probe
                if (v := versions.get(k)) is not None and filt.predicate(v.metadata)
            )
            return len(cands) * (hits / len(probe)) / total
        if filt.pure_index and filt.clauses == 1 and len(filt.ranges) == 1:
            # one numeric range and nothing else: the sorted list of the payload index counts it exactly, with a
            # bisect and no predicate calls (sampling would evaluate the predicate on up to SAMPLE_SIZE versions
            # on every query, and only estimate). `_narrow` built the list before the planner asked.
            ((field_name, bounds),) = filt.ranges.items()
            if self._payload.has_range(field_name):
                return self._payload.range_count(field_name, bounds) / total
        versions = self._versions
        if len(self._current) <= self.SAMPLE_SIZE:
            with self._lock:  # a writer resizing the dict mid-iteration would raise
                metas = [versions[k].metadata for k in self._current.values()]
        else:  # one lookup per key: a concurrent vacuum or erasure may drop it between two
            metas = [
                v.metadata for k in self._sample if (v := versions.get(k)) is not None and v.is_live
            ]
        if not metas:
            return None
        hits = sum(1 for m in metas if filt.predicate(m))
        return (hits + 0.5) / (len(metas) + 1)

    def _candidates(self, filt: Filter) -> set[int] | None:
        """Keys that may satisfy ``filt``, narrowed by the payload index.

        ``None`` means no equality clause was usable, so every version is a
        candidate.  The result is a superset of the matches; ``allow`` still decides.
        """
        return self._narrow(filt)[0]

    def _narrow(self, filt: Filter, *, arrays: bool = False) -> tuple[Any, bool]:
        """``_candidates`` plus whether the candidate set *is* the match set (``exact``).

        When it is, the predicate has nothing left to decide and ``_live_keys`` skips it.  That
        holds only if all of these do (anything else keeps the predicate):

        * the predicate is nothing but the AND of equality and numeric range clauses on distinct
          fields, with plain operands (``Filter.pure_index``; this excludes ``$or``, ``$not``,
          regexes, ``$contains``, ``$ne``, list/dict operands and NaN, whose identity-based dict
          lookup disagrees with ``==``);
        * the payload index answered every one of those clauses: a refused field or an
          unhashable operand is silently skipped by the loops below, and so is a range that
          matches more than ``RANGE_NARROW_FRACTION`` of the versions or more than the set we
          already hold, which all leave a superset.

        Why index and predicate then agree: missing fields are not indexed and ``$eq`` / ranges
        are false on them; an explicit ``null`` is indexed and equal to ``None``; ``1``, ``1.0``
        and ``True`` are equal with equal hashes, so one bucket, as ``==`` says; arrays and
        objects are unhashable (never indexed) and never equal a scalar; the range list holds
        only numbers (bool included, NaN cannot be stored: metadata is strict JSON) and is
        searched with the same ``<`` the predicate uses, so a string or list value fails both.

        The candidates are a set, or with ``arrays`` the same keys as an ascending array, made from cached postings
        and columns without touching a key in Python.
        """
        if filt.has_boolean:  # $or / $not anywhere: set algebra over the same index answers
            limit = len(self._versions) * self.RANGE_NARROW_FRACTION
            if not arrays:
                return index_set(filt.tree, self._payload, self._versions, range_limit=limit)
            born, _, n, *_ = self._vis
            present = np.flatnonzero(born[:n] != INF)  # the keys of ``_versions``
            mask, exact = index_mask(
                filt.tree, self._payload, self._versions, present, range_limit=limit
            )
            return None if mask is None else present[mask], exact
        payload = self._payload
        lookup: Callable[..., Any] = payload.postings if arrays else payload.lookup
        within: Callable[..., Any] = payload.range_postings if arrays else payload.range_keys
        both: Callable[[Any, Any], Any] = intersect_sorted if arrays else operator.and_
        best: Any = None
        answered = 0
        for field, values in filt.equalities.items():
            if not payload.ensure(field, self._versions):
                continue
            found = lookup(field, values)
            if found is None:
                continue
            answered += 1
            best = found if best is None else both(best, found)
            if not len(best):
                return best, True  # nothing can match, whatever else the predicate says
        limit = len(self._versions) * self.RANGE_NARROW_FRACTION
        for field, bounds in filt.ranges.items():
            payload.ensure_range(field, self._versions)
            count = payload.range_count(field, bounds)
            # a broad range narrows nothing and costs a set to build; a set we already
            # hold that is no larger is a better starting point
            if count > limit or (best is not None and len(best) <= count):
                continue
            found = within(field, bounds)
            answered += 1
            best = found if best is None else both(best, found)
            if not len(best):
                return best, True
        exact = (
            best is not None
            and filt.pure_index
            and answered == len(filt.equalities) + len(filt.ranges)
        )
        return best, exact

    def _live_keys(
        self,
        snap: Seq,
        allow,
        candidates: set[int] | np.ndarray | None = None,
        *,
        filt: Filter | None = None,
        exact: bool = False,
    ) -> np.ndarray:
        """Keys visible at ``snap`` that pass the filter, ascending (read-only array).

        ``_versions`` is in ascending key order (keys are handed out increasing, recovery and
        rebuild renumber in increasing order, removals keep the order), so ascending key order
        is exactly the order a walk over ``_versions`` produces: top-k ties resolve the same.
        Without ``filt`` this is the generic walk calling ``allow`` per version.
        """
        if filt is None:  # (a copy of the keys: a writer may resize the table while the walk runs)
            source = list(self._versions) if candidates is None else sorted(candidates)
            return np.fromiter((k for k in source if allow(k)), dtype=np.int64)
        always = filt.always_true
        if candidates is None and always:
            return self._live_view(snap).keys
        born, dead, n, *_ = self._vis
        if candidates is None:
            keys = np.flatnonzero((born[:n] <= snap) & (snap < dead[:n]))
        elif isinstance(candidates, np.ndarray):  # ascending already (see `_narrow`)
            keys = candidates[: candidates.searchsorted(n)]
            keys = keys[(born[keys] <= snap) & (snap < dead[keys])]
        else:
            keys = np.fromiter(candidates, dtype=np.int64)
            if keys.size > n >> 6:  # this many are put in order faster by a mask than by a sort
                mask = self._live_view(snap).mask
                hit = np.zeros(len(mask), dtype=bool)
                hit[keys[keys < len(mask)]] = True
                hit &= mask
                keys = np.flatnonzero(hit)
            else:
                keys.sort()
                keys = keys[keys < n]
                keys = keys[(born[keys] <= snap) & (snap < dead[keys])]
        if not always and not exact and keys.size:
            # What the index can say about these keys, it says without a call per key. They are all visible at ``snap``,
            # so a write beside this adds no key to them and changes nothing the index holds about one.
            found, exact = index_mask(filt.tree, self._payload, self._versions, keys)
            if found is not None:
                keys = keys[found]
        if not always and not exact:
            predicate, versions = filt.predicate, self._versions
            passed = []
            for k in keys.tolist():
                ver = versions.get(k)
                if ver is not None and predicate(ver.metadata):
                    passed.append(k)
            keys = np.array(passed, dtype=np.int64)
        keys.flags.writeable = False
        return keys

    def _exact_search(
        self, query: np.ndarray, k: int, keys: np.ndarray, proof: dict | None = None
    ) -> list[tuple[int, float]]:
        """The ``k`` nearest of ``keys`` (ascending, distinct: ``_live_keys``) as
        ``(key, canonical float64 distance)`` by ``(distance, key)``."""
        if keys.size == 0:
            return []
        if proof is not None:
            return self._index.space.exact_topk(query, k, keys, proof=proof)  # type: ignore[call-arg]
        return self._index.space.exact_topk(query, k, keys)

    def search(
        self,
        vector=None,
        *,
        text: str | None = None,
        k: int = 10,
        filter: dict | None = None,  # noqa: A002 - mirrors the query DSL name
        ef: int | None = None,
        snapshot: Snapshot | None = None,
        rrf_k: float = 60.0,
        weights: Sequence[float] = (1.0, 1.0),
        oversample: float = 1.0,
        include_vectors: bool = False,
        explain: bool = True,
        strict: bool = False,
        scope_visible: Callable[[str], bool] | None = None,
        certify: bool = False,
        corpus_filter: dict | None = None,
        bundle: bool = False,
        diagnose_filter: Any = _OWN_FILTER,
        scope_numbers: bool = False,
        compact: bool = False,
    ) -> SearchResult:
        """Dense, lexical or hybrid retrieval with metadata filtering.

        Parameters
        ----------
        vector:
            Query embedding.  Omit it to run a pure BM25 query.
        text:
            Query string.  Supplying both ``vector`` and ``text`` runs a hybrid
            query fused with reciprocal rank fusion.
        filter:
            Metadata filter in the DSL of :mod:`annex.query.filter`.
        ef:
            Override the HNSW beam width for this query (recall/latency dial).
        snapshot:
            Read at a pinned point in time instead of "now".
        strict:
            Raise :class:`QueryError` when the filter cannot mean what it says (unknown field,
            type mismatch, case-only mismatch) instead of answering with diagnostics attached.
        scope_visible:
            Predicate over scope names for a confined caller (``None``: no restriction).  Filter
            diagnostics only describe those scopes, and lexical statistics (collection size,
            average length, document frequency) come only from them, so a score never depends
            on documents of scopes the caller cannot read.
        certify:
            Answer exactly and attach a certificate (``result.certificate``) that
            :meth:`verify` can check without the search path (see :mod:`annex.certify`).
            A dense query over exact (float32) vectors, a text query, or a hybrid of both: the certificate
            of a text or hybrid query covers the BM25 stage and the fusion too (:mod:`annex.certify_hybrid`).
        corpus_filter:
            The filter that describes ``scope_visible`` (the corpus the lexical statistics come from), recorded in a
            hybrid certificate so a verifier can rebuild that corpus. Used by the scoped layer; ``None`` means every
            visible document.
        diagnose_filter:
            What filter diagnostics (and ``strict``) look at, when ``filter`` also carries clauses the caller did not
            write. Used by the scoped layer; by default ``filter`` itself.
        bundle:
            With ``certify``: also return ``result.bundle``, everything needed to verify the certificate later with
            ``tools/verify_certificate.py`` and no database (every row of its scope, as of now). The rows are pinned
            while it is made, so a concurrent write and vacuum cannot remove one. If the collection has a signing key
            the certificate is signed.
        compact:
            With ``bundle``: write the bundle's vectors as base64, as :meth:`export_proof_bundle` does.
        scope_numbers:
            With ``certify`` and ``scope_visible``: number the certificate and the bundle for a confined caller. Each
            row carries its record version (its scope's own count) in place of its commit sequence, and the snapshot an
            opaque number that only this collection can read, so neither shows how much other scopes write.

        Concurrency: a search is never failed by a writer, and the graph walk and the scoring do not wait for one. It
        does take the collection lock briefly for some steps (reading payloads that are not yet loaded, a broad range
        filter's mask, the filter's selectivity estimate, and a text query's statistics when the lock is free), so a
        long write can delay it; the delay has not been measured (L24). Without ``snapshot`` it pins the current sequence for its duration, so a
        vacuum keeps every version it can see; an erasure or index rebuild that overlaps it makes it run again, then
        holding the collection lock (see :meth:`_consistent_read`).
        """
        self._check_snapshot(snapshot)
        self._check_ef(ef)
        if not _finite_number(oversample):
            raise QueryError(f"oversample must be a finite number, got {oversample!r}")
        if not _finite_number(rrf_k) or rrf_k < 0:
            raise QueryError(f"rrf_k must be a finite, non-negative number, got {rrf_k!r}")
        run = functools.partial(
            self._search,
            vector,
            text=text,
            k=k,
            filter=filter,
            snapshot=snapshot,
            ef=ef,
            rrf_k=rrf_k,
            weights=weights,
            oversample=oversample,
            include_vectors=include_vectors,
            explain=explain,
            strict=strict,
            scope_visible=scope_visible,
            certify=certify,
            corpus_filter=corpus_filter,
            bundle=bundle,
            diagnose_filter=diagnose_filter,
            scope_numbers=scope_numbers,
            compact=compact,
        )
        return self._consistent_read(run, snapshot)

    def search_many(
        self,
        vectors,
        *,
        k: int = 10,
        ef: int | None = None,
        filter: dict | None = None,  # noqa: A002 - mirrors the query DSL name
        snapshot: Snapshot | None = None,
        threads: int = 0,
    ) -> BatchResult:
        """Search with many query vectors at once; row ``i`` of the answer is what ``search(vectors[i], k=k)`` returns.

        ``vectors`` is an ``(n, dim)`` array (or a list of vectors). The whole batch reads one snapshot (the current
        sequence, or ``snapshot``), is planned once, and shares one visibility mask, so the per-query cost left is
        the preparation of the vector and the graph walk; the answer carries ids, scores and versions only (no
        metadata, text or vectors: ``get`` fetches them). Dense queries only; a filtered or small collection is
        answered query by query with the same results. On the native graph the graph walks of the whole batch run in
        one kernel call on ``threads`` threads (0: every core, at most one per query; 1: one after another), with the
        interpreter lock released; the answer is the same for every ``threads``.
        """
        if isinstance(k, bool) or not isinstance(k, int | np.integer) or k < 1:
            raise QueryError(f"k must be a positive integer, got {k!r}")
        if isinstance(threads, bool) or not isinstance(threads, int | np.integer) or threads < 0:
            raise QueryError(f"threads must be a non-negative integer, got {threads!r}")
        try:
            matrix = np.asarray(vectors, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise QueryError(
                f"vectors must be an (n, {self.config.dim}) array of numbers: {exc}"
            ) from exc
        if matrix.ndim != 2 or matrix.shape[1] != self.config.dim:
            raise QueryError(
                f"vectors must be an (n, {self.config.dim}) array, got shape {matrix.shape}"
            )
        self._check_snapshot(snapshot)
        self._check_ef(ef)
        run = functools.partial(
            self._search_batch,
            matrix,
            k=k,
            ef=ef,
            filter=filter,
            snapshot=snapshot,
            threads=int(threads),
        )
        return self._consistent_read(run, snapshot)

    def _search_batch(
        self,
        matrix: np.ndarray,
        *,
        k: int,
        ef: int | None,
        filter: dict | None,  # noqa: A002
        snapshot: Snapshot | None,
        view: tuple[Seq],
        threads: int = 0,
    ) -> BatchResult:
        """:meth:`search_many` at the sequence ``view[0]``, which the caller keeps pinned."""
        with Stopwatch() as sw:
            snap = view[0]
            filt = compile_filter(filter)
            plan = None
            if filt.is_trivial and len(matrix):
                allow = self._visibility(snap, filt, None)
                plan = self.planner.plan(
                    k=k,
                    live=len(self._current),
                    filt=filt,
                    has_vector=True,
                    has_text=False,
                    ef=ef,
                    default_ef=self.config.hnsw.ef_search,
                    index_kind=self.config.index.value,
                    oversample=1.0,
                    selectivity=self._estimate_selectivity(filt, None),
                    candidates=None,
                    versions=len(self._versions),
                )
            ids: list[list[DocId]] = []
            scores: list[list[float]] = []
            versions: list[list[int | None]] = []
            if plan is not None and plan.strategy is Strategy.ANN_GRAPH:
                prepared = self._prepare_rows(matrix)
                # every graph walk of the batch in one call (the kernel's threads, one lock, the GIL released once)
                keys, dists, counts = self._index.search_batch_flat(
                    prepared,
                    plan.fetch_k,
                    ef=plan.ef,
                    allow=allow,
                    filter_mode="traverse",
                    threads=threads,
                )
                live = None  # the visible keys, listed once, if some answer comes back short
                all_ids, all_scores, all_versions = self._columns(keys.tolist(), dists)
                end = 0
                for q, n in zip(prepared, counts.tolist(), strict=True):
                    start, end = end, end + n
                    # a short answer is not trusted (T101): as in `_search`
                    if n < plan.fetch_k:
                        if live is None:
                            live = self._live_keys(snap, allow, None, filt=filt, exact=False)
                        if live.size > n:
                            top = self._exact_search(q, plan.fetch_k, live)[:k]
                            row = self._columns(
                                [key for key, _ in top], np.array([d for _, d in top], np.float64)
                            )
                            ids.append(row[0])
                            scores.append(row[1])
                            versions.append(row[2])
                            continue
                    stop = min(end, start + k)
                    ids.append(all_ids[start:stop])
                    scores.append(all_scores[start:stop])
                    versions.append(all_versions[start:stop])
                info = {
                    "strategy": plan.strategy.value,
                    "ef": plan.ef,
                    "k": k,
                    "queries": len(matrix),
                }
            else:
                # filtered, small (exact scan) or empty: the single-query path, on this same pinned view
                for row in matrix:
                    res = self._search(
                        row, k=k, filter=filter, ef=ef, snapshot=snapshot, explain=False, view=view
                    )
                    ids.append([h.id for h in res.hits])
                    scores.append([h.score for h in res.hits])
                    versions.append([h.version for h in res.hits])
                info = {"strategy": "per_query", "k": k, "queries": len(matrix)}
        return BatchResult(ids=ids, scores=scores, versions=versions, took_ms=sw.ms, plan=info)

    def _columns(
        self, keys: list[int], dists: np.ndarray
    ) -> tuple[list[DocId], list[float], list[int | None]]:
        """The ids, scores and versions of hits given as keys and float64 distances, without a Python call or a new
        container per hit: a batch builds tens of thousands of them."""
        found = list(map(self._versions.__getitem__, keys))
        return (
            [v.doc_id for v in found],
            score_from_distance(dists, self.metric).tolist(),
            # ``Version.version`` answers ``born`` unless the record carries a scope serial
            [v.born if "_sv" not in v.metadata else v.version for v in found],
        )

    #: bumped (to odd) when an erasure or an index rebuild starts and (to even) when it ends; see `_consistent_read`
    _epoch: int = 0
    _rewrite_depth: int = 0

    def _leave_rewrite(self, depth: int) -> None:
        """Put the rewrite bookkeeping back to how :meth:`_rewriting` found it at ``depth``. Idempotent."""
        self._rewrite_depth = depth
        if depth == 0 and self._epoch & 1:
            self._epoch += 1

    @contextlib.contextmanager
    def _rewriting(self):
        """Bracket a change that removes versions a reader may hold, or renumbers keys (erasure, index rebuild).

        Vacuum does not need this: it drops only versions no reader can see (readers pin their snapshot). An erasure
        removes visible versions and a rebuild renumbers every key, so a reader cannot be made safe by a pin; it notices
        the epoch moved and runs again. Callers hold the collection lock; nesting (erase calls rebuild) counts once.
        """
        # Any line may be interrupted (L54). Leaving restores absolute values, so doing it twice is harmless: the outer
        # ``finally`` covers the entry, the body and every line of the inner one.
        depth = self._rewrite_depth
        try:
            try:
                self._rewrite_depth = depth + 1
                if depth == 0:
                    self._epoch += 1
                    self._scope_digests.clear()  # after the epoch: nothing about the old rows is stored again
                yield
            finally:
                self._leave_rewrite(depth)
        finally:
            self._leave_rewrite(depth)

    def _seq_now(self) -> Seq:
        return self._visible_seq

    def _check_snapshot(self, snapshot: object) -> None:
        """A closed snapshot no longer keeps its versions from a vacuum, and another collection's sequence numbers
        mean nothing here: both would answer with rows silently missing."""
        if snapshot is None:
            return
        if not isinstance(snapshot, Snapshot) or snapshot.collection is not self or snapshot.closed:
            raise QueryError(
                f"snapshot must be an open snapshot of this collection, got {snapshot!r}"
            )

    @staticmethod
    def _check_ef(ef: object) -> None:
        if ef is not None and (isinstance(ef, bool) or not isinstance(ef, int | np.integer)):
            raise QueryError(f"ef must be an integer, got {ef!r}")

    def _consistent_read(
        self,
        run: Callable[..., _R],
        snapshot: Snapshot | None,
    ) -> _R:
        """Run a search against one snapshot, lock-free, and make sure no erasure or rebuild overlapped it.

        Optimistic, like a sequence lock: read the epoch, search, read it again. If it moved (or was odd: one was in
        progress), whatever the search did, raised or returned may rest on versions that vanished or keys that were
        renumbered under it, so it runs again under the collection lock, where nothing can change. Erasures and
        rebuilds are rare, so the retry is too, and the lock-free path costs two attribute reads.
        """
        epoch = self._epoch
        if not epoch & 1:
            try:
                result = self._read_once(run, snapshot)
            except Exception:
                if self._epoch == epoch:
                    raise
            else:
                if self._epoch == epoch:
                    return result
        with self._lock:
            return self._read_once(run, snapshot)

    def _read_once(
        self,
        run: Callable[..., _R],
        snapshot: Snapshot | None,
    ) -> _R:
        """Choose the snapshot, pinned for the duration unless the caller pinned one, then run the search."""
        pin = None
        try:
            if snapshot is None:
                pin = Snapshot(self._snapshots, self._seq_now)
            return run(view=((snapshot or cast(Snapshot, pin)).seq,))
        finally:
            if pin is not None:  # a pin left open would stop every later vacuum at its sequence
                pin.close()

    def _lexical_stats(
        self, snap: Seq, terms: list[str], groups: Callable[[str], bool] | None
    ) -> tuple[int, float, dict[str, int]]:
        """BM25 statistics ``(N, avgdl, df)`` of the documents visible at ``snap``: the index's counters less the writes
        since, or, where its history does not reach (after an erasure or a rebuild, or a snapshot already closed), counted
        over the keys the visibility arrays say ``snap`` sees."""
        bm25 = self._bm25
        assert bm25 is not None
        stats = bm25.statistics_at(terms, snap, groups)
        if stats is None:
            stats = bm25.statistics(terms, groups, universe=self._live_view(snap).keys.tolist())
        return stats

    def _search(
        self,
        vector=None,
        *,
        text: str | None = None,
        k: int = 10,
        filter: dict | None = None,  # noqa: A002 - mirrors the query DSL name
        ef: int | None = None,
        snapshot: Snapshot | None = None,
        rrf_k: float = 60.0,
        weights: Sequence[float] = (1.0, 1.0),
        oversample: float = 1.0,
        include_vectors: bool = False,
        explain: bool = True,
        strict: bool = False,
        scope_visible: Callable[[str], bool] | None = None,
        certify: bool = False,
        corpus_filter: dict | None = None,
        bundle: bool = False,
        scope_numbers: bool = False,
        compact: bool = False,
        view: tuple[Seq],
        diagnose_filter: Any = _OWN_FILTER,
    ) -> SearchResult:
        """:meth:`search` at the sequence ``view[0]``, which the caller keeps pinned."""
        if isinstance(k, bool) or not isinstance(k, int | np.integer) or k < 1:
            raise QueryError(f"k must be a positive integer, got {k!r}")
        try:
            w = [float(x) for x in weights]
        except (TypeError, ValueError, OverflowError) as exc:
            raise QueryError(f"weights must be numbers, got {weights!r}") from exc
        if len(w) != 2 or not all(math.isfinite(x) and x >= 0 for x in w):
            raise QueryError(f"weights must be two finite, non-negative numbers, got {weights!r}")
        if (
            isinstance(rrf_k, bool)
            or not isinstance(rrf_k, int | float | np.integer | np.floating)
            or not math.isfinite(rrf_k)
            or rrf_k < 0
        ):
            raise QueryError(f"rrf_k must be a finite, non-negative number, got {rrf_k!r}")
        if text is not None and (not isinstance(text, str) or len(text) > MAX_QUERY_TEXT_CHARS):
            raise QueryError(
                f"query text must be a string of at most {MAX_QUERY_TEXT_CHARS} characters"
            )
        if bundle and not certify:
            raise QueryError("bundle=True needs certify=True")
        if compact and not bundle:
            raise QueryError("compact=True needs bundle=True")
        if bundle and snapshot is None:
            pinned = (
                self.snapshot()
            )  # the rows of the proof cannot be vacuumed while the bundle is made
            try:
                return self.search(
                    vector,
                    text=text,
                    k=k,
                    filter=filter,
                    ef=ef,
                    snapshot=pinned,
                    rrf_k=rrf_k,
                    weights=weights,
                    oversample=oversample,
                    include_vectors=include_vectors,
                    explain=explain,
                    strict=strict,
                    scope_visible=scope_visible,
                    certify=True,
                    corpus_filter=corpus_filter,
                    bundle=True,
                    scope_numbers=scope_numbers,
                    diagnose_filter=diagnose_filter,
                    compact=compact,
                )
            finally:
                pinned.close()
        if certify:
            require_certifiable(self, vector, text)
            # The search runs on exactly the filter the certificate will carry, and a filter JSON cannot
            # carry (NaN, an infinity, a float32) is refused before any work is done, not after.
            filter = certificate_filter(filter)
            corpus_filter = certificate_filter(corpus_filter)
        certificate: dict | None = None
        dense_cert: dict | None = None
        with Stopwatch() as sw:
            snap = view[0]
            name = None  # what a certificate calls ``snap``, when not by its sequence number
            if certify and scope_numbers and scope_visible is not None:
                name = self._snapshot_names.name(self._last_change(snap, scope_visible))
            filt = compile_filter(filter)
            told = filter if diagnose_filter is _OWN_FILTER else diagnose_filter
            diagnostics = self._diagnose(told, scope_visible) if told else []
            if strict and diagnostics:
                raise QueryError("; ".join(diagnostics))
            has_vec = vector is not None
            cands, exact = (None, False)
            if not filt.is_trivial:
                arrays = filt.pure_index or (filt.has_boolean and filt.exact_tree)
                narrow = functools.partial(self._narrow, filt, arrays=arrays)
                cands, exact = self._payload.one_state(narrow) if arrays else narrow()
                if arrays and cands is not None and not exact:
                    # a superset is sampled in the set's order (`_estimate_selectivity`), which plans depend on
                    cands, exact = self._narrow(filt)
            # text alone leaves the choice to the lexical stage, which knows how many keys it will ask about
            allow = None
            if has_vec or not filt.always_true:
                allow = self._visibility(snap, filt, cands if exact else None)
            plan = self.planner.plan(
                k=k,
                live=len(self._current),
                filt=filt,
                has_vector=has_vec,
                has_text=bool(text) and self._bm25 is not None,
                ef=ef,
                default_ef=self.config.hnsw.ef_search,
                index_kind=self.config.index.value,
                oversample=oversample,
                selectivity=self._estimate_selectivity(filt, cands),
                candidates=None if cands is None else len(cands),
                versions=len(self._versions),
            )
            scanned = 0
            dense: list[tuple[int, float]] = []
            if has_vec:
                q = self._prepare(vector)
                if certify:
                    keys = self._live_keys(snap, allow, cands, filt=filt, exact=exact)
                    scanned = int(keys.size)
                    proof: dict = {}
                    depth = (
                        plan.fetch_k if text else k
                    )  # a hybrid claim certifies each stage to the fetch depth
                    dense = self._exact_search(q, depth, keys, proof) if keys.size else []
                    dense_cert = build_certificate(
                        self, proof, dense, q, depth, snap, filter, keys, name
                    )
                    certificate = None if text else dense_cert
                    plan.explain["certified"] = True
                elif plan.strategy is Strategy.EXACT_SCAN or (
                    plan.strategy is Strategy.HYBRID
                    and plan.explain.get("vector_stage") == "exact_scan"
                ):
                    keys = self._live_keys(snap, allow, cands, filt=filt, exact=exact)
                    scanned = int(keys.size)
                    dense = self._exact_search(q, plan.fetch_k, keys)
                else:
                    mode = plan.explain.get("filter_mode", "traverse")
                    dense = self._index.search(
                        q, plan.fetch_k, ef=plan.ef, allow=allow, filter_mode=mode
                    )
                    scanned = plan.ef
                    if len(dense) < plan.fetch_k:
                        # A short answer is not trusted (T101): the two-hop walk can strand on a sparse allowed set. The
                        # full walk is short only when the graph is damaged, or comes from a kernel older than the
                        # spanning tree. Scan the visible rows exactly instead.
                        keys = self._live_keys(snap, allow, cands, filt=filt, exact=exact)
                        if keys.size > len(dense):
                            scanned = int(keys.size)
                            dense = self._exact_search(q, plan.fetch_k, keys)
                            plan.explain["fallback"] = (
                                f"{'acorn' if mode == 'acorn' else 'the graph walk'} returned too few hits; "
                                "ran exact scan"
                            )

            lexical: list[tuple[int, float]] = []
            if text and self._bm25 is not None:
                # statistics are those of the documents visible at ``snap`` (R44), never of a write half applied
                terms = self._bm25.tokenizer.tokenize(text)
                stats = self._lexical_stats(snap, terms, scope_visible)
                if allow is None:
                    allow = self._text_visibility(snap, filt, self._bm25.postings_walked(terms))
                lexical = self._bm25.search(
                    text, plan.fetch_k, allow=allow, groups=scope_visible, terms=terms, stats=stats
                )

            ranked = self._merge(plan, dense, lexical, k, rrf_k, weights)
            if certify and text:
                from .certify_hybrid import build_hybrid_certificate

                # the keys ``snap`` sees, from the visibility arrays: a writer may grow or shrink the version table
                # while this runs, but cannot change what ``snap`` sees (vacuum spares it: it is pinned)
                corpus_keys = self._live_view(snap).with_text(self._versions)
                if scope_visible is not None:
                    versions = self._versions
                    admitted: dict[str | None, bool] = {}  # scope -> may this caller read it
                    readable = []
                    for key in corpus_keys.tolist():
                        v = versions.get(key)
                        g = None if v is None else _scope_group(v.metadata)
                        may = admitted.get(g)
                        if may is None:
                            may = admitted[g] = g is not None and bool(scope_visible(g))
                        if may:
                            readable.append(key)
                    corpus_keys = np.array(readable, dtype=np.int64)
                candidate_keys = corpus_keys
                if not filt.always_true:
                    if not has_vec:
                        keys = self._live_keys(snap, allow, cands, filt=filt, exact=exact)
                    candidate_keys = np.intersect1d(corpus_keys, keys, assume_unique=True)
                certificate = build_hybrid_certificate(
                    self,
                    dense_cert=dense_cert,
                    text=text,
                    lexical=lexical,
                    ranked=ranked,
                    corpus_keys=corpus_keys,
                    candidate_keys=candidate_keys,
                    snap=snap,
                    flt=filter,
                    corpus_filter=corpus_filter,
                    k=k,
                    fetch_k=plan.fetch_k,
                    rrf_k=rrf_k,
                    weights=w,
                    query=self._prepare(vector) if vector is not None else None,
                    name=name,
                )
                plan.explain["certified"] = True
            hits = [self._to_hit(key, score, include_vectors) for key, score in ranked]

        bundle_doc = None
        if certificate is not None:
            if self.signing_key is not None:
                certificate = sign_certificate(certificate, self.signing_key)
            if bundle:
                bundle_doc = export_proof_bundle(
                    self, certificate, vector, corpus_filter, compact=compact
                )
        info = plan.as_dict() if explain else {}
        if diagnostics:  # attached whatever ``explain`` says: an empty answer must not be silent
            info["diagnostics"] = diagnostics
        if snapshot is not None:
            erased_since = sum(1 for s in self._redactions if s > snapshot.seq)
            if erased_since:  # erasure outranks repeatability; the reader is told (R13)
                info["redactions_since_snapshot"] = erased_since
        return SearchResult(
            hits=hits,
            took_ms=sw.ms,
            candidates_scanned=scanned,
            plan=info,
            certificate=certificate,
            bundle=bundle_doc,
        )

    #: an Ed25519 key (:class:`annex.signing.SigningKey`): certified searches return signed certificates
    signing_key: SigningKey | None = None

    def verify(
        self,
        certificate: dict,
        vector,
        *,
        confine: dict | None = None,
        trusted_keys: list[str] | None = None,
    ) -> dict:
        """Check a certificate from ``search(..., certify=True)`` for ``vector``, by arithmetic the search
        did not do (see :mod:`annex.certify`). Returns a report; ``report["ok"]`` says whether every check held."""
        return verify_certificate(self, certificate, vector, confine, trusted_keys)

    def export_proof_bundle(
        self, certificate: dict, vector, *, confine: dict | None = None, compact: bool = False
    ) -> dict:
        """The certificate, the query and every row of its scope as plain JSON, for ``tools/verify_certificate.py``: a verifier
        that uses only the Python standard library and shares no code with ANNEX. ``compact`` writes the vectors as base64
        of their float32 bytes, about a quarter of the size (:func:`annex.certify.export_proof_bundle`)."""
        return export_proof_bundle(self, certificate, vector, confine, compact=compact)

    def ids_where(self, field: str, value: Any) -> list[DocId]:
        """Ids of current documents whose metadata ``field`` equals ``value``."""
        with self._lock:
            filt = compile_filter({field: value})
            cands = self._candidates(filt)
            keys = self._current.values() if cands is None else cands
            current = set(self._current.values())
            return sorted(
                self._versions[k].doc_id
                for k in keys
                if k in current and filt(self._versions[k].metadata)
            )

    def _note_ancestors(self, doc_id: DocId, metadata: Metadata) -> None:
        found = ancestors_of(metadata)
        if found:
            self._seen_ancestors.setdefault(doc_id, set()).update(found)

    def _note_change(self, metadata: Metadata, seq: Seq) -> None:
        scope = _scope_group(metadata)
        if scope is not None:
            self._scope_changed[scope] = seq

    def _note_dropped(self, ver: Version, erased_at: Seq = 0) -> None:
        """``ver`` leaves the version table, and with it what the table says about when its scope changed. An erasure of
        a live version is itself a change of its scope, at ``erased_at``."""
        scope = _scope_group(ver.metadata)
        if scope is not None:
            last = max(ver.born, erased_at) if ver.is_live else ver.dead
            self._scope_dropped[scope] = max(last, self._scope_dropped.get(scope, 0))

    def _last_change(self, snap: Seq, visible: Callable[[str], bool]) -> Seq:
        """The last sequence up to ``snap`` at which the rows of a scope ``visible`` accepts changed, but no earlier than
        the open: what a scope lost before that is not recorded. Those scopes hold the same rows there as at ``snap``, so
        it stands for ``snap`` in what their reader is given: a snapshot that only another scope's write moved must not
        look like a new one, and one with other rows must not look like an old one."""
        last, moved = self._opened_at, set()
        for scope, seq in list(self._scope_changed.items()):
            if visible(scope):
                if seq <= snap:
                    last = max(last, seq)
                else:  # written since ``snap``: its last change before that is in the version table
                    moved.add(scope)
        if moved:
            with self._lock:
                for ver in self._versions.values():
                    if _scope_group(ver.metadata) in moved:
                        last = max([last, *(s for s in (ver.born, ver.dead) if s <= snap)])
                # later than ``snap``: when it changed before is lost, and ``snap`` is exact
                for scope in moved:
                    last = max(last, min(snap, self._scope_dropped.get(scope, 0)))
        return last

    def _stats_add(self, meta: Metadata) -> None:
        meta = _countable(meta)
        self._fields.add(meta)
        scope = meta.get("_scope")
        if isinstance(scope, str):
            self._fields_by_scope.setdefault(scope, FieldStats()).add(meta)

    def _stats_remove(self, meta: Metadata) -> None:
        meta = _countable(meta)
        self._fields.remove(meta)
        scope = meta.get("_scope")
        if isinstance(scope, str) and scope in self._fields_by_scope:
            stats = self._fields_by_scope[scope]
            stats.remove(meta)
            if not stats.fields:
                del self._fields_by_scope[scope]

    # Unlike the field statistics (kept per version, until vacuum), owner counts follow the live
    # record only: they change wherever ``_current`` does, not where versions are dropped.
    def _owner_add(self, meta: Metadata) -> None:
        owner = record_owner(meta)
        if owner is not None:
            self._owner_counts[owner] += 1

    def _owner_sub(self, meta: Metadata) -> None:
        owner = record_owner(meta)
        if owner is not None:
            if self._owner_counts[owner] <= 1:
                del self._owner_counts[owner]
            else:
                self._owner_counts[owner] -= 1

    def owned_by(self, principal_id: str) -> int:
        """Live records ``principal_id`` owns: those it promoted, else those it authored."""
        with self._lock:
            return self._owner_counts.get(principal_id, 0)

    @property
    def write_lock(self) -> threading.RLock:
        """The re-entrant lock every write holds; hold it to make a check and a write one step."""
        return self._lock

    def _diagnose(self, spec: dict, visible: Callable[[str], bool] | None) -> list[str]:
        """Filter diagnostics over all documents, or only over the ``_scope`` values ``visible``
        accepts (the answer must not reveal what other scopes hold)."""
        try:
            return self._diagnose_once(spec, visible)
        except RuntimeError:
            # a writer resized a statistics table this was walking: ask again, alone
            with self._lock:
                return self._diagnose_once(spec, visible)

    def _diagnose_once(self, spec: dict, visible: Callable[[str], bool] | None) -> list[str]:
        if visible is None:
            return self._fields.diagnose(spec)
        merged = FieldStats.merged(
            s for scope, s in list(self._fields_by_scope.items()) if visible(scope)
        )
        return merged.diagnose(spec)

    def _merge(
        self,
        plan: PlannedQuery,
        dense: list[tuple[int, float]],
        lexical: list[tuple[int, float]],
        k: int,
        rrf_k: float,
        weights: Sequence[float],
    ) -> list[tuple[int, float]]:
        if plan.strategy is Strategy.LEXICAL_ONLY:
            return lexical[:k]
        if not lexical:
            top = dense[:k]
            scores = scores_from_distances(top, self.metric)
            return [(key, score) for (key, _), score in zip(top, scores, strict=True)]
        if not dense:
            return lexical[:k]
        fused = reciprocal_rank_fusion(
            [dense, lexical], weights=list(weights), k_constant=rrf_k, top_k=k
        )
        return [(int(key), float(score)) for key, score in fused]  # type: ignore[call-overload]

    def _to_hit(self, key: int, score: float, include_vector: bool) -> Hit:
        ver = self._versions[key]
        vec = np.array(self._index.space.get(key)) if include_vector else None
        return Hit(ver.doc_id, score, _copy_json(ver.metadata), ver.text, vec, ver.version)

    # ------------------------------------------------------------------
    # maintenance
    # ------------------------------------------------------------------
    def vacuum(self) -> int:
        """Drop dead versions no open snapshot can still see.

        Returns the number of versions reclaimed.
        """
        with self._lock:
            horizon = self._snapshots.horizon(self.current_seq)
            self._deleted_at = {d: s for d, s in self._deleted_at.items() if s > horizon}
            dead = [k for k, v in self._versions.items() if v.dead <= horizon]
            for key in dead:
                with contextlib.suppress(Exception):  # the index may not know the key
                    self._index.remove(key)
                if self._bm25 is not None:
                    self._bm25.remove(key)
                self._payload.remove(key, self._versions[key].metadata)
                self._stats_remove(self._versions[key].metadata)
                self._retired.setdefault(self._versions[key].doc_id, []).append(key)
                self._note_dropped(self._versions.pop(key))
                self._vis_drop(key)
            return len(dead)

    # ------------------------------------------------------------------
    # erasure
    # ------------------------------------------------------------------
    def erase(self, doc_id: DocId, *, refit_models: bool = True) -> ErasureReceipt:
        """Erase one document; see :meth:`erase_many`."""
        return self.erase_many([doc_id], refit_models=refit_models)

    def erase_many(self, doc_ids: Iterable[DocId], *, refit_models: bool = True) -> ErasureReceipt:
        """Remove documents and every copy the engine holds of them (rule R19).

        ``delete`` hides a document; its bytes stay in older segments, in the log and in blocks the
        filesystem was handed back. ``erase`` removes every version, including versions open
        snapshots could still see (erasure outranks snapshot repeatability, and those snapshots are
        told), from the vector index, the text and payload indexes, the log and every segment;
        shreds the files it replaces; refits models trained on the data; and scans every file of
        the store to verify that none of the erased bytes remain. The receipt states what the engine
        cannot reach.

        In a collection written under an authority, the erasure also reaches every record made from an
        erased one, directly or not (``derived_from``, R27), and every promoted copy, in any scope.
        Each record carries the ids of everything it was made from, so nothing in between has to
        survive for this. A link is only what a writer declared: text that restates an erased record
        without declaring it is not found.
        """
        return self._erase(doc_ids, refit_models=refit_models, follow_links=self.config.scoped)

    def _linked(
        self, used: Callable[[Metadata, Seq], bool], requested: set[DocId]
    ) -> tuple[dict[DocId, bool], set[DocId]]:
        """What erasing ``requested`` must also reach; ``used(metadata, seq)`` says whether a version was made from
        erased data. Returns ``(gone, stale)``: ``gone`` maps each further id whose current record used erased data
        (or that has none) to whether that record is a promoted copy; a ``stale`` id now holds a record that used
        none, which stays, and only its earlier versions go. Callers hold the lock.
        """
        hit = {v.doc_id for v in self._versions.values() if used(v.metadata, v.born)}
        hit |= {d for d, metadata, seq in self._store.every_metadata() if used(metadata, seq)}
        # versions vacuumed or compacted away since the open: their index rows may still hold their data
        hit |= {d for d, found in self._seen_ancestors.items() if not requested.isdisjoint(found)}
        gone: dict[DocId, bool] = {}
        stale: set[DocId] = set()
        for doc_id in hit - requested:
            key = self._current.get(doc_id)
            live = None if key is None else self._versions[key]
            if live is None or used(live.metadata, live.born):
                gone[doc_id] = live is not None and "_origin" in live.metadata
            else:
                stale.add(doc_id)
        return gone, stale

    def _finish_lineage(self) -> None:
        """At open: erase what was made from a record the erasure journal names. A restored backup still holds it,
        and so does a store whose erasure a crash interrupted (R19, R27)."""
        journal = self._store.journal()
        if not journal:
            return
        cuts: dict[str, Seq | None] = {}

        def used(metadata: Metadata, seq: Seq) -> bool:
            if not (self.config.scoped or "_scope" in metadata):
                return False  # not written under an authority: its links are not followed
            for ancestor in ancestors_of(metadata):
                if ancestor not in cuts:
                    cuts[ancestor] = journal.get(self._store.digest(ancestor).hex())
                cut = cuts[ancestor]
                if (
                    cut is not None and seq < cut
                ):  # made before the erasure, so from the erased record
                    return True
            return False

        gone, stale = self._linked(used, set())
        self._store.spare_shared = (
            True  # an open, not a caller's erasure (see LSMStore.spare_shared)
        )
        try:
            if gone:
                self._erase([], refit_models=True, follow_links=True, restored=used)
            elif stale:
                self._store.drop_shadowed()
        finally:
            self._store.spare_shared = False
        try:  # uses of a record that an interrupted or restored erasure removed
            log = self._activation_log()
            if log is not None:
                log.purge([i for i in log.ids() if i not in self._current])
        except (
            CorruptionError
        ) as exc:  # the data is sound: open, and let whoever reads the log report it
            _log.warning("the use log of %r could not be pruned: %s", self.name, exc)

    def _activation_log(self) -> Any:
        """The use log kept beside this collection, if it has one; asking for it hooks it to erasure."""
        from .activation import LOG_FILE, log_for  # activation imports this module

        return log_for(self) if (self.dir / LOG_FILE).exists() else None

    def _erase(
        self,
        doc_ids: Iterable[DocId],
        *,
        refit_models: bool,
        follow_links: bool,
        restored: Callable[[Metadata, Seq], bool] | None = None,
    ) -> ErasureReceipt:
        ids = list(dict.fromkeys(doc_ids))
        for d in ids:
            if not isinstance(d, str) or not d:
                raise SchemaError("document id must be a non-empty string")
            if not _is_utf8(d):  # the log names it by a digest of its UTF-8
                raise SchemaError(f"document id {d!r} is not valid Unicode (a lone surrogate)")
        with self._lock, self._rewriting():  # removes versions readers may hold: they run again
            self._check_writable()
            self._graph_file.stop()
            requested = set(ids)
            traced = {v.doc_id for v in self._versions.values() if v.doc_id in requested}
            traced |= {d for d in ids if d in self._retired or self._store.has_trace(d)}

            def used(metadata: Metadata, seq: Seq) -> bool:
                if restored is not None:
                    return restored(metadata, seq)
                return not requested.isdisjoint(ancestors_of(metadata))

            gone, stale = self._linked(used, requested) if follow_links else ({}, set())
            if gone or stale:
                # no file may keep a replaced or deleted version that was made from, or names, what goes
                try:
                    self._store.drop_shadowed()
                except BaseException as exc:
                    self._break(f"a compaction before an erasure failed ({exc!r}); reopen")
                    raise
            roots = list(
                ids
            )  # what was asked for: all the erasure journal names (see `_finish_lineage`)
            ids += sorted(gone)
            # the receipt counts records that were still there; a deleted one only loses its history
            removed = [is_copy for d, is_copy in gone.items() if d in self._current]
            cascaded = stale | set(gone)
            keys = [
                k
                for k, v in self._versions.items()
                if v.doc_id in requested or (v.doc_id in cascaded and used(v.metadata, v.born))
            ]
            redacted = sum(
                1
                for s in self._snapshots.seqs()
                if any(self._versions[k].visible_at(s) for k in keys)
            )
            seq = self._store.seq + 1
            # log first, as for every write: until the synced ERASE frame is in the log nothing in
            # memory changes, so an erasure that failed leaves every document readable here
            # exactly as it is on disk after a reopen
            mark = self._store.log_mark()
            try:
                self._store.log_erase(roots, seq)
            except BaseException as exc:
                if not isinstance(exc, Exception):
                    self._store.unlog(mark)
                if isinstance(exc, OSError) or self._store.failed:
                    self._break(
                        f"an erasure failed on an I/O error and {self._outcome()} ({exc!r}); "
                        "reopen the collection to write again"
                    )
                raise
            # committed: recovery finishes it whatever happens below, so a failure from here on
            # is reported (no receipt) and stops writes until a reopen finishes the erasure
            try:
                report = self._erase_committed(ids, keys, seq, stale, roots)
            except BaseException as exc:
                self._break(
                    f"an erasure was committed but did not finish ({exc!r}); reopen the "
                    "collection, which finishes it"
                )
                raise
            graph_failed: Exception | None = report.pop("_failed")
            if (
                graph_failed is not None
            ):  # the documents are gone from the files; listeners must still hear of it
                self._break(
                    f"an erasure was committed but the vector index failed ({graph_failed!r}); reopen the "
                    "collection, which builds a new one"
                )
            derived = {"vector_index": "rows wiped; graph re-linked around them"}
            space = getattr(self._index, "space", None)
            if graph_failed is None and isinstance(space, PQSpace) and space.is_trained:
                if refit_models:
                    self.rebuild_index()
                    derived["pq_codebook"] = "refit without the erased data"
                else:
                    derived["pq_codebook"] = (
                        "stale: trained on data that included the erased documents"
                    )
            self._visible_seq = self._store.seq
            retired_count = report.pop("_retired")
        receipt = ErasureReceipt(
            seq=seq,
            documents=len(traced),
            versions=len(keys) + retired_count,
            stage="purged" if report["verified"] else "applied",
            verified=report["verified"],
            files_rewritten=len(report["files_written"]),
            files_shredded=report["files_shredded"],
            redacted_snapshots=redacted,
            derived=derived,
            residual=self._erasure_residual(),
            residual_files=tuple(report["residual_files"]),
            derived_records_erased=len(removed) - sum(removed),
            promoted_copies_erased=sum(removed),
        )
        if restored is None:  # at open, `_finish_lineage` prunes the log itself
            self._activation_log()  # a log written before this open must hear of the erasure too
        failure: BaseException | None = None
        for listener in list(self._erase_listeners):
            try:
                listener(list(ids))
            except Exception as exc:  # noqa: BLE001 - the others must still run
                failure = failure or exc
        if graph_failed is not None:
            raise graph_failed  # no receipt: the index still holds the row until the reopen
        if failure is not None:
            raise failure
        return receipt

    def _erase_committed(
        self,
        ids: list[DocId],
        keys: list[int],
        seq: Seq,
        stale: Iterable[DocId],
        roots: list[DocId],
    ) -> dict:
        """Remove a logged erasure's documents from memory and the indexes, then purge the files.

        If the vector index fails to let go of a row, the rest is still done, files included, and the failure is returned as
        ``_failed``: the index can no longer be trusted, so the caller refuses writes until a reopen builds a new one."""
        failed: Exception | None = None
        retired = [k for d in [*ids, *stale] for k in self._retired.pop(d, [])]
        for d in ids:  # before the versions go: the live record's owner loses it
            live = self._current.get(d)
            if live is not None:
                self._owner_sub(self._versions[live].metadata)
        if self._bm25 is not None:
            self._bm25.forget()  # a delta may hold the terms of an erased version vacuumed long ago
        for key in keys + retired:
            try:
                self._index.purge(key)
            except IndexError_:  # a key the graph never held still has a row
                self._index.space.wipe(key)
            except Exception as exc:  # noqa: BLE001 - raised below, when the documents are gone
                # The row keeps its bytes until the reopen. Equal rows share a graph node, so documents that stay may
                # still be scored by this one, and a wiped row would give them wrong scores.
                failed = failed or exc
            if self._bm25 is not None:
                self._bm25.remove(key)
            ver = self._versions.pop(key, None)
            self._vis_drop(key)
            if ver is not None:
                self._payload.remove(key, ver.metadata)
                self._stats_remove(ver.metadata)
                self._note_dropped(ver, seq)
                # its scope holds other rows from here on; no other scope is touched
                if ver.is_live:
                    self._note_change(ver.metadata, seq)
        for d in ids:
            self._current.pop(d, None)
            self._deleted_at[d] = seq
        for d in ids:
            self._seen_ancestors.pop(d, None)
        for d in stale:
            self._seen_ancestors.get(d, set()).difference_update(roots)
        self._redactions.append(seq)
        report = self._store.finish_erase(ids, seq, roots=roots)
        return {**report, "_retired": len(retired), "_failed": failed}

    def add_erase_listener(self, fn: Callable[[list[DocId]], object]) -> None:
        """Register ``fn(ids)``, called with the engine ids of every :meth:`erase_many` after its
        erasure has committed and been verified, outside the collection lock. Data kept beside the
        engine (an activation log, a cache) uses it to drop what it holds about those ids. Every
        listener runs even if another raises; the first exception is then re-raised, and the
        erasure itself stays committed. Listeners are not persisted: register them on each open."""
        self._erase_listeners.append(fn)

    def _traced_ids(self) -> set[DocId]:
        """Every id with a version, a retired index row or a stored record (tombstones included)."""
        with self._lock:
            return (
                {v.doc_id for v in self._versions.values()}
                | set(self._retired)
                | self._store.traced_ids()
            )

    def erasure_journal(self) -> dict[str, Seq]:
        """Keyed digests and sequence numbers of every erasure (no ids, no data). Pass it to
        :meth:`Database.open_collection` when restoring a backup of this collection."""
        return self._store.journal()

    def _erasure_residual(self) -> tuple[str, ...]:
        out = [
            "backups taken before this erasure: open them with erasures=erasure_journal() when restoring",
            "copies made outside the engine: exports, logs and caches of calling applications",
            "process memory: freed buffers can hold copies until reused; a restart clears them",
        ]
        if self.config.storage.shred_freed:
            out.append(
                "disk blocks: zero-filled in place, which clears them on ext4/xfs block devices but not on "
                "copy-on-write filesystems, SSD flash translation layers or storage snapshots"
            )
        else:
            out.append(
                "disk blocks freed before this erasure were not zero-filled and may hold copies"
            )
        return tuple(out)

    def rebuild_index(self) -> None:
        """Rebuild the ANN index from scratch (compacts graph tombstones)."""
        with self._lock, self._rewriting():  # renumbers every key under any reader: they run again
            self._check_writable()  # a half applied write is in memory, and a rebuild would count it
            # Every version an open snapshot (or transaction) can still see is kept, dead ones included, as vacuum
            # keeps them: keeping only the current versions made a snapshot pinned before the rebuild lose the old
            # version of every document written since, and read text statistics of the new state.
            horizon = self._snapshots.horizon(self.current_seq)
            kept = [(key, ver) for key, ver in self._versions.items() if ver.dead > horizon]
            gone = [ver for ver in self._versions.values() if ver.dead <= horizon]
            new_index = build_index(self.config, capacity=max(1024, len(kept) * 2))
            space = getattr(new_index, "space", None)
            if isinstance(space, PQSpace) and kept:
                mat = np.stack([self._vector_of(k) for k, _ in kept])
                space.train(mat)
            versions: dict[int, Version] = {}
            bm25 = BM25Index(Tokenizer()) if self.config.enable_text_index else None
            # ascending old keys map to ascending new keys: ``_versions`` stays in key order
            for new_key, (old_key, ver) in enumerate(kept):
                new_index.add(new_key, self._vector_of(old_key))
                versions[new_key] = Version(
                    new_key, ver.doc_id, ver.born, ver.dead, ver.metadata, ver.text
                )
                if bm25 is not None and ver.text:
                    bm25.add(new_key, ver.text, group=_scope_group(ver.metadata))
                    if not ver.is_live:
                        bm25.uncount(new_key)  # searchable by older snapshots, not counted
            if bm25 is not None:
                bm25.restart(self._visible_seq)

            def swap() -> None:
                # every statement sets an absolute value, so running it again completes a run that was cut off
                self._index = new_index
                self._retired = {}  # the new graph holds only the kept versions
                self._sample, self._sample_seen = [], 0
                self._versions = versions
                for ver in gone:
                    self._note_dropped(ver)  # a maximum: safe to repeat
                # keys were renumbered; rebuilt lazily on next use. A new index, and after the new table: a reader that
                # looked up the payload index before the version table can then never build the new one from the old table
                self._payload = PayloadIndex(self._lock)
                self._vis_init(versions)
                self._bm25 = bm25
                self._fields = FieldStats()
                self._fields_by_scope = {}
                self._owner_counts = Counter()
                for v in versions.values():
                    self._stats_add(
                        v.metadata
                    )  # (every version, as a write counts it and vacuum uncounts it)
                    if v.is_live:
                        self._owner_add(v.metadata)
                self._current = {v.doc_id: k for k, v in versions.items() if v.is_live}
                self._next_key = len(versions)
                for key in versions:
                    self._note_sample(key)

            try:
                swap()
            except BaseException:
                swap()  # half swapped, keys name other documents: finish, then let the interrupt through
                raise
            self._graph_file.rebuilt()

    def _save_graph(self, *, closing: bool = False) -> None:
        if self._broken or self._store.failed:
            return
        self._graph_file.save(
            self._index, self._versions.values(), len(self._current), closing=closing
        )

    def _vector_of(self, key: int) -> np.ndarray:
        return self._index.space.get(key)

    def flush(self) -> None:
        with self._lock:
            self._store.flush()

    def _relocate(self, directory: Path) -> None:
        """Rename the collection's directory in one step and go on using it (see :meth:`Database._publish_staged`)."""
        with self._lock:
            self._store.relocate(
                directory / "data", functools.partial(os.rename, self.dir, directory)
            )
            self.dir = directory
            self._scope_file = directory / SCOPE_VERSIONS_FILE

    def close(self) -> None:
        """Write what a clean restart needs and close the store. A second call does nothing: a handle kept after its
        Database closed must not write into a directory that another Database may hold by then."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._scope_next:  # a clean close writes the exact next serial, so the next run continues without a gap
                exact = {**self._scope_disk, **{s: n - 1 for s, n in self._scope_next.items()}}
                with contextlib.suppress(OSError):
                    self._save_scope_ceilings(exact)
            try:
                self._save_graph(closing=True)
            finally:
                self._store.close()

    def stats(self) -> dict[str, Any]:
        with self._lock:  # the text statistics walk the postings, which a writer resizes
            return {
                "name": self.name,
                "documents": len(self._current),
                "versions": len(self._versions),
                "open_snapshots": len(self._snapshots),
                "config": self.config.to_dict(),
                "index": {**self._index.stats(), "loaded_rows": self._loaded_rows},
                "storage": self._store.stats(),
                "text": self._bm25.stats() if self._bm25 else None,
                "kernel": kernel_info(),
            }

    def __repr__(self) -> str:  # pragma: no cover
        return f"<Collection {self.name!r} docs={len(self)} dim={self.config.dim}>"


def _try_lock(fd: int) -> bool:
    """Take the exclusive, non-blocking lock on the whole lock file. ``False``: someone holds it."""
    if sys.platform == "win32":
        os.lseek(fd, 0, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except OSError as exc:  # byte 0 is held by another descriptor
            if exc.errno in (errno.EACCES, errno.EDEADLOCK):
                return False
            raise
        return True
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


#: lock descriptors this process holds, with the PID that took them. A forked child inherits the
#: descriptors, and with them the parent's lock (flock belongs to the open file description), so it
#: would keep the directory locked after the parent closes. The child closes its copies at fork, and
#: never unlocks them: LOCK_UN on a shared description would release the parent's lock.
_HELD_LOCKS: dict[int, int] = {}


def _forget_inherited_locks() -> None:
    for fd in list(_HELD_LOCKS):
        with contextlib.suppress(OSError):
            os.close(fd)
    _HELD_LOCKS.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget_inherited_locks)


def _acquire_directory_lock(path: Path) -> int:
    """Open ``<path>/annex.lock``, lock it and record the holder; return the descriptor.

    Any failure after the descriptor is opened closes it, so a refused or broken open never leaves
    the directory locked. The PID and hostname written here are informational only: the decision
    is made by the OS lock, never by reading this file back.
    """
    lock_path = path / LOCK_FILE
    fd = private_opener(
        str(lock_path), os.O_RDWR | os.O_CREAT
    )  # no O_TRUNC: a holder's file is kept
    try:
        locked = _try_lock(fd)
        if not locked and sys.platform == "win32":
            for _ in range(
                20
            ):  # a holder that has just died frees its lock about a millisecond later
                time.sleep(0.005)
                locked = _try_lock(fd)
                if locked:
                    break
        if not locked:
            raise DatabaseLockedError(
                f"database '{path}' is already open: another process or Database object "
                f"holds its lock ({LOCK_FILE}); close that one first"
            )
        if (
            os.fstat(fd).st_nlink == 1
        ):  # a lock file with another name (a backup, or someone else's) is locked only
            os.ftruncate(fd, 0)
            os.lseek(fd, 0, os.SEEK_SET)
            os.write(fd, f"pid={os.getpid()} host={socket.gethostname()}\n".encode())
    except BaseException:
        os.close(fd)
        raise
    _HELD_LOCKS[fd] = os.getpid()
    return fd


def _release_lock_fd(fd: int) -> None:
    """Unlock and close a descriptor from :func:`_acquire_directory_lock`. Runs once."""
    if _HELD_LOCKS.get(fd) != os.getpid():
        return  # a forked child's copy, already closed at fork; never unlock the parent's lock
    del _HELD_LOCKS[fd]
    try:
        if sys.platform == "win32":
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:
        pass  # closing the descriptor releases the lock regardless
    finally:
        os.close(fd)


def _shred_tree(path: Path, *, keep_shared: bool = False) -> None:
    """Zero-fill and remove every file under ``path``, then the directories. A link is removed, never followed."""
    if is_link(path):
        path.unlink()
    elif path.is_dir():
        for entry in list(path.iterdir()):
            _shred_tree(entry, keep_shared=keep_shared)
        path.rmdir()
    else:
        shred(path, keep_shared=keep_shared)


def _require_unfinished(directory: Path) -> None:
    """Refuse a directory that carries a collection's name and no config unless a crash while it was being created left
    it. Anything that could hold a record is somebody's data."""
    if is_link(directory) or not directory.is_dir():
        raise ConfigError(f"{directory} exists and is not a collection: refusing to replace it")
    for p in directory.rglob("*"):
        if p.is_dir() and not is_link(p):
            continue
        leftover = p.name in ("MANIFEST.json", "MANIFEST.json.tmp", f"{CONFIG_FILE}.tmp") or (
            p.name == "wal.log" and p.stat().st_size == 0
        )
        if is_link(p) or not leftover:
            raise ConfigError(
                f"{directory} exists, is not a collection and holds {p.name!r}: refusing to replace it"
            )


def _fold(name: str) -> str:
    """A collection name as a case-insensitive, normalisation-insensitive filesystem compares it."""
    return unicodedata.normalize("NFC", name).casefold()


def _shred_collection(directory: Path) -> None:
    """Zero a collection's files before it is removed, unless it was configured not to. The config goes last, so a
    crash part-way leaves a directory that can be dropped again. A file a backup still names is left whole."""
    config = directory / CONFIG_FILE
    try:
        wanted = CollectionConfig.from_dict(read_sealed(config)[0]).storage.shred_freed
    except (OSError, CorruptionError, ValueError, TypeError, KeyError, AttributeError):
        wanted = True  # a damaged config is no reason to leave records on the disk
    if not wanted:
        return
    files = []
    for root, dirs, names in os.walk(directory):
        dirs[:] = [
            d for d in dirs if not is_link(Path(root) / d)
        ]  # a junction is a directory to os.walk
        files += [Path(root) / f for f in names]
    for path in sorted(files, key=lambda p: p == config):
        shred(path, keep_shared=True)


class _Held:
    """The directory lock's holder: a Database and each Collection it built keep it, and the last one frees it."""

    __slots__ = ("__weakref__",)


class Database:
    """A directory of collections.

    A database directory is opened by at most one ``Database`` object at a time. Opening it takes an
    exclusive OS lock on ``<path>/annex.lock`` and holds it until :meth:`close` (or the ``with``
    block exits, or the object is garbage collected, or the process dies). A second open, in this
    process or another, raises :class:`DatabaseLockedError`; the lock is never broken.

    NFS caveat: ``flock`` is advisory, and on network filesystems it may be unsupported or emulated
    (NFSv3 without lockd, some SMB mounts). There the refusal is only as reliable as the filesystem's
    locking. Keep each database on a local filesystem, or on one that honours ``flock``/``LockFileEx``.
    """

    def __init__(self, path: str | Path = ".annex-data") -> None:
        self.path = Path(path)
        self.path.mkdir(mode=PRIVATE_DIR, parents=True, exist_ok=True)
        warn_if_shared(self.path, _log)
        self._collections: dict[str, Collection] = {}
        self._staged: set[Collection] = set()  # being built, not yet under their names
        # creating or opening a collection is check-then-build: without this, two threads that meet a new name
        # at once (two imports, two first requests) each build a Collection on the same directory and both write it
        self._registry_lock = threading.RLock()
        self._signing_key: SigningKey | None = None
        self._lock_release: weakref.finalize | None = None
        self._lock_token: _Held | None = None
        # The lock is the last step: nothing may follow it without releasing it on failure.
        self._hold_lock()

    @property
    def signing_key(self) -> SigningKey | None:
        return self._signing_key

    @signing_key.setter
    def signing_key(self, key: SigningKey | None) -> None:
        """Sign every certificate this database's collections produce (open ones now, later ones when opened).

        Under the registry lock: a collection being created or opened reads the key and is registered in one step, so
        it cannot be registered just after this walk with the key it read before it."""
        with self._registry_lock:
            self._signing_key = key
            for coll in self._collections.values():
                coll.signing_key = key

    def _hold_lock(self) -> None:
        """Take the directory lock unless this object already holds it (after :meth:`close`)."""
        if self._lock_release is None:
            fd = _acquire_directory_lock(self.path)
            self._lock_token = _Held()
            self._lock_release = weakref.finalize(self._lock_token, _release_lock_fd, fd)
            self._sweep_staging()

    def _release_lock(self) -> None:
        release, self._lock_release = self._lock_release, None
        self._lock_token = None
        if release is not None:
            release()

    # ------------------------------------------------------------------
    def _dir_for(self, name: str) -> Path:
        return self.path / check_name(name)

    def _spelling_clash(self, name: str) -> str | None:
        """The name of an existing collection directory that ``name`` equals only up to case or Unicode normalisation.

        A case-insensitive filesystem (NTFS, APFS by default) stores such names in one directory: opening ``"M"`` beside
        ``"m"`` built a second Collection on the first one's files (two logs, two memories; acknowledged writes were lost
        on reopen), and passed a principal's collection check made for the other spelling. Only the exact spelling of a
        directory is ever used, on every filesystem, so a database also stays usable when it is copied to another.
        """
        key = _fold(check_name(name))
        clash = None
        for entry in self.path.iterdir():
            if entry.name == name:
                return None
            if clash is None and _fold(entry.name) == key and entry.is_dir():
                clash = entry.name
        return clash

    def list_collections(self) -> list[str]:
        return sorted(
            p.name for p in self.path.iterdir() if p.is_dir() and (p / CONFIG_FILE).exists()
        )

    def create_collection(
        self,
        name: str,
        dim: int,
        *,
        metric: Metric | str = Metric.COSINE,
        index: IndexKind | str = IndexKind.HNSW,
        exist_ok: bool = True,
        **kwargs: Any,
    ) -> Collection:
        """Create (or open, when ``exist_ok``) a collection."""
        with self._registry_lock:
            return self._create_collection(name, dim, metric, index, exist_ok, kwargs)

    def _create_collection(
        self,
        name: str,
        dim: int,
        metric: Metric | str,
        index: IndexKind | str,
        exist_ok: bool,
        kwargs: dict[str, Any],
    ) -> Collection:
        self._hold_lock()
        directory = self._dir_for(name)
        self._refuse_clash(name)
        cfg_path = directory / CONFIG_FILE
        if cfg_path.exists():
            if not exist_ok:
                raise SchemaError(f"collection {name!r} already exists")
            return self.open_collection(name)
        storage = kwargs.pop("storage", None) or StorageConfig()
        # A misspelt metric or index kind is a caller's mistake, so it raises the project's own
        # ConfigError (a 4xx over HTTP, a plain message in the CLI and MCP), not a bare ValueError.
        try:
            metric = Metric(metric)
            index = IndexKind(index)
        except ValueError as exc:
            raise ConfigError(
                f"{exc}; metrics: {[m.value for m in Metric]}, "
                f"index kinds: {[k.value for k in IndexKind]}"
            ) from exc
        config = CollectionConfig(
            name=name,
            dim=dim,
            metric=metric,
            index=index,
            storage=storage,
            **kwargs,
        )
        if directory.is_dir() and not is_link(directory):
            with contextlib.suppress(
                ConfigError
            ):  # anything that could hold a record is left as it is
                _require_unfinished(directory)
                _shred_tree(directory)
        directory.mkdir(mode=PRIVATE_DIR, parents=True, exist_ok=True)
        coll = Collection(directory, config)
        coll._lock_token = self._lock_token  # noqa: SLF001
        coll.signing_key = self._signing_key
        coll._write_config()  # noqa: SLF001
        self._collections[name] = coll
        return coll

    def _refuse_clash(self, name: str) -> None:
        clash = self._spelling_clash(name)
        if clash is not None:
            raise ConfigError(
                f"collection name {name!r} differs from the existing {clash!r} only in case or normalisation; "
                "a case-insensitive filesystem would store both in one directory"
            )

    # ------------------------------------------------------------------
    # collections built aside (atomic import)
    # ------------------------------------------------------------------
    def _staging_root(self) -> Path:
        """Where collections are built aside and dropped ones are cleared away. Never through a link."""
        root = self.path / STAGING_DIR
        if is_link(root):
            raise CorruptionError(f"{root} is a link: the engine does not write through links")
        root.mkdir(mode=PRIVATE_DIR, exist_ok=True)
        return root

    def _stage_collection(
        self, name: str, dim: int, *, metric: Metric, index: IndexKind
    ) -> Collection:
        """A collection built aside: it takes ``name`` only when :meth:`_publish_staged` puts it in place. Until then
        nothing lists or opens it, and a crash leaves only what the next open of the database removes."""
        with self._registry_lock:
            self._hold_lock()
            self._refuse_clash(name)
            config = CollectionConfig(name=name, dim=dim, metric=metric, index=index)
            target = self._dir_for(name)
            if os.path.lexists(target) and not (target / CONFIG_FILE).exists():
                _require_unfinished(target)  # say so now, not after the whole source has been read
            root = self._staging_root()
            directory = root / os.urandom(8).hex()
            directory.mkdir(mode=PRIVATE_DIR)
            try:
                coll = Collection(directory, config)
                coll._lock_token = self._lock_token  # noqa: SLF001
                coll._write_config()  # noqa: SLF001
            except BaseException:
                _shred_tree(directory)
                raise
            self._staged.add(coll)
            return coll

    def _publish_staged(self, coll: Collection) -> bool:
        """Rename a staged collection into place, durably and in one step. ``False``, leaving it staged, when a
        collection of that name exists by now."""
        with self._registry_lock:
            if coll not in self._staged:
                raise DatabaseLockedError(
                    "the database was closed while this collection was being built"
                )
            name = coll.name
            self._refuse_clash(name)
            target = self._dir_for(name)
            if (target / CONFIG_FILE).exists():
                return False
            if os.path.lexists(target):
                _require_unfinished(target)
                _shred_tree(target)
            root = coll.dir.parent
            coll.flush()
            coll._relocate(target)  # noqa: SLF001
            self._staged.discard(coll)
            coll.signing_key = self._signing_key
            self._collections[name] = coll
            fsync_dir(self.path)
            fsync_dir(root)
            with contextlib.suppress(OSError):  # another import may be using it
                root.rmdir()
            return True

    def _discard_staged(self, coll: Collection) -> None:
        """Drop a staged collection and shred its files. Does nothing for one that was published or dropped."""
        with self._registry_lock:
            if coll not in self._staged:
                return
            self._staged.discard(coll)
            coll._graph_file.stop()  # noqa: SLF001
            # a broken store cannot close cleanly; its files go anyway
            with contextlib.suppress(Exception):
                coll.close()
            try:
                _shred_tree(coll.dir)
            except OSError as exc:
                _log.warning("%s could not be removed; the next open will: %s", coll.dir, exc)
            with contextlib.suppress(OSError):
                coll.dir.parent.rmdir()

    def _sweep_staging(self) -> None:
        """Remove what a build that never finished left behind (a crash). The directory lock has just been taken, so
        nothing can be building there. Those records are out of every erasure's reach: the files are shredded."""
        root = self.path / STAGING_DIR
        try:
            if is_link(root) or not root.is_dir():
                return
            for entry in list(root.iterdir()):
                _shred_tree(
                    entry, keep_shared=True
                )  # a dropped collection's backup keeps its files
            root.rmdir()
        except OSError as exc:
            _log.warning("leftovers of an unfinished import in %s were not removed: %s", root, exc)

    def open_collection(self, name: str, *, erasures: dict[str, Seq] | None = None) -> Collection:
        """Open a collection; ``erasures`` (another copy's :meth:`Collection.erasure_journal`) are
        performed first, so a restored backup never serves data erased after it was taken."""
        known = self._collections.get(name)
        if known is not None and not erasures:
            return known  # the usual call: no lock, so a collection that is being built does not stall the others
        with self._registry_lock:
            return self._open_collection(name, erasures)

    def _open_collection(self, name: str, erasures: dict[str, Seq] | None) -> Collection:
        self._hold_lock()
        if name in self._collections:
            if erasures:
                raise SchemaError("apply an erasure journal when opening a collection, not after")
            return self._collections[name]
        cfg_path = self._dir_for(name) / CONFIG_FILE
        if not cfg_path.exists() or self._spelling_clash(name) is not None:
            raise NotFoundError(f"no such collection: {name!r}")
        raw, sealed = read_sealed(cfg_path)
        try:
            config = CollectionConfig.from_dict(raw)
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            raise CorruptionError(f"collection {name!r} has a damaged config: {exc!r}") from exc
        coll = Collection(self._dir_for(name), config, erasures=erasures)
        coll._lock_token = self._lock_token  # noqa: SLF001
        coll.signing_key = self._signing_key
        if not sealed:
            coll._write_config()  # noqa: SLF001 - a legacy config gains its checksum
        self._collections[name] = coll
        return coll

    def drop_collection(self, name: str) -> None:
        with self._registry_lock:
            self._hold_lock()
            if is_link(self._dir_for(name)):
                raise ConfigError(
                    f"collection {name!r} is a link: remove the link, and what it points at, yourself"
                )
            coll = self._collections.pop(name, None)
            if coll is not None:
                coll._graph_file.stop()  # noqa: SLF001
                coll.close()
            directory = self._dir_for(name)
            if not directory.exists() or self._spelling_clash(name) is not None:
                raise NotFoundError(f"no such collection: {name!r}")
            root = self._staging_root()
            doomed = root / os.urandom(8).hex()
            try:  # in one step the name is gone: a crash leaves only what the next open removes
                os.rename(directory, doomed)
                fsync_dir(self.path)
            except OSError:  # a mount point, or (Windows) a file someone else holds open
                doomed = directory
            _shred_collection(doomed)
            directory = doomed
            shutil.rmtree(directory)
            with contextlib.suppress(OSError):
                (self.path / STAGING_DIR).rmdir()

    def __getitem__(self, name: str) -> Collection:
        return self.open_collection(name)

    def __iter__(self) -> Iterator[str]:
        return iter(self.list_collections())

    def close(self) -> None:
        """Close every collection and release the directory lock. Safe to call twice."""
        try:
            with self._registry_lock:
                for coll in list(self._staged):
                    self._discard_staged(coll)
                failed: BaseException | None = None
                for coll in self._collections.values():
                    try:
                        coll.close()
                    except BaseException as exc:  # close the rest first: the lock is about to go
                        failed = failed or exc
                self._collections.clear()
                if failed is not None:
                    raise failed
        finally:
            self._release_lock()

    def __enter__(self) -> Database:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def stats(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "collections": {n: c.stats() for n, c in self._collections.items()},
        }
