"""Activation as a prior (PROVE rule R25): what a principal actually used, never a deletion.

A **use** is a retrieval the client confirms it used (``ScopedCollection.mark_used``). Uses give a
record a base-level activation for the principal that used it, in the form of Anderson & Schooler
(1991)::

    B = ln( sum over the pair's uses of  max(age_seconds, 1) ** -d ),   d = 0.5

and ``B`` enters a ranking only as a bounded, explicit prior, the record's **share of need among
the candidates being reranked**: the ACT-R need odds are proportional to ``exp(B)``, so over the
pool's records that have uses ``prior_i = exp(B_i - Bmax) / sum_j exp(B_j - Bmax)`` (records without
uses get 0; when no candidate has uses every prior is 0 and the ranking is the plain search's).
Multiplying every age by a constant ``c`` shifts every ``B`` by the same ``-d ln c``, so the shares
do not depend on the time unit. The share does depend on the pool, which is a property and not a
bug: it answers "which of these candidates is most likely needed now", not "how active is this
record in absolute terms". Nothing here removes or hides a record: no use means no prior.

Rules the module keeps:

* **Per principal.** Uses are kept per (principal id, record id) and only the principal's own uses
  ever reach its own ranking. A use log shared across principals would let one tenant read what
  another retrieves out of how its own results move (the class of leak found in round 10 for
  collection-wide BM25 statistics); keeping it per principal removes that by construction.
* **Once per session.** A pair counts at most once per session string, so a burst inside one
  session counts once and uses spread over sessions count more (the spacing effect).
* **At most 64 uses per pair.** Only the 64 most recent use times of a (principal, record) pair are
  kept; older ones are dropped, so a repeat in a session older than those 64 uses would count again.
* **Erasure reaches the log.** A record's entries are removed from memory and from the file when it
  is erased or deleted (the file is rewritten atomically and the old one shredded).

Persistence is an append-only file ``activation.log`` in the collection's directory, beside (not
inside) the engine's ``data`` directory: one line per use, ``<crc32 of the JSON, 8 hex digits> <JSON>``
with the JSON ``{"p": principal, "r": engine id, "s": session, "t": microseconds}``, fsynced on
append. The file is loaded lazily, on first use of the collection. A final line without its newline
is an append torn by a crash and is ignored (and cut before the next append); any other bad line is
a :class:`CorruptionError`, as in the store. Note that the engine's erasure verification scan
covers only ``data``, so it does not look into this file.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
import weakref
import zlib
from pathlib import Path
from typing import TYPE_CHECKING

from .errors import CorruptionError, SchemaError
from .storage.durable import fsync
from .storage.shred import fsync_dir, shred
from .util.fsmode import private_opener, require_regular

if TYPE_CHECKING:
    from .db import Collection

LOG_FILE = "activation.log"
DECAY = 0.5  # the exponent d
MAX_USES = 64  # kept per (principal, record)
MAX_IDS = 100  # records per mark_used call
MAX_SESSION = 128
_COMPACT_SLACK = 1024  # dead lines tolerated beyond the live ones before the file is rewritten


def _now_us() -> int:
    """The wall clock in microseconds since the epoch; tests replace this function."""
    return time.time_ns() // 1000


def check_session(session: object) -> str:
    if (
        not isinstance(session, str)
        or not 1 <= len(session) <= MAX_SESSION
        or not session.isprintable()
    ):
        raise SchemaError(f"session must be 1-{MAX_SESSION} printable characters")
    return session


def check_prior_weight(weight: object) -> float:
    if (
        isinstance(weight, bool)
        or not isinstance(weight, (int, float))
        or not math.isfinite(weight)
        or not 0.0 <= weight <= 1.0
    ):
        raise SchemaError("prior_weight must be a number from 0 to 1")
    return float(weight)


def base_level(use_times_us: list[int], now_us: int) -> float | None:
    """``B = ln(sum max(age_s, 1) ** -0.5)`` over the given use times; None with no uses."""
    if not use_times_us:
        return None
    total = sum(max((now_us - t) / 1e6, 1.0) ** -DECAY for t in use_times_us)
    return math.log(total)


def pool_shares(bs: dict[str, float | None]) -> dict[str, float | None]:
    """Each record's share of need within the pool: ``exp(B - Bmax) / sum exp(B_j - Bmax)`` over
    the records that have a base level (the shares sum to 1); None for a record without uses, and
    every value None when no record in the pool has uses."""
    known = [b for b in bs.values() if b is not None]
    if not known:
        return dict.fromkeys(bs)
    top = max(known)
    weights = {k: None if b is None else math.exp(b - top) for k, b in bs.items()}
    total = math.fsum(w for w in weights.values() if w is not None)
    return {k: None if w is None else w / total for k, w in weights.items()}


class ActivationLog:
    """The use log of one collection, shared by every view of it (see :func:`log_for`)."""

    def __init__(self, directory: Path) -> None:
        self.path = Path(directory) / LOG_FILE
        self._lock = threading.RLock()
        self._loaded = False
        # (principal id, engine id) -> [(t_us, session)], at most MAX_USES, oldest first
        self._uses: dict[tuple[str, str], list[tuple[int, str]]] = {}
        self._lines = 0  # lines in the file, live or not

    # -- file ------------------------------------------------------------------------------
    @staticmethod
    def _encode(principal: str, engine_id: str, session: str, t: int) -> bytes:
        body = json.dumps(
            {"p": principal, "r": engine_id, "s": session, "t": t}, separators=(",", ":")
        ).encode("ascii")  # ensure_ascii: the file is plain ASCII whatever the ids hold
        return b"%08x " % (zlib.crc32(body) & 0xFFFFFFFF) + body + b"\n"

    def _clear_leftovers(self) -> None:
        """Remove what a crash during a rewrite left: the unfinished copy, and the old file (which
        is still the live file when the crash came before the swap, so it is only unlinked then)."""
        require_regular(self.path)
        shred(self.path.with_name(LOG_FILE + ".tmp"), keep_shared=True)
        old = self.path.with_name(LOG_FILE + ".old")
        if os.path.lexists(old):
            if self.path.exists() and not old.is_symlink() and os.path.samefile(old, self.path):
                old.unlink()
            else:
                shred(old, keep_shared=True)

    def _load(self) -> None:
        if self._loaded:
            return
        uses: dict[tuple[str, str], list[tuple[int, str]]] = {}
        lines = 0
        self._clear_leftovers()
        if self.path.exists():
            raw = self.path.read_bytes()
            parts = raw.split(b"\n")
            parts.pop()  # after the last newline: empty, or a torn append
            for n, line in enumerate(parts):
                try:
                    crc, _, body = line.partition(b" ")
                    if len(crc) != 8 or int(crc, 16) != zlib.crc32(body) & 0xFFFFFFFF:
                        raise ValueError("checksum")
                    doc = json.loads(body.decode("ascii"))
                    p, r, s, t = doc["p"], doc["r"], doc["s"], doc["t"]
                    if (
                        set(doc) != {"p", "r", "s", "t"}
                        or not all(isinstance(x, str) for x in (p, r, s))
                        or isinstance(t, bool)
                        or not isinstance(t, int)
                    ):
                        raise ValueError("shape")
                except (ValueError, KeyError, TypeError, UnicodeDecodeError) as exc:
                    raise CorruptionError(f"{self.path}: line {n + 1} is damaged") from exc
                uses.setdefault((p, r), []).append((t, s))
                lines += 1
            for items in uses.values():
                items.sort(key=lambda x: x[0])
                first: dict[
                    str, int
                ] = {}  # a session counts once: a retried write may have left two lines
                for t, session in items:
                    first.setdefault(session, t)
                items[:] = [(t, session) for session, t in first.items()]
                del items[:-MAX_USES]
        self._uses, self._lines, self._loaded = uses, lines, True

    def _live(self) -> int:
        return sum(len(v) for v in self._uses.values())

    def _append(self, entries: list[tuple[str, str, str, int]]) -> None:
        if self.path.exists():
            raw = self.path.read_bytes()
            if raw and not raw.endswith(b"\n"):  # cut a torn final line so lines never run together
                tmp = self.path.with_name(LOG_FILE + ".tmp")
                with open(tmp, "wb", opener=private_opener) as fh:
                    fh.write(raw[: raw.rfind(b"\n") + 1])
                    fh.flush()
                    fsync(fh.fileno())
                self._swap_in(
                    tmp, keep_shared=True
                )  # never cut in place: the file may have other names
        with open(self.path, "ab", opener=private_opener) as fh:
            fh.write(b"".join(self._encode(*e) for e in entries))
            fh.flush()
            fsync(fh.fileno())
        for principal, eid, session, t in entries:  # only now: a failed write must not count
            items = self._uses.setdefault((principal, eid), [])
            items.append((t, session))
            items.sort(key=lambda x: x[0])
            del items[:-MAX_USES]
        self._lines += len(entries)
        if self._lines > 2 * self._live() + _COMPACT_SLACK:
            self._rewrite(keep_shared=True)  # routine: a hard-link backup keeps its copy

    def _swap_in(self, tmp: Path, *, keep_shared: bool) -> None:
        """Put ``tmp`` in the log's place and zero the file it replaces."""
        old = self.path.with_name(LOG_FILE + ".old")
        linked = False
        if (
            self.path.exists()
        ):  # a second name for the old inode, so it can be zeroed after the swap
            try:
                old.unlink(missing_ok=True)  # a name only: never zero whatever already sits there
                os.link(self.path, old)
                linked = True
            except OSError:
                pass
        os.replace(tmp, self.path)
        fsync_dir(self.path.parent)
        if linked:
            shred(old, keep_shared=keep_shared)

    def _rewrite(self, *, keep_shared: bool = False) -> None:
        """Replace the file by the live entries: temp file, fsync, rename, fsync of the directory;
        the replaced file's bytes are zeroed, as for every file the engine replaces."""
        if not self._uses:
            shred(self.path, keep_shared=keep_shared)
            self._lines = 0
            return
        tmp = self.path.with_name(LOG_FILE + ".tmp")
        count = 0
        with open(tmp, "wb", opener=private_opener) as fh:
            for (p, r), items in sorted(self._uses.items()):
                for t, s in items:
                    fh.write(self._encode(p, r, s, t))
                    count += 1
            fh.flush()
            fsync(fh.fileno())
        self._swap_in(tmp, keep_shared=keep_shared)
        self._lines = count

    # -- API -------------------------------------------------------------------------------
    def ids(self) -> set[str]:
        """The engine ids the log holds a use of."""
        with self._lock:
            self._load()
            return {engine_id for _, engine_id in self._uses}

    def mark(
        self, principal: str, engine_ids: list[str], session: str, t_us: int | None = None
    ) -> int:
        """Record a use of each id by ``principal`` in ``session``; the number newly counted (an id
        already used by this principal in this session counts once, and adds nothing)."""
        with self._lock:
            self._load()
            t = _now_us() if t_us is None else t_us
            fresh: list[tuple[str, str, str, int]] = []
            for eid in dict.fromkeys(engine_ids):
                if all(s != session for _, s in self._uses.get((principal, eid), ())):
                    fresh.append((principal, eid, session, t))
            if fresh:
                self._append(fresh)
            return len(fresh)

    def priors(
        self, principal: str, engine_ids: list[str], now_us: int | None = None
    ) -> dict[str, tuple[float, float] | None]:
        """For each id ``(B, share)``, or None where the principal has no use of it; the share is
        the id's :func:`pool_shares` entry, the pool being ``engine_ids``."""
        with self._lock:
            self._load()
            now = _now_us() if now_us is None else now_us
            bs: dict[str, float | None] = {}
            for eid in engine_ids:
                items = self._uses.get((principal, eid))
                bs[eid] = base_level([t for t, _ in items], now) if items else None
            shares = pool_shares(bs)
            out: dict[str, tuple[float, float] | None] = {}
            for eid, b in bs.items():
                share = shares[eid]
                out[eid] = None if b is None or share is None else (b, share)
            return out

    def uses_of(self, principal: str, engine_id: str) -> list[tuple[int, str]]:
        with self._lock:
            self._load()
            return list(self._uses.get((principal, engine_id), ()))

    def purge(self, engine_ids: list[str]) -> int:
        """Drop every principal's uses of these records, in memory and in the file; the number of
        use entries removed."""
        gone = set(engine_ids)
        with self._lock:
            self._load()
            doomed = [key for key in self._uses if key[1] in gone]
            removed = sum(len(self._uses[key]) for key in doomed)
            for key in doomed:
                del self._uses[key]
            if doomed:  # rewritten from memory, which also drops the pair's entries beyond 64
                self._rewrite()
            return removed


_LOGS: weakref.WeakKeyDictionary[Collection, ActivationLog] = weakref.WeakKeyDictionary()
_LOGS_LOCK = threading.Lock()


def log_for(collection: Collection) -> ActivationLog:
    """The one :class:`ActivationLog` of a collection, created (and hooked to erasure) on first
    use. It holds the path, never the collection, so the weak map can let the collection go."""
    with _LOGS_LOCK:
        log = _LOGS.get(collection)
        if log is None:
            log = _LOGS[collection] = ActivationLog(collection.dir)
            collection.add_erase_listener(log.purge)
        return log
