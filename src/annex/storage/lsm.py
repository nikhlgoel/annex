"""LSM-style store: memtable + WAL + immutable segments + compaction."""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import os
import re
import struct
import time
import zlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..config import PRIVATE_DIR, StorageConfig
from ..errors import CorruptionError, DatabaseLockedError
from ..types import Metadata, Seq
from ..util.fsmode import private_opener, require_own_directory, require_regular
from .codec import (
    DIGEST_BYTES,
    Frame,
    FrameType,
    decode_delete,
    decode_erase,
    decode_put,
    encode_delete,
    encode_erase,
    encode_put,
)
from .durable import fsync
from .sealed import read_sealed, write_sealed
from .segment import Segment, SegmentWriter
from .shred import free, fsync_dir
from .wal import WriteAheadLog

MANIFEST = "MANIFEST.json"
#: opens a log that was damaged after a clean close, losing what cannot be read
ACCEPT_LOG_LOSS = "ANNEX_ACCEPT_LOG_LOSS"
JOURNAL = (
    "erasures.log"  # one line per erased id: keyed digest and sequence; never the id or its data
)
GRAPH = (
    "graph.agrf"  # the links of the vector index (see `annex.graph_file`), never a vector or an id
)
_MAX_SEQ = 1 << 61
MIN_NEEDLE = 8  # bytes; erased strings shorter than this are not used as evidence in the scan
FLAG_TXN = 1  # frame belongs to a transaction; applied on recovery only if its TXN_COMMIT follows
#: what an interrupted write can leave behind: a segment, or the temporary file of a segment, manifest or log rotation
_LEFTOVER = re.compile(
    rf"seg-[0-9a-z-]+\.aseg(\.tmp)?|{re.escape(MANIFEST)}\.tmp|MANIFEST\.tmp|wal\.log(\.shred)?\.tmp|erasures\.log\.tmp"
    rf"|{re.escape(GRAPH)}\.tmp"
)


def _numbered(seq: object) -> Seq:
    """A sequence number read from a file, refused if no store could have reached it: visibility is kept in 64-bit
    integers that end at :data:`annex.mvcc.INF`, and later writes are numbered from here."""
    if type(seq) is not int or not 0 <= seq < _MAX_SEQ:
        raise CorruptionError(f"{seq!r} is not a sequence number")
    return seq


@dataclass(slots=True)
class StoredRecord:
    """A record as the storage layer sees it, including MVCC bookkeeping."""

    id: str
    vector: np.ndarray | None
    metadata: Metadata = field(default_factory=dict)
    text: str | None = None
    seq: Seq = 0
    deleted: bool = False


class LSMStore:
    """Durable key/vector store with log-structured writes.

    The merged view of all live records is kept in memory (``self._table``)
    because the vector index needs the vectors resident anyway; segments provide
    durability, bounded WAL size and fast restart, exactly as in an LSM tree.
    """

    def __init__(
        self,
        directory: str | os.PathLike[str],
        dim: int,
        config: StorageConfig | None = None,
        *,
        erasures: dict[str, Seq] | None = None,
    ) -> None:
        self.dir = Path(directory)
        require_own_directory(self.dir)
        self.dir.mkdir(mode=PRIVATE_DIR, parents=True, exist_ok=True)
        self.dim = dim
        self.config = config or StorageConfig()

        self._table: dict[str, StoredRecord] = {}
        self._memtable: dict[str, StoredRecord] = {}
        self._segments: list[str] = []
        self._seq: Seq = 0
        self._mutations_since_checkpoint = 0
        self._in_txn = False
        #: keyed digests of erased ids -> erasure sequence, until every file is purged and verified
        self._pending: dict[str, Seq] = {}
        self._cascaded: dict[
            str, Seq
        ] = {}  # what a running erasure reaches beyond `_pending`; never durable
        self._salt = b""
        self._recovered_erased: set[str] = (
            set()
        )  # ids dropped while recovering an unfinished erasure
        self._failed: str | None = None  # see `failed`
        self._journal_mark: tuple[int, int] | None = None
        #: true while opening: nobody asked for what recovery shreds, and a received directory chooses what that is,
        #: so a file with another name (a backup, or someone else's) only loses this one
        self.spare_shared = True
        #: set by :meth:`close`. A closed store has given up the directory (its Database released the lock, and
        #: another may hold it now), so it never writes there again: not a frame, a segment or a manifest.
        self._closed = False

        self.wal = WriteAheadLog(self.dir / "wal.log", sync=self.config.wal_sync)
        try:
            self._recover(erasures or {})
        except CorruptionError:
            self.wal.close()
            raise
        except (ValueError, TypeError, KeyError, IndexError, AttributeError, struct.error) as exc:
            # damaged files decode into nonsense before anything can check them: refuse to open
            self.wal.close()
            raise CorruptionError(f"store at {self.dir} is damaged: {exc!r}") from exc
        except FileNotFoundError as exc:
            self.wal.close()
            raise CorruptionError(f"store at {self.dir} is missing a file: {exc}") from exc
        self.spare_shared = False

    # ------------------------------------------------------------------
    # recovery
    # ------------------------------------------------------------------
    @property
    def manifest_path(self) -> Path:
        return self.dir / MANIFEST

    def _read_manifest(self) -> dict:
        if not self.manifest_path.exists():
            if any(self.dir.glob("seg-*.aseg")):
                # the first manifest is written before the first segment: without it, every segment would be taken for
                # the leftover of a crash and destroyed
                raise CorruptionError(
                    f"{self.manifest_path} is missing but the store has segment files: restore the manifest"
                )
            return {"segments": [], "seq": 0, "dim": self.dim}
        manifest, _sealed = read_sealed(self.manifest_path)
        return manifest

    def _write_manifest(self, *, seal_log: bool = False) -> None:
        payload = {
            "segments": self._segments,
            "seq": self._seq,
            "dim": self.dim,
            "erase_salt": self._salt.hex(),
            "pending_erasures": self._pending,
            "updated_at": time.time(),
        }
        if self._journal_mark is not None:
            payload["journal_lines"], payload["journal_crc"] = self._journal_mark
        if (
            seal_log
        ):  # only a close does this: an open drops it again before anything can change the log
            data = self.wal.path.read_bytes()
            payload["log_end"], payload["log_crc"] = len(data), zlib.crc32(data)
        write_sealed(self.manifest_path, payload)

    def _journal_state(self) -> tuple[int, int]:
        """``(lines, checksum)`` of the erasure journal's complete lines."""
        path = self.dir / JOURNAL
        require_regular(path)
        raw = path.read_bytes() if path.exists() else b""
        complete = raw[: raw.rfind(b"\n") + 1]
        return complete.count(b"\n"), zlib.crc32(complete)

    def _check_against_close(self, manifest: dict) -> None:
        """Compare the journal and the log with what the manifest recorded about them.

        A torn final record looks the same as damage, so without a second witness a log that lost acknowledged records
        after a clean close opened as if nothing had happened, and a shortened journal let a restored backup serve what
        had been erased."""
        lines = manifest.get("journal_lines")
        if lines:
            path = self.dir / JOURNAL
            require_regular(path)
            raw = path.read_bytes() if path.exists() else b""
            head = b"".join(raw.splitlines(keepends=True)[:lines])
            if head.count(b"\n") != lines or zlib.crc32(head) != manifest.get("journal_crc"):
                raise CorruptionError(f"{path}: the erasure journal is damaged or has lost lines")
        end = manifest.get("log_end")
        if end is None:
            return
        data = self.wal.path.read_bytes()
        intact = len(data) >= end and zlib.crc32(data[:end]) == manifest.get("log_crc")
        if not intact and os.environ.get(ACCEPT_LOG_LOSS) != "1":
            raise CorruptionError(
                f"{self.wal.path} was damaged or shortened after it was closed cleanly: restore it, or set "
                f"{ACCEPT_LOG_LOSS}=1 to open with whatever is still readable"
            )
        kept = {k: v for k, v in manifest.items() if k not in ("log_end", "log_crc")}
        with contextlib.suppress(
            OSError
        ):  # a full disk: the log can only grow from here, so the record stays true
            write_sealed(self.manifest_path, kept)

    def digest(self, rec_id: str) -> bytes:
        """Keyed digest naming an erased id in logs and the manifest without storing the id."""
        return hmac.new(self._salt, rec_id.encode("utf-8"), hashlib.sha256).digest()

    def _recover(self, erasures: dict[str, Seq]) -> None:
        manifest = self._read_manifest()
        if manifest.get("dim", self.dim) != self.dim:
            raise CorruptionError(f"store dim {manifest['dim']} != requested dim {self.dim}")
        self._check_against_close(manifest)
        self._journal_mark = self._journal_state()
        self._segments = [self._segment_name(n) for n in manifest.get("segments", [])]
        self._seq = int(manifest.get("seq", 0))
        salt_known = bool(manifest.get("erase_salt"))
        self._salt = bytes.fromhex(manifest.get("erase_salt", "")) or os.urandom(16)
        self._pending = {k: int(v) for k, v in manifest.get("pending_erasures", {}).items()}
        own = self.journal()
        missing = {d: s for d, s in erasures.items() if own.get(d, -1) < s}
        if missing:  # erasures this copy has not performed (a restored backup): perform them now
            for d, s in missing.items():
                self._pending[d] = max(self._pending.get(d, 0), s)
            self._seq = _numbered(max(self._seq, *missing.values()))
            # the manifest first: once the journal names them, a later open would take them as done
            self._write_manifest()
            self._journal_append(missing)
        journaled = self.journal()
        if (
            journaled
        ):  # later writes must be numbered after every erasure, or they would look older than it
            self._seq = max(self._seq, *journaled.values())
        _numbered(self._seq)
        self._shred_orphans()

        for name in self._segments:  # oldest first: later segments overwrite
            seg = Segment(self.dir / name)
            for entry in seg:
                self._apply_entry(
                    StoredRecord(
                        id=entry.id,
                        vector=seg.vector_of(entry),
                        metadata=entry.metadata,
                        text=entry.text,
                        seq=entry.seq,
                        deleted=entry.deleted,
                    )
                )

        pending: list = []  # frames of a transaction whose commit marker has not been seen yet
        unfinished_at = 0  # where the first of them starts in the log
        at_tail = True  # nothing that took effect was written after it
        for frame in self.wal.replay():
            if frame.flags & FLAG_TXN and frame.type in (FrameType.PUT, FrameType.DELETE):
                # numbers rise within a transaction: one that does not is the first of the next transaction, and
                # what is held was cut short by a crash (a log written before such frames were removed on open)
                if pending and frame.seq <= pending[-1].seq:
                    pending = []
                if not pending:
                    unfinished_at, at_tail = self.wal.frame_start, True
                pending.append(frame)
                continue
            if frame.type is FrameType.TXN_COMMIT:
                for f in pending:
                    self._replay_frame(f)
                pending = []
                self._seq = max(self._seq, frame.seq)
                continue
            pending = []  # a transaction without its commit marker never happened
            at_tail = False
            self._replay_frame(frame)
        # an erasure whose ERASE frame is durable but whose journal line is not (a crash between
        # the two) must still reach the journal, or a backup restored later would not replay it
        own = self.journal()
        unjournaled = {d: s for d, s in self._pending.items() if own.get(d, -1) < s}
        if unjournaled:
            self._journal_append(unjournaled)
        if self._pending:  # an erasure was logged but its purge did not finish: finish it now
            # an ERASE frame follows the writes it erases, so records replayed before it was seen
            # are still here: every live record is checked against every pending erasure
            doomed = {
                r
                for t in (self._table, self._memtable)
                for r, rec in t.items()
                if self._erased_before(r, rec.seq)
            }
            self._purge(self._recovered_erased | doomed)
            self._recovered_erased = set()
        else:
            if not salt_known:
                self._write_manifest()  # the salt must be durable before any erasure names an id with it
            if pending:
                self._drop_unfinished(unfinished_at if at_tail else None)

    def _drop_unfinished(self, offset: int | None) -> None:
        """The log ends in frames of a transaction that never committed. They must leave the log before anything is
        appended to it: the next transaction's commit marker would commit them too, and a write that was never
        acknowledged would come back at the following open.

        They are normally the end of the log, which is then cut there. ``None``: a log written by an older version has
        acknowledged writes after them, which must be kept, so what counts is rewritten instead."""
        if offset is not None:
            self.wal.cut(offset)
        elif self._memtable:
            self.flush()  # what did commit moves to a segment, and the log is replaced
        else:
            self._write_manifest()
            self.wal.rotate(shred=self.config.shred_freed)

    def relocate(self, directory: Path, rename: Callable[[], None]) -> None:
        """Let ``rename`` move the store's files to ``directory``, and go on writing them there."""
        self._check_usable()
        self.wal.close()  # Windows cannot rename a directory that holds an open file
        try:
            rename()
            self.dir = Path(directory)
        finally:
            self.wal.reopen(self.dir / "wal.log")

    def _segment_name(self, name: object) -> str:
        """A segment the manifest lists is a file of this directory: compaction and erasure shred what it names."""
        if not isinstance(name, str) or Path(name).name != name or not name.endswith(".aseg"):
            raise CorruptionError(
                f"the manifest names {name!r}, which is not a segment of this store"
            )
        require_regular(self.dir / name)
        return name

    def _shred_orphans(self) -> None:
        """Files the manifest does not list are leftovers of an interrupted rewrite; shred them. Only names the
        engine writes: a directory may hold files that are someone else's."""
        keep = set(self._segments) | {MANIFEST, "wal.log", JOURNAL}
        for f in self.dir.iterdir():
            if (
                f.name not in keep
                and _LEFTOVER.fullmatch(f.name)
                and (f.is_file() or f.is_symlink())
            ):
                free(f, shred_first=True, keep_shared=True)

    def _replay_frame(self, frame: Frame) -> None:
        self._seq = max(self._seq, _numbered(frame.seq))
        if frame.type is FrameType.ERASE:
            for d in decode_erase(frame.payload):
                self._pending[d.hex()] = max(self._pending.get(d.hex(), 0), frame.seq)
            return
        if frame.type is FrameType.PUT:
            rid, vec, meta, text = decode_put(frame.payload)
            rec = StoredRecord(rid, vec, meta, text, frame.seq, False)
        elif frame.type is FrameType.DELETE:
            rec = StoredRecord(decode_delete(frame.payload), None, {}, None, frame.seq, True)
        else:
            return
        self._apply_entry(rec)
        self._memtable[rec.id] = rec

    def _apply_entry(self, rec: StoredRecord) -> None:
        _numbered(rec.seq)
        if self._erased_before(rec.id, rec.seq):
            self._recovered_erased.add(rec.id)
            return  # written before an erasure that recovery is still completing
        current = self._table.get(rec.id)
        if current is None or rec.seq >= current.seq:
            self._table[rec.id] = rec

    def _erased_before(self, rec_id: str, seq: Seq) -> bool:
        if not self._pending and not self._cascaded:
            return False
        d = self.digest(rec_id).hex()
        cut = self._pending.get(d, self._cascaded.get(d))
        return cut is not None and seq < cut

    # ------------------------------------------------------------------
    # writes
    # ------------------------------------------------------------------
    @property
    def seq(self) -> Seq:
        return self._seq

    def next_seq(self) -> Seq:
        self._seq += 1
        return self._seq

    def _check_usable(self) -> None:
        if self._closed:
            raise DatabaseLockedError(
                f"the store at {self.dir} was closed and no longer holds its database's lock; "
                "open the collection again through a Database"
            )
        if self.failed:
            raise CorruptionError(self.failed)

    @property
    def failed(self) -> str | None:
        """Why this store refuses to write until it is reopened (``None``: it does not).

        Set by the owner when its in-memory state may differ from the log, or by the log when a
        failed append could not be cut back out; a flush then would make that state durable.
        """
        return self._failed or self.wal.failed

    @failed.setter
    def failed(self, reason: str | None) -> None:
        self._failed = reason

    @staticmethod
    def frame_of(rec: StoredRecord, *, txn: bool) -> Frame:
        """The log frame for one record; raises before anything is written if it cannot be encoded."""
        flags = FLAG_TXN if txn else 0
        if rec.deleted:
            return Frame(FrameType.DELETE, rec.seq, encode_delete(rec.id), flags)
        assert rec.vector is not None  # only a deletion has no vector
        return Frame(
            FrameType.PUT, rec.seq, encode_put(rec.id, rec.vector, rec.metadata, rec.text), flags
        )

    def log(self, records: list[StoredRecord], *, txn: bool) -> None:
        """Make ``records`` durable in the log in one append, without touching memory.

        ``txn``: the frames are marked and followed by a commit marker, and the append is synced,
        so the group is applied by recovery all or none. Either every frame is in the log or none
        is (see :meth:`WriteAheadLog.append_many`); the caller applies them with :meth:`apply` after.
        """
        self._check_usable()
        frames = [self.frame_of(r, txn=txn) for r in records]
        last = max(r.seq for r in records)
        if txn:
            frames.append(Frame(FrameType.TXN_COMMIT, last, b""))
        self.wal.append_many(frames, fsync=txn)
        self._seq = max(self._seq, last)

    def log_mark(self) -> int:
        """The log's current end, for :meth:`unlog`."""
        return self.wal.size_bytes

    def unlog(self, mark: int) -> None:
        """Cut the log back to ``mark``: frames written since never happened."""
        self.wal.withdraw(mark)

    def apply(self, rec: StoredRecord) -> None:
        """Enter a record already made durable by :meth:`log` into the in-memory tables."""
        self._apply_entry(rec)
        self._memtable[rec.id] = rec
        self._mutations_since_checkpoint += 1

    def maybe_flush(self) -> None:
        """Flush the memtable once it holds as many records as the configuration allows."""
        if not self._in_txn and len(self._memtable) >= self.config.memtable_max_records:
            self.flush()

    def put(
        self,
        rec_id: str,
        vector: np.ndarray,
        metadata: Metadata | None = None,
        text: str | None = None,
        *,
        seq: Seq | None = None,
        txn: bool = False,
    ) -> StoredRecord:
        self._check_usable()
        seq = seq if seq is not None else self._seq + 1
        vec = np.asarray(vector, dtype=np.float32)
        rec = StoredRecord(rec_id, vec, metadata or {}, text, seq, False)
        self.wal.append(self.frame_of(rec, txn=txn))  # all or nothing, before any state changes
        self._seq = max(self._seq, seq)
        self.apply(rec)
        self.maybe_flush()
        return rec

    def delete(
        self, rec_id: str, *, seq: Seq | None = None, txn: bool = False
    ) -> StoredRecord | None:
        self._check_usable()
        existing = self._table.get(rec_id)
        if existing is None or existing.deleted:
            return None
        seq = seq if seq is not None else self._seq + 1
        rec = StoredRecord(rec_id, None, {}, None, seq, True)
        self.wal.append(self.frame_of(rec, txn=txn))
        self._seq = max(self._seq, seq)
        self.apply(rec)
        self.maybe_flush()
        return rec

    def begin_txn(self) -> None:
        """Following writes form one unit: recovery applies all of them or none."""
        self._in_txn = True

    def abort_txn(self) -> None:
        """Leave transaction mode without a commit marker: recovery will drop the partial frames."""
        self._in_txn = False

    def commit_txn(self) -> None:
        self.wal.append(Frame(FrameType.TXN_COMMIT, self._seq, b""))
        self._in_txn = False
        self.maybe_flush()

    # ------------------------------------------------------------------
    # reads
    # ------------------------------------------------------------------
    def get(self, rec_id: str) -> StoredRecord | None:
        rec = self._table.get(rec_id)
        return None if rec is None or rec.deleted else rec

    def traced_ids(self) -> set[str]:
        """Ids with any record held, tombstones included, in memory or in a segment."""
        held = set(self._table) | set(self._memtable)
        for name in self._segments:
            held |= {e.id for e in Segment(self.dir / name)}
        return held

    def has_trace(self, rec_id: str) -> bool:
        """Whether any record for ``rec_id`` is held, a delete tombstone included."""
        return rec_id in self._table or rec_id in self._memtable

    def __contains__(self, rec_id: object) -> bool:
        return isinstance(rec_id, str) and self.get(rec_id) is not None

    def __len__(self) -> int:
        return sum(1 for r in self._table.values() if not r.deleted)

    def iter_live(self) -> Iterator[StoredRecord]:
        for rec in self._table.values():
            if not rec.deleted:
                yield rec

    # ------------------------------------------------------------------
    # flush / compaction
    # ------------------------------------------------------------------
    def every_metadata(self) -> Iterator[tuple[str, Metadata, Seq]]:
        """``(id, metadata, seq)`` of every record in memory, a segment or the log, shadowed versions included."""
        for held in (self._table, self._memtable):
            for rec in held.values():
                if not rec.deleted:
                    yield rec.id, rec.metadata, rec.seq
        for name in self._segments:
            for entry in Segment(self.dir / name):
                if not entry.deleted:
                    yield entry.id, entry.metadata, entry.seq
        for frame in self.wal.replay():  # a version overwritten before a flush is only here
            if frame.type is FrameType.PUT:
                rid, _vec, meta, _text = decode_put(frame.payload)
                yield rid, meta, frame.seq

    def drop_shadowed(self) -> None:
        """Leave no replaced or deleted version in any file: flush, compact fully, shred what is replaced."""
        self.flush(shred=True)
        self.compact(shred=True)

    def flush(self, *, shred: bool | None = None) -> str | None:
        """Persist the memtable as a new immutable segment, then rotate the WAL."""
        if not self._memtable:
            return None
        self._check_usable()  # memory may hold a write the log does not: never make it durable
        name = f"seg-{len(self._segments):06d}-{int(time.time() * 1000)}-{os.urandom(3).hex()}.aseg"
        writer = SegmentWriter(self.dir / name, self.dim)
        for rec in sorted(self._memtable.values(), key=lambda r: r.id):
            writer.add(rec.id, rec.seq, rec.vector, rec.metadata, rec.text, rec.deleted)
        writer.finish()
        self._segments.append(name)
        self._memtable.clear()
        self._write_manifest()
        # ``shred`` is given only by erasure, which destroys every name; routine work spares a hard-link backup
        self.wal.rotate(
            shred=self.config.shred_freed if shred is None else shred,
            keep_shared=shred is None or self.spare_shared,
        )
        if len(self._segments) >= self.config.compaction_trigger:
            self.compact(shred=shred)
        return name

    def compact(self, *, shred: bool | None = None) -> str | None:
        """Merge every segment into one, dropping shadowed rows and tombstones.

        Correctness rule: a tombstone may only be dropped by a *full* compaction
        (one covering every segment), which is what this method performs.
        """
        if len(self._segments) < 2:
            return None
        self._check_usable()
        merged: dict[str, StoredRecord] = {}
        for name in self._segments:
            seg = Segment(self.dir / name)
            for entry in seg:
                prev = merged.get(entry.id)
                if prev is None or entry.seq >= prev.seq:
                    merged[entry.id] = StoredRecord(
                        entry.id,
                        seg.vector_of(entry),
                        entry.metadata,
                        entry.text,
                        entry.seq,
                        entry.deleted,
                    )
        name = f"seg-{len(self._segments):06d}-compact-{int(time.time() * 1000)}-{os.urandom(3).hex()}.aseg"
        writer = SegmentWriter(self.dir / name, self.dim)
        for rec in sorted(merged.values(), key=lambda r: r.id):
            if rec.deleted:
                continue  # full compaction: tombstone has no older row to hide
            writer.add(rec.id, rec.seq, rec.vector, rec.metadata, rec.text, False)
        writer.finish()
        old = self._segments
        self._segments = [name]
        self._write_manifest()
        for stale in old:
            free(
                self.dir / stale,
                shred_first=self.config.shred_freed if shred is None else shred,
                keep_shared=shred is None or self.spare_shared,
            )
        return name

    # ------------------------------------------------------------------
    # erasure
    # ------------------------------------------------------------------
    def erase(self, ids: list[str], seq: Seq) -> dict:
        """Remove every stored version of ``ids`` from memory and every file, then verify.

        Crash-safe order: (1) a payload-free ERASE frame and the pending digests are made durable;
        (2) affected segments are rewritten and the memtable flushed without the ids; (3) the
        manifest switches to the new files; (4) the WAL and the replaced segments are shredded;
        (5) every file is scanned for the erased bytes and the pending digests are cleared. A crash
        at any point is finished by recovery, which drops records older than the erasure, redoes
        the purge and shreds files the manifest no longer lists.
        """
        self.log_erase(ids, seq)
        return self.finish_erase(ids, seq)

    def log_erase(self, ids: list[str], seq: Seq) -> None:
        """Step (1) of :meth:`erase`, its commit point: once the synced ERASE frame is in the log,
        recovery finishes the erasure whatever happens next. Fails all or nothing, touching no state."""
        self._check_usable()
        frame = Frame(FrameType.ERASE, seq, encode_erase([self.digest(i) for i in ids]))
        self.wal.append_many([frame], fsync=True)
        self._seq = max(self._seq, seq)

    def finish_erase(self, ids: list[str], seq: Seq, *, roots: list[str] | None = None) -> dict:
        """Steps (2)-(5) of :meth:`erase`, after :meth:`log_erase`. ``roots`` are the ids that were asked for,
        when ``ids`` also holds records made from them. Only roots are made durable, in the ERASE frame, the
        manifest and the journal: the rest is found again from each record's ancestry, by recovery or by a
        restored backup. Naming them would erase an older, unrelated record that had one of their ids."""
        named = [self.digest(i).hex() for i in (ids if roots is None else roots)]
        if named:
            self._journal_append(dict.fromkeys(named, seq))  # survives the purge
        for d in named:
            self._pending[d] = seq
        for i in ids:
            d = self.digest(i).hex()
            if d not in self._pending:
                self._cascaded[d] = seq
        self._write_manifest()
        return self._purge(set(ids))

    def _purge(self, ids: set[str]) -> dict:
        for name in (GRAPH, f"{GRAPH}.tmp"):  # they link the erased rows to what is near them
            graph = self.dir / name
            if graph.is_file() or graph.is_symlink():
                free(graph, shred_first=True, keep_shared=self.spare_shared)
        needles = self._needles(ids)
        for rid in ids:
            rec = self._table.get(rid)
            if rec is not None and self._erased_before(rid, rec.seq):
                del self._table[rid]
            mem = self._memtable.get(rid)
            if mem is not None and self._erased_before(rid, mem.seq):
                del self._memtable[rid]
        rewritten, stale = [], []
        for pos, name in enumerate(self._segments):
            seg = Segment(self.dir / name)
            if not any(e.id in ids and self._erased_before(e.id, e.seq) for e in seg):
                continue
            new = f"seg-{pos:06d}-erase-{int(time.time() * 1000)}-{os.urandom(3).hex()}.aseg"
            writer = SegmentWriter(self.dir / new, self.dim)
            for e in seg:
                if not (e.id in ids and self._erased_before(e.id, e.seq)):
                    writer.add(e.id, e.seq, seg.vector_of(e), e.metadata, e.text, e.deleted)
            writer.finish()
            self._segments[pos] = new
            rewritten.append(new)
            stale.append(name)
        if self._memtable:  # the WAL holds the erased frames: move live frames out, then shred it
            name = f"seg-{len(self._segments):06d}-{int(time.time() * 1000)}-{os.urandom(3).hex()}.aseg"
            writer = SegmentWriter(self.dir / name, self.dim)
            for rec in sorted(self._memtable.values(), key=lambda r: r.id):
                writer.add(rec.id, rec.seq, rec.vector, rec.metadata, rec.text, rec.deleted)
            writer.finish()
            self._segments.append(name)
            self._memtable.clear()
            rewritten.append(name)
        self._write_manifest()
        self.wal.rotate(shred=True, keep_shared=self.spare_shared)
        for name in stale:
            free(self.dir / name, shred_first=True, keep_shared=self.spare_shared)
        found = self._find(needles)
        if not found:
            self._pending, self._cascaded = {}, {}
            self._write_manifest()
        return {
            "segments_rewritten": len(stale),
            "files_written": rewritten,
            "files_shredded": len(stale) + 1,
            "needles_checked": len(needles),
            "verified": not found,
            "residual_files": sorted(found),
        }

    @property
    def erasures_mark(self) -> tuple[int, int]:
        """What the journal held after the last erasure: a file made before another erasure has another one."""
        assert self._journal_mark is not None  # set by recovery
        return self._journal_mark

    def journal(self) -> dict[str, Seq]:
        """Every erasure this store has performed: keyed digest -> sequence of the erasure.

        A final line without its newline is an append torn by a crash and is ignored (recovery
        journals that erasure again from the WAL or the manifest); any other bad line is corruption.
        """
        path = self.dir / JOURNAL
        require_regular(path)
        if not path.exists():
            return {}
        raw = path.read_bytes()
        lines = raw.split(b"\n")
        lines.pop()  # after the last newline: empty, or a torn append
        out: dict[str, Seq] = {}
        for n, line in enumerate(lines):
            parts = line.split()
            if not parts:
                continue
            try:
                d, s = parts[0].decode("ascii"), int(parts[1])
                if len(parts) != 2 or len(d) != 2 * DIGEST_BYTES or s < 0:
                    raise ValueError(line)
                bytes.fromhex(d)
            except (ValueError, IndexError, UnicodeDecodeError) as exc:
                raise CorruptionError(f"{path}: line {n + 1} is damaged") from exc
            out[d] = max(out.get(d, 0), s)
        return out

    def _journal_append(self, entries: dict[str, Seq]) -> None:
        """Append erasures durably, first cutting a torn final line so lines never run together."""
        path = self.dir / JOURNAL
        if path.exists():
            raw = path.read_bytes()
            if raw and not raw.endswith(b"\n"):
                tmp = path.with_name(JOURNAL + ".tmp")
                with open(tmp, "wb", opener=private_opener) as fh:
                    fh.write(raw[: raw.rfind(b"\n") + 1])  # nothing when the only line is torn
                    fh.flush()
                    fsync(fh.fileno())
                os.replace(tmp, path)  # never cut in place: the old file may have other names
                fsync_dir(self.dir)
        with open(path, "ab", opener=private_opener) as fh:
            fh.write("".join(f"{d} {s}\n" for d, s in entries.items()).encode("ascii"))
            fh.flush()
            fsync(fh.fileno())
        self._journal_mark = self._journal_state()

    def ids_erased_by(self, journal: dict[str, Seq]) -> list[str]:
        """Ids held here that an erasure journal (this store's or a newer copy's) has erased.

        Used when restoring a backup: the backup predates erasures the live store performed, and
        they must be applied again before the restored data is served. Digests use this store's
        salt, which a backup shares with the store it was copied from.
        """
        held = set(self._table) | set(self._memtable)
        for name in self._segments:
            held |= {e.id for e in Segment(self.dir / name)}
        return sorted(rid for rid in held if self.digest(rid).hex() in journal)

    def _needles(self, ids: set[str]) -> set[bytes]:
        """The exact byte strings each erased version left on disk (vectors as stored, ids, texts)."""
        out: set[bytes] = set()

        def add(rid: str, vec, text, meta) -> None:
            if vec is not None:
                out.add(np.asarray(vec, dtype=np.float32).tobytes())
            if len(rid) >= MIN_NEEDLE:  # shorter strings occur by chance in unrelated bytes
                out.add(rid.encode("utf-8"))  # as the WAL writes it
                out.add(json.dumps(rid).encode())  # as segments write it
            if text and len(text) >= MIN_NEEDLE:
                out.add(text.encode("utf-8"))
                out.add(json.dumps(text)[1:-1].encode())
            packed = json.dumps(meta or {}, separators=(",", ":"))
            if len(packed) >= 2 * MIN_NEEDLE:
                out.add(packed.encode())

        for name in self._segments:
            seg = Segment(self.dir / name)
            for e in seg:
                if e.id in ids and self._erased_before(e.id, e.seq):
                    add(e.id, seg.vector_of(e), e.text, e.metadata)
        for frame in self.wal.replay():
            if frame.type is FrameType.PUT:
                rid, vec, meta, text = decode_put(frame.payload)
                if rid in ids and self._erased_before(rid, frame.seq):
                    add(rid, vec, text, meta)
        for rec in [*self._table.values(), *self._memtable.values()]:
            if rec.id in ids and self._erased_before(rec.id, rec.seq):
                add(rec.id, rec.vector, rec.text, rec.metadata)
        return out

    def _find(self, needles: set[bytes]) -> set[str]:
        """Files still holding an erased byte string that no live record also contains."""
        live: list[tuple[bytes, ...]] | None = (
            None  # built on the first match: it reads every record
        )
        hits: set[str] = set()
        for f in self.dir.iterdir():
            if not f.is_file():
                continue
            data = f.read_bytes()
            for n in needles:
                if n not in data:
                    continue
                if live is None:
                    live = [
                        (
                            r.id.encode("utf-8"),
                            json.dumps(r.id).encode(),
                            (r.text or "").encode("utf-8"),
                            json.dumps(r.text or "").encode(),
                            json.dumps(r.metadata, separators=(",", ":")).encode(),
                            np.asarray(r.vector, dtype=np.float32).tobytes()
                            if r.vector is not None
                            else b"",
                        )
                        for r in self._table.values()
                        if not r.deleted
                    ]
                if not any(n in field for rec in live for field in rec):
                    hits.add(f.name)
        return hits

    def checkpoint(self, *, fsync: bool = True) -> None:
        self.wal.append(Frame(FrameType.CHECKPOINT, self._seq, b""))
        self.wal.flush(fsync=fsync)
        self._write_manifest()
        self._mutations_since_checkpoint = 0

    def stats(self) -> dict:
        return {
            "pending_erasures": len(self._pending),
            "records": len(self),
            "tombstones": sum(1 for r in self._table.values() if r.deleted),
            "memtable": len(self._memtable),
            "segments": len(self._segments),
            "seq": self._seq,
            "wal_bytes": self.wal.size_bytes,
        }

    def close(self) -> None:
        """Write the manifest and close the log, once. A second call does nothing: by then another Database may hold
        the directory, and this store's manifest (an older segment list) would overwrite that holder's."""
        if self._closed:
            return
        self._closed = True
        try:
            if self.failed:  # memory and the log may differ: record nothing about the log
                self._write_manifest()
            else:
                self.wal.flush()  # first: the manifest must not describe bytes a power cut can still take
                self._write_manifest(seal_log=True)
        finally:
            self.wal.close()

    def __enter__(self) -> LSMStore:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
