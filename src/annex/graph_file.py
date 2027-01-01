"""The saved graph of a collection: ``data/graph.agrf``, which an open loads instead of building the graph again (L72).

The file is a cache. It holds the links of the graph and, for each row that was live when it was written, the sequence
number of its record and a keyed digest of its vector; never a vector, an id or a text. An open builds the graph from
the store, as if there were no file, unless all of this holds:

* it was written by this engine for this user: its header carries a code keyed by a secret kept outside every database
  (:func:`graph_key`). A graph decides which rows an approximate search finds, and one that hides a row looks like any
  other, so the file of a database received from someone else is never used. Moved to another machine, a database
  builds its graph once. The header says how long the rest is and what it hashes to, so nothing is read on the word of
  a file that is not authentic;
* the parameters are the collection's, and no erasure was recorded since;
* every live row of the file whose record is still there has the vector it had, and every record that is not in the
  file is newer than those.

Rows whose record is gone leave the graph as it is loaded, and newer records are inserted after it, so an open costs what
changed. When the rows that left since the graph was last built reach half of those that stay, it is built again.

The graph loaded is the one the process had when it saved, not the one a build from the store would give: links have
always depended on how a graph came to be (ADR 0010). Scores do not, and nor does an exact or a certified answer.

An erasure destroys the file with the other files that held the row (:meth:`annex.storage.lsm.LSMStore._purge`), and the
graph it leaves, linked again around the erased row, is not saved: the next open builds one that never knew the row.
"""

from __future__ import annotations

import contextlib
import functools
import json
import logging
import os
import stat
import struct
import sys
from collections.abc import Iterable
from dataclasses import asdict
from hashlib import blake2b
from hmac import compare_digest
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

import numpy as np

from .config import CollectionConfig
from .errors import AnnexError, CorruptionError
from .index import HNSWIndex, build_index
from .index.hnsw_native import NativeHNSWIndex
from .index.saved import NONE, SavedGraph
from .mvcc import Version
from .signing import load_or_create
from .storage.durable import fsync
from .storage.lsm import GRAPH
from .storage.shred import free, fsync_dir
from .types import IndexKind
from .util.fsmode import private_opener

if TYPE_CHECKING:
    from .storage import LSMStore

_log = logging.getLogger("annex.graph")

#: where the secret is, if not in the user's state directory; ``0``: neither save graphs nor use saved ones
KEY_ENV = "ANNEX_GRAPH_KEY"
#: a smaller graph is built faster than its file is made durable
MIN_ROWS = 1000
_MAGIC = b"ANNEXGR1"
_CODE_BYTES = 32
_MAX_HEAD = 1 << 16
_COLUMNS = (
    ("seq", "<i8"),
    ("mark", "<u8"),
    ("carrier", "<u4"),
    ("level", "<i4"),
    ("parent", "<u4"),
    ("degree", "<u4"),
    ("links", "<u4"),
)


def _key_path() -> Path:
    given = os.environ.get(KEY_ENV)
    if given:
        return Path(given)
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local"
    else:
        base = os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state"
    return Path(base) / "annex" / "graph.key"


def _is_blank(path: Path) -> bool:
    """A key file whose bytes a power cut lost: empty, or zeros up to its length."""
    try:
        state = path.lstat()
    except OSError:
        return False
    regular = stat.S_ISREG(state.st_mode) and state.st_size <= 2 * _CODE_BYTES + 1
    return regular and not path.read_bytes().strip(b"\0")


def _need(ok: object, what: str) -> None:
    if not ok:
        raise ValueError(what)


def graph_key(database: Path) -> bytes | None:
    """The secret saved graphs are authenticated with, made at the first use; ``None``: graphs are not saved.

    One that lies in the database it is to vouch for would arrive with a hostile one, so it is not used. A blank file is
    replaced; one that holds something else is not ours to overwrite."""
    if os.environ.get(KEY_ENV) == "0":
        return None
    try:
        path = _key_path()
        if database.resolve() in path.resolve().parents:
            _log.warning("%s is inside the database: graphs are not saved", path)
            return None
        if _is_blank(path):
            path.unlink()  # if two processes do this at once, one keeps a key that is gone: that costs it a build
        return load_or_create(path)._seed  # noqa: SLF001 - same package
    except (OSError, RuntimeError, AnnexError) as exc:  # RuntimeError: no home directory
        _log.warning(
            "graphs are not saved, so every open builds them again: %s (%s=0 if that is meant)",
            exc,
            KEY_ENV,
        )
        return None


class GraphFile:
    """Saves and loads the graph of one collection. Callers hold the collection's lock."""

    def __init__(self, store: LSMStore, config: CollectionConfig) -> None:
        self._store = store
        self._config = config
        self._stopped = False
        self._restart()

    def _restart(self) -> None:
        self._rows = 0  # keys the file covers, as they are numbered now
        self._tried = 0  # keys there were at the last save, whether it worked or not
        self._behind = False  # rows left the graph when it was loaded; the file still has them
        self._removed = 0  # rows that left the graph since it was last built
        self._marks = np.empty(0, dtype=np.uint64)

    def stop(self) -> None:
        """Save this graph no more: it was linked again around erased rows, or is about to be thrown away."""
        self._stopped = True

    def rebuilt(self) -> None:
        """The collection has a new graph, with keys of its own."""
        self._stopped = False
        self._restart()

    @functools.cached_property
    def _key(self) -> bytes | None:  # asked for when there is a graph worth a file, and not before
        return graph_key(self._store.dir.resolve().parents[1])

    @property
    def path(self) -> Path:
        return self._store.dir / GRAPH

    def discard(self) -> None:
        if self.path.is_file() or self.path.is_symlink():
            self._free(self.path)

    def _free(self, path: Path) -> None:
        free(path, shred_first=self._config.storage.shred_freed, keep_shared=True)

    # ------------------------------------------------------------------
    def _worn(self, removed: int, live: int) -> bool:
        return 2 * removed > live

    def _params(self) -> dict[str, Any]:
        hnsw = asdict(self._config.hnsw)
        del hnsw["ef_search"]  # a search's, not the graph's
        return {"dim": self._config.dim, "metric": self._config.metric.value, **hnsw}

    def _marks_of(self, seqs: np.ndarray, vectors: np.ndarray) -> np.ndarray:
        """A digest of each row and its sequence number: a number can be given twice, after a crash lost the first."""
        assert self._key is not None
        if not len(seqs):
            return np.empty(0, dtype=np.uint64)
        data, width = memoryview(np.ascontiguousarray(vectors)).cast("B"), vectors.shape[1] * 4
        digests = b"".join(
            blake2b(
                data[i * width : (i + 1) * width],
                digest_size=8,
                key=self._key,
                salt=seq.to_bytes(8, "little"),
                person=b"annex graph row",
            ).digest()
            for i, seq in enumerate(seqs.tolist())
        )
        return np.frombuffer(digests, dtype="<u8")

    def _code(self, head: bytes) -> bytes:
        assert self._key is not None
        person = b"annex graph file"
        return blake2b(head, digest_size=_CODE_BYTES, key=self._key, person=person).digest()

    # ------------------------------------------------------------------
    def save(
        self, index: Any, versions: Iterable[Version], live: int, *, closing: bool = False
    ) -> None:
        """Write the graph if enough changed since the last time: a quarter more rows, or, when ``closing``, any. A failure
        is logged and leaves no file, or the one there was: the rows are in the store. It counts as a time, or what keeps
        failing would be tried again by every write."""
        if self._stopped or self._config.index is not IndexKind.HNSW:
            return
        rows = index.space.count
        due = rows > self._rows or self._behind
        if not closing:
            due = rows - self._tried >= max(MIN_ROWS, self._tried // 4)
        if not due or rows < MIN_ROWS or self._key is None:
            return
        self._tried = rows
        try:
            if self._worn(self._removed + rows - live, live):
                self.discard()  # the next open would not use it
            else:
                self._write(index, versions, rows)
            self._rows, self._behind = rows, False
        except Exception as exc:  # noqa: BLE001 - it is a cache: the write or the close it follows is complete
            _log.warning("the graph of %r was not saved: %s", self._config.name, exc)

    def _write(self, index: Any, versions: Iterable[Version], rows: int) -> None:
        seqs = np.zeros(rows, dtype=np.int64)  # 0: the record is replaced or deleted
        for ver in versions:
            if ver.is_live:
                seqs[ver.key] = ver.born
        saved: SavedGraph = index.dump()
        live = seqs > 0
        if np.any(saved.carrier[live] == NONE):
            raise CorruptionError("a row is not in it")
        have = len(self._marks)
        fresh = np.zeros(rows - have, dtype=np.uint64)
        fresh[live[have:]] = self._marks_of(
            seqs[have:][live[have:]], index.space.data[have:rows][live[have:]]
        )
        self._marks = np.concatenate([self._marks, fresh])

        columns = {
            "seq": seqs,
            "mark": np.where(live, self._marks, np.uint64(0)),
            **{name: getattr(saved, name) for name, _ in _COLUMNS[2:]},
        }
        body = b"".join(columns[name].astype(kind).tobytes() for name, kind in _COLUMNS)
        about = json.dumps(
            {
                "params": self._params(),
                "entry": saved.entry,
                "erasures": self._store.erasures_mark,
                "removed": self._removed,
                "lengths": [len(columns[name]) for name, _ in _COLUMNS],
                "digest": blake2b(body).hexdigest(),
            }
        ).encode()
        head = _MAGIC + struct.pack("<I", len(about)) + about
        tmp = self.path.with_suffix(".agrf.tmp")
        try:
            with open(tmp, "wb", opener=private_opener) as fh:
                fh.write(head + self._code(head))
                fh.write(body)
                fh.flush()
                fsync(fh.fileno())
            self.discard()  # first, so that its blocks are zeroed; a crash here costs a build
            os.replace(tmp, self.path)
        except BaseException:  # the space it takes may be what the next write needs
            with contextlib.suppress(OSError):
                self._free(tmp)
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)
            raise
        fsync_dir(self.path.parent)

    # ------------------------------------------------------------------
    def load(self, seqs: np.ndarray, vectors: np.ndarray) -> tuple[Any, int] | None:
        """An index holding the first rows of the store under the keys 0, 1, 2, ..., and their number; ``None`` if the graph
        has to be built. ``seqs`` and ``vectors`` are those of every live record, by sequence number."""
        try:
            fh = open(self.path, "rb", opener=private_opener)  # noqa: SIM115 - closed below
        except FileNotFoundError:
            return None
        except (OSError, CorruptionError) as exc:
            _log.warning("the saved graph of %r is not used: %s", self._config.name, exc)
            return None
        try:
            with fh:
                head, body = self._read(fh)
            return self._restore(head, body, seqs, vectors)
        except Exception as exc:  # noqa: BLE001 - it is a cache: whatever is wrong with it, the rows are in the store
            _log.info("the saved graph of %r is not used: %s", self._config.name, exc)
            self._restart()
            try:
                self.discard()
            except OSError as failed:
                _log.warning("%s could not be removed: %s", self.path, failed)
            return None

    def _read(self, fh: IO[bytes]) -> tuple[dict[str, Any], bytes]:
        _need(self._key is not None, "graphs are not saved here")
        start = fh.read(len(_MAGIC) + 4)
        _need(start.startswith(_MAGIC) and len(start) == len(_MAGIC) + 4, "it has another format")
        (size,) = struct.unpack_from("<I", start, len(_MAGIC))
        _need(size <= _MAX_HEAD, "it has another format")
        about, code = fh.read(size), fh.read(_CODE_BYTES)
        _need(
            compare_digest(self._code(start + about), code), "it was damaged, or not written here"
        )
        head = json.loads(about)
        widths = (np.dtype(kind).itemsize for _, kind in _COLUMNS)
        length = sum(n * width for n, width in zip(head["lengths"], widths, strict=True))
        _need(os.fstat(fh.fileno()).st_size == fh.tell() + length, "it has a wrong length")
        body = fh.read(length)
        _need(blake2b(body).hexdigest() == head["digest"], "it was damaged")
        return head, body

    def _restore(
        self, head: dict[str, Any], body: bytes, seqs: np.ndarray, vectors: np.ndarray
    ) -> tuple[Any, int]:
        _need(head["params"] == self._params(), "the collection has other parameters")
        _need(head["erasures"] == list(self._store.erasures_mark), "rows were erased since")
        at = 0
        column = {}
        for (name, kind), length in zip(_COLUMNS, head["lengths"], strict=True):
            # copied: the kernel takes aligned arrays, and the bytes start anywhere
            column[name] = np.frombuffer(body, kind, length, at).astype(kind[1:])
            at += column[name].nbytes

        was, n = column.pop("seq"), len(seqs)
        _need(np.all(np.diff(seqs) > 0), "two records have one sequence number")
        _need(np.all(np.diff(was[was > 0]) > 0), "its rows are out of order")
        stay = (was > 0) & (seqs[np.minimum(np.searchsorted(seqs, was), n - 1)] == was)
        kept = int(stay.sum())
        _need(kept and np.array_equal(seqs[:kept], was[stay]), "it lacks a record")
        removed = head["removed"] + len(was) - kept
        _need(not self._worn(removed, kept), "too many rows left it")
        marks = self._marks_of(seqs[:kept], vectors[:kept])
        _need(np.array_equal(marks, column.pop("mark")[stay]), "a vector is another one")

        index = build_index(self._config, capacity=max(1024, 2 * n))
        assert isinstance(index, HNSWIndex | NativeHNSWIndex)
        index.load(SavedGraph(**column, entry=head["entry"]), ~stay, vectors[:kept])
        self._rows = self._tried = kept
        self._behind, self._removed = kept < len(was), removed
        self._marks = marks
        return index, kept
