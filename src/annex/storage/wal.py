"""Append-only write-ahead log with crash-safe recovery."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

from ..errors import CorruptionError
from ..util.fsmode import private_opener
from . import durable
from .codec import HEADER_SIZE, MAGIC, Frame, decode_frame, encode_frame
from .shred import fsync_dir
from .shred import shred as shred_file


class WriteAheadLog:
    """A single WAL file.

    The log is opened in append mode and never rewritten in place.  On
    :meth:`replay` we stop at the first frame that fails its CRC and *truncate*
    the file there: a frame that was only partially written before a crash was,
    by definition, never acknowledged to the caller.
    """

    def __init__(self, path: str | os.PathLike[str], *, sync: bool = False) -> None:
        self.path = Path(path)
        self.sync = sync
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = _open_log(self.path)
        self._bytes_written = self.path.stat().st_size
        #: set when a failed append could not be cut back out of the file: what is on disk is then
        #: unknown, and nothing more may be appended until the log is reopened and replayed
        self.failed: str | None = None

    # ------------------------------------------------------------------
    @property
    def size_bytes(self) -> int:
        return self._bytes_written

    def append(self, frame: Frame) -> int:
        """Append one frame; returns the byte offset it was written at."""
        return self.append_many([frame])

    def append_many(self, frames: list[Frame], *, fsync: bool = False) -> int:
        """Append frames as one unit: all of them reach the file, or none do.

        A write that fails part-way (a full disk, a file-size limit, a failed fsync) is cut back
        out of the file before the error is raised, so a write reported as failed is never found
        by a later replay. The file is unbuffered: a buffered writer keeps the bytes it could not
        write and writes them on a later flush or at close, which made a failed write durable.
        Returns the byte offset the first frame was written at.
        """
        if self.failed:
            raise CorruptionError(self.failed)
        blob = b"".join(encode_frame(f) for f in frames)
        offset = self._bytes_written
        try:
            view = memoryview(blob)
            while view:
                n = self._fh.write(view)
                if not n:
                    raise OSError(f"{self.path}: the log accepted no bytes")
                view = view[n:]
            if fsync or self.sync:
                durable.fsync(self._fh.fileno())
        except BaseException as exc:
            self._cut_back(offset, exc)
            raise
        self._bytes_written += len(blob)
        return offset

    def withdraw(self, offset: int) -> None:
        """Remove every frame appended since ``offset`` (an earlier :attr:`size_bytes`)."""
        if (
            offset < os.fstat(self._fh.fileno()).st_size
        ):  # an interrupt can strike before the counter moves
            self._cut_back(offset, RuntimeError("the write was withdrawn"))
            if not self.failed:
                self._bytes_written = offset

    def _cut_back(self, offset: int, cause: BaseException) -> None:
        """Remove whatever part of a failed append reached the file."""
        try:
            self._truncate(offset)
        except (OSError, ValueError) as exc:
            self.failed = (
                f"{self.path}: an append failed ({cause!r}) and could not be removed from the log "
                f"({exc!r}); reopen to replay what is on disk"
            )

    def flush(self, *, fsync: bool = True) -> None:
        self._fh.flush()
        if fsync:
            durable.fsync(self._fh.fileno())

    def replay(self, *, truncate_corrupt: bool = True) -> Iterator[Frame]:
        """Yield every intact frame, truncating a torn tail if present."""
        data = self.path.read_bytes()
        offset = 0
        while offset < len(data):
            self.frame_start = (
                offset  # of the frame yielded below: a caller may :meth:`cut` the log there
            )
            try:
                frame, offset = decode_frame(data, offset)
            except CorruptionError as exc:
                if not truncate_corrupt:
                    raise
                later = _next_intact_frame(data, offset + 1)
                if later is not None:
                    # not a torn tail: intact, acknowledged frames follow the damage. Truncating
                    # here would delete them for good, so refuse and leave the file untouched.
                    raise CorruptionError(
                        f"{self.path}: frame at byte {offset} is damaged ({exc}) but an intact "
                        f"frame follows at byte {later}; the log was left as it is"
                    ) from exc
                self._truncate(offset)
                return
            yield frame

    def cut(self, offset: int) -> None:
        """Drop everything from ``offset``. Needs no new space, so it works on a full disk."""
        self._truncate(offset)

    def _truncate(self, offset: int) -> None:
        """Cut the log to ``offset`` and zero what is cut: a plain truncate hands the filesystem blocks that still hold
        records. A copy of the kept frames takes the log's place and the old file is shredded. The old file keeps its
        bytes until the copy has its name, so a crash at any point leaves a log that replays."""
        self._fh.close()
        try:
            tmp = self.path.with_name(self.path.name + ".tmp")
            aside = self.path.with_name(self.path.name + ".shred.tmp")
            try:
                with open(self.path, "rb") as fh:
                    kept = fh.read(offset)
                with open(tmp, "wb", opener=private_opener) as fh:
                    fh.write(kept)
                    fh.flush()
                    durable.fsync(fh.fileno())
                aside.unlink(missing_ok=True)
                os.link(self.path, aside)
                os.replace(tmp, self.path)
                fsync_dir(self.path.parent)
            except (
                OSError
            ):  # a full disk, or a filesystem without hard links: cutting matters more than zeroing
                tmp.unlink(missing_ok=True)
                aside.unlink(missing_ok=True)
                if os.stat(self.path).st_nlink > 1:
                    raise CorruptionError(
                        f"{self.path} has another name (a hard link) and cannot be replaced by a copy: not cut in place"
                    ) from None
                with open(self.path, "r+b", opener=private_opener) as fh:
                    fh.truncate(offset)
                    fh.flush()
                    durable.fsync(fh.fileno())
            else:
                shred_file(aside, keep_shared=True)  # a backup that shares the log keeps its copy
        finally:
            self._fh = _open_log(self.path)
        self._bytes_written = offset

    def rotate(self, *, shred: bool = False, keep_shared: bool = False) -> None:
        """Discard the log (called after a successful memtable flush).

        With ``shred`` the old frames are overwritten with zeros before the file is freed, so the
        blocks the filesystem gets back no longer hold them. The old log is first moved aside
        under a name recovery shreds as an orphan, and an empty log takes its place: zero-filling
        the live log in place left, after a crash part-way, a log whose head was zeros and whose
        tail held intact frames, which recovery must refuse to open.
        """
        self._fh.close()
        if shred:
            aside = self.path.with_name(self.path.name + ".shred.tmp")
            os.replace(self.path, aside)
            _create_empty(self.path, new_entry=True)
            shred_file(aside, keep_shared=keep_shared)
        else:
            _create_empty(self.path)
        self._fh = _open_log(self.path)
        self._bytes_written = 0
        self.failed = None

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.flush()
            if self.sync:
                durable.fsync(self._fh.fileno())
            self._fh.close()

    def reopen(self, path: str | os.PathLike[str]) -> None:
        """Open the log again after :meth:`close`, as ``path``: the same file, its directory renamed."""
        self.path = Path(path)
        self._fh = _open_log(self.path)
        self._bytes_written = self.path.stat().st_size

    def __enter__(self) -> WriteAheadLog:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _open_log(path: Path):
    """The log's append handle: unbuffered, so a failed write leaves no bytes behind to retry."""
    return open(path, "ab+", buffering=0, opener=private_opener)  # noqa: SIM115 - lifetime owned by the log


def _create_empty(path: Path, *, new_entry: bool = False) -> None:
    """Make ``path`` an empty file, durably; ``new_entry``: its directory entry is new, sync that too."""
    with open(path, "wb", opener=private_opener) as fh:
        fh.flush()
        durable.fsync(fh.fileno())
    if new_entry and os.name != "nt":  # Windows cannot open a directory to sync it
        fsync_dir(path.parent)


def _next_intact_frame(data: bytes, start: int) -> int | None:
    """Offset of the first frame after ``start`` that decodes with a valid CRC, if any."""
    pos = data.find(MAGIC, start)
    budget = 4 * len(data) + (1 << 24)
    while pos >= 0:
        if pos + HEADER_SIZE <= len(
            data
        ):  # what checksumming this candidate would cost: its claimed length
            budget -= min(
                int.from_bytes(data[pos + HEADER_SIZE - 8 : pos + HEADER_SIZE - 4], "little"),
                len(data) - pos,
            )
        if budget < 0:
            raise CorruptionError(
                "the log is damaged in too many places to search; it was left as it is"
            )
        try:
            decode_frame(data, pos)
            return pos
        except CorruptionError:
            pos = data.find(MAGIC, pos + 1)
    return None
