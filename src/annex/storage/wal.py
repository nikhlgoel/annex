"""Append-only write-ahead log with crash-safe recovery."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

from ..errors import CorruptionError
from .codec import MAGIC, Frame, decode_frame, encode_frame
from .shred import zero_fill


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
        self._fh = open(self.path, "ab+")  # noqa: SIM115 - lifetime owned by this object
        self._bytes_written = self.path.stat().st_size

    # ------------------------------------------------------------------
    @property
    def size_bytes(self) -> int:
        return self._bytes_written

    def append(self, frame: Frame) -> int:
        """Append one frame; returns the byte offset it was written at."""
        blob = encode_frame(frame)
        offset = self._bytes_written
        self._fh.write(blob)
        self._fh.flush()
        if self.sync:
            os.fsync(self._fh.fileno())
        self._bytes_written += len(blob)
        return offset

    def flush(self, *, fsync: bool = True) -> None:
        self._fh.flush()
        if fsync:
            os.fsync(self._fh.fileno())

    def replay(self, *, truncate_corrupt: bool = True) -> Iterator[Frame]:
        """Yield every intact frame, truncating a torn tail if present."""
        data = self.path.read_bytes()
        offset = 0
        while offset < len(data):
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

    def _truncate(self, offset: int) -> None:
        self._fh.close()
        with open(self.path, "r+b") as fh:
            fh.truncate(offset)
            fh.flush()
            os.fsync(fh.fileno())
        self._fh = open(self.path, "ab+")  # noqa: SIM115
        self._bytes_written = offset

    def rotate(self, *, shred: bool = False) -> None:
        """Discard the log (called after a successful memtable flush).

        With ``shred`` the old frames are overwritten with zeros before the file is truncated, so
        the blocks the filesystem gets back no longer hold them.
        """
        self._fh.close()
        if shred:
            with open(self.path, "r+b") as fh:
                zero_fill(fh, self.path.stat().st_size)
        with open(self.path, "wb") as fh:
            fh.flush()
            os.fsync(fh.fileno())
        self._fh = open(self.path, "ab+")  # noqa: SIM115
        self._bytes_written = 0

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.flush()
            if self.sync:
                os.fsync(self._fh.fileno())
            self._fh.close()

    def __enter__(self) -> WriteAheadLog:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _next_intact_frame(data: bytes, start: int) -> int | None:
    """Offset of the first frame after ``start`` that decodes with a valid CRC, if any."""
    pos = data.find(MAGIC, start)
    while pos >= 0:
        try:
            decode_frame(data, pos)
            return pos
        except CorruptionError:
            pos = data.find(MAGIC, pos + 1)
    return None
