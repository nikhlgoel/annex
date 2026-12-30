"""Overwrite file contents before the filesystem frees them.

Unlinking or truncating a file returns its blocks to the filesystem with the old bytes still in them.
Zero-filling first removes those bytes on filesystems that overwrite in place (ext4, xfs on ordinary
block devices). It does not reach copies kept by copy-on-write filesystems, snapshots, SSD flash
translation layers or backups; only encryption with destroyed keys reaches those.
"""

from __future__ import annotations

import errno
import os
import stat
import sys
from pathlib import Path

from ..util.fsmode import private_opener
from .durable import fsync

_CHUNK = b"\0" * (1 << 20)


def zero_fill(fh, size: int) -> None:
    """Overwrite the first ``size`` bytes of an open binary file with zeros and fsync it."""
    for start, end in _data_ranges(fh.fileno(), size):
        fh.seek(start)
        while start < end:
            n = min(end - start, len(_CHUNK))
            fh.write(_CHUNK[:n])
            start += n
    fh.flush()
    fsync(fh.fileno())


def _data_ranges(fd: int, size: int) -> list[tuple[int, int]]:
    """The parts of the first ``size`` bytes that hold data. A hole holds none, and filling one would let a small file
    that claims to be huge fill the disk."""
    if not hasattr(os, "SEEK_DATA"):
        return [(0, size)]
    out, at = [], 0
    while at < size:
        try:
            start = os.lseek(fd, at, os.SEEK_DATA)
            at = os.lseek(fd, start, os.SEEK_HOLE)
        except OSError as exc:
            if exc.errno == errno.ENXIO:  # nothing but a hole from here on
                break
            return [(0, size)]
        out.append((start, min(at, size)))
    os.lseek(fd, 0, os.SEEK_SET)
    return out


def fsync_dir(directory: Path) -> None:
    """Make a rename, creation or unlink in ``directory`` durable.

    Windows does not let a program open a directory for ``fsync`` (it raises ``PermissionError``). NTFS journals its
    metadata, so a completed rename survives a crash without it; the cost is that the ordering guarantee is the
    filesystem's, not ours, which ``docs/STORAGE.md`` states.
    """
    if sys.platform == "win32":
        return
    fd = os.open(directory, os.O_RDONLY)
    try:
        fsync(fd)
    finally:
        os.close(fd)


def shred(path: Path, *, keep_shared: bool = False) -> None:
    """Zero-fill, fsync, unlink, and make the unlink durable. A symbolic link is removed, never followed: what it
    points at is not this engine's to destroy.

    With ``keep_shared`` a file that still has another name (a hard-link backup) only loses this one: it is not being
    freed, so zeroing it would destroy the copy and reclaim nothing. Erasure leaves it False."""
    try:
        state = path.lstat()
    except FileNotFoundError:
        return
    if stat.S_ISREG(state.st_mode) and not (keep_shared and state.st_nlink > 1):
        try:
            _zero(path, state.st_size)
        except PermissionError:
            try:
                os.chmod(
                    path, stat.S_IMODE(state.st_mode) | stat.S_IWUSR
                )  # a restored backup is often read-only
                _zero(path, state.st_size)
            except PermissionError:
                if not keep_shared:
                    raise  # an erasure must not report bytes destroyed that are still there
    path.unlink()
    fsync_dir(path.parent)


def _zero(path: Path, size: int) -> None:
    with open(path, "r+b", opener=private_opener) as fh:
        zero_fill(fh, size)


def free(path: Path, *, shred_first: bool, keep_shared: bool = False) -> None:
    """Remove a file, shredding it first when the store is configured to."""
    if shred_first:
        shred(path, keep_shared=keep_shared)
    else:
        path.unlink(missing_ok=True)
