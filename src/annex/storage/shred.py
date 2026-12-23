"""Overwrite file contents before the filesystem frees them.

Unlinking or truncating a file returns its blocks to the filesystem with the old bytes still in them.
Zero-filling first removes those bytes on filesystems that overwrite in place (ext4, xfs on ordinary
block devices). It does not reach copies kept by copy-on-write filesystems, snapshots, SSD flash
translation layers or backups; only encryption with destroyed keys reaches those.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_CHUNK = b"\0" * (1 << 20)


def zero_fill(fh, size: int) -> None:
    """Overwrite the first ``size`` bytes of an open binary file with zeros and fsync it."""
    fh.seek(0)
    left = size
    while left > 0:
        n = min(left, len(_CHUNK))
        fh.write(_CHUNK[:n])
        left -= n
    fh.flush()
    os.fsync(fh.fileno())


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
        os.fsync(fd)
    finally:
        os.close(fd)


def shred(path: Path) -> None:
    """Zero-fill, fsync, unlink, and make the unlink durable."""
    try:
        size = path.stat().st_size
    except FileNotFoundError:
        return
    with open(path, "r+b") as fh:
        zero_fill(fh, size)
    path.unlink()
    fsync_dir(path.parent)


def free(path: Path, *, shred_first: bool) -> None:
    """Remove a file, shredding it first when the store is configured to."""
    if shred_first:
        shred(path)
    else:
        path.unlink(missing_ok=True)
