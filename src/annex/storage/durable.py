"""The one ``fsync`` the engine uses.

On macOS ``fsync`` returns when the drive has the data, which may still be only in the drive's volatile cache, and
the drive may write it out in another order. ``fcntl(F_FULLFSYNC)`` flushes that cache (``man 2 fsync`` on macOS).
It costs milliseconds where ``fsync`` costs microseconds. Elsewhere ``fsync`` is the whole job.
"""

from __future__ import annotations

import errno
import os
import sys

if sys.platform != "win32":
    import fcntl

F_FULLFSYNC: int | None = getattr(fcntl, "F_FULLFSYNC", None) if sys.platform == "darwin" else None

#: what a filesystem without the full flush (a network or foreign volume) answers; ``fsync`` is then all there is
_UNSUPPORTED = frozenset({errno.ENOTSUP, errno.EOPNOTSUPP, errno.EINVAL, errno.ENOTTY})


def fsync(fd: int) -> None:
    """Make what was written to ``fd``, a file or a directory, survive a power cut."""
    os.fsync(fd)
    if F_FULLFSYNC is None:
        return
    try:
        fcntl.fcntl(fd, F_FULLFSYNC)
    except OSError as exc:
        if exc.errno not in _UNSUPPORTED:
            raise
