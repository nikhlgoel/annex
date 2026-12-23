"""Owner-only files, and a warning for a database directory that is not (limit L36).

The engine creates its directories 0700 (:data:`annex.config.PRIVATE_DIR`) and its files 0600, whatever the process umask
says: a file is then unreachable to other accounts even if the directory above it is later loosened, copied, or
restored from an archive that drops modes. A file or directory that already exists keeps its mode, and Windows has no
POSIX modes, so there this does nothing.
"""

from __future__ import annotations

import logging
import os
import stat
from pathlib import Path

from ..config import PRIVATE_FILE


def private_opener(path: str, flags: int) -> int:
    """An ``opener`` for :func:`open`: a file it creates is mode 0600 (the umask can only take bits away)."""
    return os.open(path, flags, PRIVATE_FILE)


def warn_if_shared(path: Path, log: logging.Logger) -> None:
    """Say so once if ``path`` (a database directory) is open to group or others: its records are plaintext, and
    authority mode confines callers of the library, not other accounts on the machine. Never changes the mode: the
    directory may be shared on purpose (a container volume mapped to another user, a group-owned store)."""
    if os.name == "nt":
        return
    try:
        mode = stat.S_IMODE(path.stat().st_mode)
    except OSError:
        return
    if mode & 0o077:
        log.warning(
            "database directory %s is accessible to group or others (mode %s); its records are plaintext. "
            "Restrict it with: chmod 700 %s",
            path,
            oct(mode),
            path,
        )
