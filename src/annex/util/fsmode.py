"""Owner-only files, and a warning for a database directory that is not (limit L36).

The engine creates its directories 0700 (:data:`annex.config.PRIVATE_DIR`) and its files 0600, whatever the process umask
says: a file is then unreachable to other accounts even if the directory above it is later loosened, copied, or
restored from an archive that drops modes. A file or directory that already exists keeps its mode, and Windows has no
POSIX modes, so there this does nothing.
"""

from __future__ import annotations

import errno
import logging
import os
import stat
from pathlib import Path

from ..config import PRIVATE_FILE
from ..errors import CorruptionError

_NOFOLLOW = getattr(
    os, "O_NOFOLLOW", 0
)  # Windows has no such flag: the link is checked for instead
_NONBLOCK = getattr(
    os, "O_NONBLOCK", 0
)  # so that opening a named pipe returns instead of waiting for a peer
#: Windows reparse tags of a symbolic link and of a junction (``stat`` names them only there)
_LINK_TAGS = (0xA000000C, 0xA0000003)
#: lets a collection (or its data) directory be a link: set by whoever runs the engine, never by a file in the database
LINKED_ENV = "ANNEX_ALLOW_LINKED_COLLECTIONS"


def is_link(path: Path | str) -> bool:
    """A symbolic link or, on Windows, a junction. Other reparse points (cloud placeholders) are ordinary files."""
    try:
        state = os.lstat(path)
    except OSError:
        return False
    if stat.S_ISLNK(state.st_mode):
        return True
    return getattr(state, "st_reparse_tag", 0) in _LINK_TAGS


def require_regular(path: Path | str) -> None:
    """Refuse a file of the database that is a link, a pipe or anything else the engine never creates. A missing file
    passes: whoever reads it decides what that means."""
    try:
        state = os.lstat(path)
    except FileNotFoundError:
        return
    if not stat.S_ISREG(state.st_mode):
        raise CorruptionError(
            f"{path} is not a regular file: the engine does not read or write through it"
        )


def require_own_directory(path: Path) -> None:
    """Refuse a collection directory that is a link: through one, a database received from someone else could read,
    rewrite and erase another database, past that database's lock."""
    if is_link(path) and os.environ.get(LINKED_ENV) != "1":
        raise CorruptionError(
            f"{path} is a link to {os.path.realpath(path)}: set {LINKED_ENV}=1 if you made that link yourself"
        )


def private_opener(path: str, flags: int) -> int:
    """An ``opener`` for :func:`open`: a file it creates is mode 0600 (the umask can only take bits away).

    It never writes through a link or into anything but a regular file, and a truncating open of a name that shares
    its file (a hard link) gets a file of its own. The engine creates no such thing, so one inside a database directory
    came from whoever prepared it, and writing through it would change a file of their choosing."""
    if flags & os.O_TRUNC:
        try:
            state = os.lstat(path)
        except FileNotFoundError:
            pass
        else:
            if not stat.S_ISREG(state.st_mode) or state.st_nlink > 1:
                os.unlink(path)  # only the name goes; what it pointed at is left alone
    if not _NOFOLLOW and is_link(path):
        raise CorruptionError(f"{path} is a link: the engine does not write through links")
    try:
        fd = os.open(path, flags | _NOFOLLOW | _NONBLOCK, PRIVATE_FILE)
    except OSError as exc:
        if exc.errno not in (errno.ELOOP, errno.ENXIO):
            raise
        raise CorruptionError(
            f"{path} is a link or a pipe: the engine does not write to it"
        ) from exc
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise CorruptionError(f"{path} is not a regular file")
    return fd


def check_plain_tree(directory: Path) -> None:
    """Refuse a saved index that holds anything but directories and regular files. Copying a link would copy what it
    points at into the copy, and from there into whatever the caller saves and shares."""
    for root, dirs, files in os.walk(directory, followlinks=False):
        for name in dirs + files:
            path = os.path.join(root, name)
            mode = os.lstat(path).st_mode
            if is_link(path) or not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
                raise RuntimeError(
                    f"{path} is not a regular file or directory: refusing to copy this index"
                )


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
