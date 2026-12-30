"""JSON control files (the manifest, a collection's config) that detect their own corruption.

A file is written atomically (temp file, fsync, rename, directory fsync) as one header line,
``annex-crc32 <hex>``, followed by the JSON whose bytes it checks. Reading verifies it, and turns
every kind of damage (bad bytes, bad JSON, a wrong checksum) into :class:`CorruptionError`.
Files written before checksums existed are bare JSON (they start with ``{``) and are accepted as
they are; they gain a checksum the next time they are written. The checksum sits outside the
JSON so that no damage to the document can make a sealed file pass for a legacy one.
"""

from __future__ import annotations

import json
import os
import zlib
from pathlib import Path
from typing import Any

from ..errors import CorruptionError
from ..util.fsmode import private_opener, require_regular
from .durable import fsync
from .shred import fsync_dir

PREFIX = b"annex-crc32 "


def write_sealed(path: Path, payload: dict[str, Any]) -> None:
    body = json.dumps(payload, indent=2).encode("utf-8")
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb", opener=private_opener) as fh:
        fh.write(PREFIX + b"%08x\n" % (zlib.crc32(body) & 0xFFFFFFFF) + body)
        fh.flush()
        fsync(fh.fileno())
    os.replace(tmp, path)
    fsync_dir(path.parent)


def read_sealed(path: Path) -> tuple[dict[str, Any], bool]:
    """Return ``(payload, sealed)``; ``sealed`` is False for a legacy file without a checksum."""
    require_regular(path)
    raw = path.read_bytes()
    sealed = raw.startswith(PREFIX)
    if sealed:
        head, _, body = raw.partition(b"\n")
        digest = head[len(PREFIX) :]
        expected = b"%08x" % (zlib.crc32(body) & 0xFFFFFFFF)
        if digest != expected:
            raise CorruptionError(f"{path} fails its checksum")
    elif raw.lstrip()[:1] == b"{":
        body = raw
    else:
        raise CorruptionError(f"{path} is neither a sealed nor a legacy control file")
    try:
        doc = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise CorruptionError(f"unreadable {path.name} at {path}") from exc
    if not isinstance(doc, dict):
        raise CorruptionError(f"{path} does not hold a JSON object")
    return doc, sealed
