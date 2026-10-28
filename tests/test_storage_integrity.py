"""Damaged files must be refused with CorruptionError, never served or crash (round 8).

Before: a bit flip in a segment's records or in a JSON control file was served silently; a damaged
WAL frame in the middle of the log made recovery truncate the file there, deleting every
acknowledged write after it; malformed bytes raised struct.error, TypeError, UnicodeDecodeError.
"""

from __future__ import annotations

import json
import struct
import zlib

import numpy as np
import pytest

from annex import Database
from annex.errors import CorruptionError


def _store(tmp_path, *, flush_at=None, n=20):
    db = Database(tmp_path / "db")
    coll = db.create_collection("c", dim=4, index="flat", metric="l2")
    for i in range(n):
        coll.upsert(
            f"d{i}", np.full(4, float(i), dtype=np.float32), {"i": i, "tag": "x"}, text=f"t{i}"
        )
        if flush_at is not None and i == flush_at:
            coll.flush()
    db.close()
    return tmp_path / "db" / "c"


def _open(root):
    db = Database(root.parent)
    try:
        coll = db.open_collection("c")
        return {d: coll.get(d) for d in (f"d{i}" for i in range(20))}
    finally:
        db.close()


def _flip(path, at):
    data = bytearray(path.read_bytes())
    data[at] ^= 0x04
    path.write_bytes(bytes(data))


def test_a_damaged_frame_mid_log_is_refused_and_the_log_kept(tmp_path):
    root = _store(tmp_path)
    wal = root / "data" / "wal.log"
    size = wal.stat().st_size
    _flip(wal, size // 3)
    before = wal.read_bytes()
    with pytest.raises(CorruptionError, match="intact frame follows"):
        _open(root)
    assert wal.read_bytes() == before  # nothing after the damage was deleted


def test_a_torn_tail_is_still_truncated(tmp_path):
    root = _store(tmp_path)
    wal = root / "data" / "wal.log"
    wal.write_bytes(wal.read_bytes()[:-7])  # a crash mid-write of the last frame
    docs = _open(root)
    assert docs["d18"] is not None and docs["d19"] is None


@pytest.mark.parametrize("where", ["header", "middle", "records"])
def test_segment_damage_is_refused(tmp_path, where):
    root = _store(tmp_path, flush_at=19)
    seg = next((root / "data").glob("*.aseg"))
    size = seg.stat().st_size
    _flip(seg, {"header": 20, "middle": size // 2, "records": size - 30}[where])
    with pytest.raises(CorruptionError):
        _open(root)


@pytest.mark.parametrize("name", ["collection.json", "data/MANIFEST.json"])
def test_control_file_damage_is_refused(tmp_path, name):
    root = _store(tmp_path, flush_at=9)
    path = root / name
    text = path.read_bytes()
    for at in range(0, len(text), max(1, len(text) // 25)):
        _flip(path, at)
        with pytest.raises(CorruptionError):
            _open(root)
        _flip(path, at)
    assert _open(root)["d3"] is not None


def test_a_crafted_frame_with_a_valid_crc_is_refused(tmp_path):
    """Lengths that lie inside a well-formed frame: the record decoder must not crash."""
    root = _store(tmp_path)
    wal = root / "data" / "wal.log"
    payload = struct.pack("<I", 2**31) + b"d1" + struct.pack("<I", 2**30)
    hdr = struct.pack("<4sHBBQII", b"AWAL", 1, 1, 0, 999, len(payload), 0)
    crc = zlib.crc32(payload, zlib.crc32(hdr[:-4])) & 0xFFFFFFFF
    wal.write_bytes(wal.read_bytes() + hdr[:-4] + struct.pack("<I", crc) + payload)
    with pytest.raises(CorruptionError):
        _open(root)


def test_stores_written_before_checksums_still_open(tmp_path):
    root = _store(tmp_path, flush_at=19)
    for name in ("collection.json", "data/MANIFEST.json"):  # rewrite as bare JSON (legacy)
        path = root / name
        body = path.read_bytes().partition(b"\n")[2]
        path.write_text(json.dumps(json.loads(body)))
    seg = next((root / "data").glob("*.aseg"))  # rewrite the segment in format 1 (no trailer)
    raw = seg.read_bytes()[:-4]
    (hlen,) = struct.unpack_from("<I", raw, 4)
    header = json.loads(raw[8 : 8 + hlen])
    header["version"] = 1
    hdr = json.dumps(header, separators=(",", ":")).encode()
    seg.write_bytes(raw[:4] + struct.pack("<I", len(hdr)) + hdr + raw[8 + hlen :])
    docs = _open(root)
    assert all(docs[f"d{i}"].metadata == {"i": i, "tag": "x"} for i in range(20))
    assert (root / "collection.json").read_bytes().startswith(b"annex-crc32 ")  # sealed on open
