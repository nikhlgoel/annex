"""Corrupt a real store's files and reopen it: the engine must either serve exactly what was
written, or refuse with CorruptionError. Anything else is a finding:

  silent   - the store opened and served different data, with no error;
  lost     - the store opened without error but acknowledged documents were gone (a WAL with a
             corrupt frame in the middle was truncated there, deleting the valid frames after it);
  crash    - an exception other than CorruptionError (struct.error, KeyError, MemoryError...).

Mutations: a flipped bit, an overwritten byte range, a truncation, and (for the WAL) a crafted
frame with a valid CRC whose payload is garbage, so the record decoders themselves are attacked.

    python store_fuzz.py <out.json> [trials]
"""

from __future__ import annotations

import json
import random
import resource
import shutil
import struct
import sys
import tempfile
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

from annex import Database
from annex.errors import CorruptionError

resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))  # a 4 GB allocation is a finding too


def build(root: Path) -> dict:
    """A store with segments (flushed) and a WAL (unflushed); returns what it must contain."""
    rng = np.random.default_rng(1)
    db = Database(root)
    coll = db.create_collection("c", dim=8, index="flat", metric="l2")
    truth = {}
    for i in range(60):
        meta = {"n": i, "tag": f"t{i % 5}", "nested": {"a": [i, i + 1]}}
        vec = rng.standard_normal(8).astype(np.float32)
        coll.upsert(f"doc-{i}", vec, meta, text=f"text {i}")
        truth[f"doc-{i}"] = (vec, meta, f"text {i}")
        if i == 39:
            coll.flush()
    db.close()
    return truth


def read_all(root: Path, truth: dict) -> str:
    db = Database(root)
    try:
        coll = db.open_collection("c")
        lost = changed = 0
        for doc_id, (vec, meta, text) in truth.items():
            hit = coll.get(doc_id, include_vector=True)
            if hit is None:
                lost += 1
            elif hit.metadata != meta or hit.text != text or not np.array_equal(hit.vector, vec):
                changed += 1
        if len(coll) != len(truth) - lost:
            changed += 1
        coll.search(np.ones(8, dtype=np.float32), k=5)
        return "changed" if changed else ("lost" if lost else "identical")
    finally:
        db.close()


def frame(payload: bytes, seq: int, ftype: int) -> bytes:
    hdr = struct.pack("<4sHBBQII", b"AWAL", 1, ftype, 0, seq, len(payload), 0)
    crc = zlib.crc32(payload, zlib.crc32(hdr[:-4])) & 0xFFFFFFFF
    return hdr[:-4] + struct.pack("<I", crc) + payload


def mutate(path: Path, rng: random.Random) -> str:
    data = bytearray(path.read_bytes())
    kind = rng.choice(["flip", "overwrite", "truncate"] + (["crafted"] * 2 if path.suffix == ".log" else []))
    where = ""
    if kind == "flip" and data:
        i = rng.randrange(len(data))
        where = f"byte {i}/{len(data)} {bytes(data[max(0, i - 12) : i + 12])!r}"
        data[i] ^= 1 << rng.randrange(8)
    elif kind == "overwrite" and data:
        i = rng.randrange(len(data))
        where = f"byte {i}/{len(data)}"
        data[i : i + rng.randint(1, 16)] = bytes(rng.randrange(256) for _ in range(rng.randint(1, 16)))
    elif kind == "truncate":
        data = data[: rng.randrange(len(data) + 1)]
    elif kind == "crafted":
        payload = bytes(rng.randrange(256) for _ in range(rng.randint(0, 64)))
        if rng.random() < 0.5:  # a put whose length fields lie
            payload = struct.pack("<I", rng.choice([5, 2**31, 2**32 - 1])) + b"doc-1" + struct.pack(
                "<I", rng.choice([8, 2**30, 2**32 - 1])
            ) + payload
        pos = rng.choice([len(data), 0])
        data[pos:pos] = frame(payload, rng.randrange(1, 1000), rng.choice([1, 2, 3, 4, 5, 9]))
    path.write_bytes(bytes(data))
    return kind, where


def main(out: Path, trials: int) -> None:
    base = Path(tempfile.mkdtemp()) / "base"
    truth = build(base)
    files = sorted(p for p in base.rglob("*") if p.is_file() and p.suffix in (".log", ".aseg", ".json"))
    rng = random.Random(7)
    counts: Counter = Counter()
    examples: dict = {}
    for t in range(trials):
        root = base.parent / f"t{t}"
        shutil.copytree(base, root)
        target = root / rng.choice(files).relative_to(base)
        kind, where = mutate(target, rng)
        try:
            outcome = read_all(root, truth)
        except CorruptionError:
            outcome = "refused"
        except Exception as exc:  # noqa: BLE001 - any other exception is the finding
            outcome = f"crash:{type(exc).__name__}"
        key = f"{target.suffix or target.name}:{kind}:{outcome}"
        counts[key] += 1
        if outcome == "changed" and kind in ("flip", "overwrite"):
            examples.setdefault(key, []).append(f"{target.name} {where}")
        shutil.rmtree(root, ignore_errors=True)
    for k, v in examples.items():
        print(k, *v[:6], sep="\n    ")
    report = {"examples": examples, "trials": trials, "files": [str(f.relative_to(base)) for f in files], "outcomes": dict(sorted(counts.items()))}
    out.write_text(json.dumps(report, indent=1) + "\n")
    for k, v in sorted(counts.items()):
        print(f"{v:5d}  {k}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 500)
