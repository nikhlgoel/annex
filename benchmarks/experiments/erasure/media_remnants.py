"""Does an erased document survive on the disk itself, not just in files?

A fresh ext4 filesystem on a loop device holds an ANNEX collection. A victim document is written among
others; flushes, WAL rotations and compactions run as they would in service; then the victim is removed
(delete, or erase). After unmounting, the raw image is scanned for the victim's bytes: its vector (as
stored, float32), its text and its id. File-level scans miss what this finds: blocks freed by an earlier
compaction or log rotation still hold old copies.

Needs root (mount -o loop).  python media_remnants.py <workdir> <mode> [--backup [--restore]]
  modes: delete | erase | erase_noshred
  --backup: copy the data directory (a naive file-level backup) before removing the victim
  --restore: afterwards, open the backup as a restore would, replaying the live erasure journal
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

DIM = 64
VICTIM_ID = "patient-30789@example.org"
VICTIM_TEXT = "VICTIM-NOTE-7f3a9c2e: discharge summary for patient 30789"


def needles(vec: np.ndarray) -> dict[str, bytes]:
    return {
        "vector": vec.astype(np.float32).tobytes(),
        "text": VICTIM_TEXT.encode(),
        "id": VICTIM_ID.encode(),
    }


def count(blob: bytes, needle: bytes) -> int:
    n, i = 0, blob.find(needle)
    while i >= 0:
        n, i = n + 1, blob.find(needle, i + 1)
    return n


def scan_files(root: Path, nd: dict[str, bytes]) -> dict[str, int]:
    out = dict.fromkeys(nd, 0)
    for f in root.rglob("*"):
        if f.is_file():
            b = f.read_bytes()
            for k, v in nd.items():
                out[k] += count(b, v)
    return out


def workload(data: Path, mode: str, backup: Path | None, restore: bool) -> dict:
    from annex import Database
    from annex.config import StorageConfig

    kw = {"memtable_max_records": 40, "compaction_trigger": 2}
    if mode == "erase_noshred":
        kw["shred_freed"] = False
    db = Database(data)
    c = db.create_collection("mem", dim=DIM, metric="l2", storage=StorageConfig(**kw))
    rng = np.random.default_rng(7)
    victim = rng.standard_normal(DIM).astype(np.float32)
    for i in range(30):
        c.upsert(f"d{i}", rng.standard_normal(DIM), {"i": i}, text=f"ordinary note {i}")
    c.upsert(VICTIM_ID, victim, {"note": "victim"}, text=VICTIM_TEXT)
    for i in range(30, 200):  # flushes, WAL rotations and compactions carry the victim between files
        c.upsert(f"d{i}", rng.standard_normal(DIM), {"i": i}, text=f"ordinary note {i}")
    c.upsert(VICTIM_ID, victim, {"note": "victim, updated"}, text=VICTIM_TEXT)  # a second version
    for i in range(200, 260):
        c.upsert(f"d{i}", rng.standard_normal(DIM), {"i": i}, text=f"ordinary note {i}")
    c.flush()
    if backup is not None:
        shutil.copytree(data, backup)
    receipt = None
    if mode == "delete":
        c.delete(VICTIM_ID)
        c.vacuum()
        c.flush()
        c._store.compact()  # noqa: SLF001 - the strongest thing the old engine could do
    else:
        receipt = c.erase(VICTIM_ID)
    for i in range(260, 300):
        c.upsert(f"d{i}", rng.standard_normal(DIM), {"i": i}, text=f"ordinary note {i}")
    c.flush()
    assert c.get(VICTIM_ID) is None
    assert c.get("d5") is not None
    files = scan_files(data, needles(victim))
    journal = c.erasure_journal() if mode != "delete" else {}
    db.close()
    if backup is not None and restore:
        b = Database(backup)
        assert b.open_collection("mem", erasures=journal).get(VICTIM_ID) is None
        b.close()
    return {"victim": victim, "files": files, "receipt": None if receipt is None else receipt.as_dict()}


def main() -> int:
    work, mode = Path(sys.argv[1]), sys.argv[2]
    backup_flag = "--backup" in sys.argv
    restore_flag = "--restore" in sys.argv
    work.mkdir(parents=True, exist_ok=True)
    img, mnt = work / f"{mode}.img", work / f"mnt-{mode}"
    img.unlink(missing_ok=True)
    subprocess.run(["truncate", "-s", "96M", str(img)], check=True)
    subprocess.run(["mkfs.ext4", "-q", "-F", str(img)], check=True)
    mnt.mkdir(exist_ok=True)
    subprocess.run(["mount", "-o", "loop", str(img), str(mnt)], check=True)
    try:
        res = workload(mnt / "db", mode, mnt / "backup" if backup_flag else None, restore_flag)
        backup_hits = scan_files(mnt / "backup", needles(res["victim"])) if backup_flag else None
        os.sync()
    finally:
        subprocess.run(["umount", str(mnt)], check=True)
    raw = img.read_bytes()
    disk = {k: count(raw, v) for k, v in needles(res["victim"]).items()}
    out = {
        "mode": mode,
        "backup_taken": backup_flag,
        "backup_restored_with_journal": restore_flag,
        "file_level_hits_in_live_store": res["files"],
        "file_level_hits_in_backup": backup_hits,
        "block_level_hits_in_disk_image": disk,
        "receipt": res["receipt"],
    }
    print(json.dumps(out, indent=1, default=str))
    img.unlink()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
