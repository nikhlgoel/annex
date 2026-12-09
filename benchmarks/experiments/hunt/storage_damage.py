# ruff: noqa
"""Exhaustive damage to the storage files: truncate at every byte, flip every byte; reopen. The result must be a state the
database really passed through (a prefix of the acknowledged writes), or a clean refusal. Never anything else."""
import shutil, sys, tempfile, pathlib, random
import numpy as np
from annex import Database
from annex.errors import AnnexError

mode = sys.argv[1] if len(sys.argv) > 1 else "wal"       # wal: no flush; seg: flushed to a segment then more writes
tmp = pathlib.Path(tempfile.mkdtemp())
src = tmp / "src"
rng = np.random.default_rng(5)
states = [{}]
db = Database(src); c = db.create_collection("c", 4, metric="l2", index="flat")
cur = {}
def snap(): states.append(dict(cur))
for i in range(30):
    if i % 7 == 6 and cur:
        k = sorted(cur)[0]; c.delete(k); cur.pop(k)
    else:
        v = rng.standard_normal(4).astype(np.float32); c.upsert(f"d{i % 12}", v, {"i": i}); cur[f"d{i % 12}"] = (tuple(v.tolist()), i)
    snap()
    if mode == "seg" and i == 15:
        c.flush()
c.close(); db.close() if hasattr(db, "close") else None

def contents(path):
    d = Database(path)
    try:
        coll = d.open_collection("c")
        out = {}
        for h in [coll.get(f"d{j}", include_vector=True) for j in range(12)]:
            if h is not None: out[h.id] = (tuple(float(x) for x in h.vector), h.metadata["i"])
        return out
    finally:
        d.close()

def norm(s): return {k: (tuple(round(x, 5) for x in v[0]), v[1]) for k, v in s.items()}
valid = [norm(s) for s in states]
files = sorted(p for p in src.rglob("*") if p.is_file())
print("files", [(str(p.relative_to(src)), p.stat().st_size) for p in files])
bad = []; tested = 0; refused = 0
for f in files:
    rel = f.relative_to(src); size = f.stat().st_size
    if size == 0: continue
    step = 1 if size <= 4000 else max(1, size // 3000)
    for variant in ("truncate", "flip"):
        for off in range(0, size, step):
            work = tmp / "w"; shutil.rmtree(work, ignore_errors=True); shutil.copytree(src, work)
            tgt = work / rel
            data = bytearray(tgt.read_bytes())
            if variant == "truncate": data = data[:off]
            else: data[off] ^= 0xFF
            tgt.write_bytes(bytes(data))
            tested += 1
            try:
                got = norm(contents(work))
            except AnnexError:
                refused += 1; continue
            except Exception as e:  # noqa
                bad.append((str(rel), variant, off, f"unexpected {type(e).__name__}: {str(e)[:80]}")); continue
            if got not in valid:
                bad.append((str(rel), variant, off, f"served a state the database never had: {len(got)} docs"))
print(f"mode {mode}: {tested} damaged copies, {refused} refused cleanly, {tested - refused - len(bad)} served a real earlier state, {len(bad)} problems")
seen = set()
for b in bad:
    key = (b[0], b[1], b[3][:40])
    if key in seen: continue
    seen.add(key); print(" ", b)
