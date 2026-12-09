# ruff: noqa
"""Security probes on the new surface: hostile files, sizes, depth, certificates, threads."""
import json, os, tempfile, pathlib, threading, time, resource
import numpy as np
from annex import Database
from annex.migrate import import_jsonl, import_npy, import_arrays
from annex.compat import hnswlib as ah

tmp = pathlib.Path(tempfile.mkdtemp())
rng = np.random.default_rng(3)
D = rng.standard_normal((40, 8)).astype(np.float32)
res = []
def probe(name, f):
    t = time.time()
    try:
        r = f(); out = f"ok {str(r)[:70]}"
    except BaseException as e:  # noqa
        out = f"{type(e).__name__}: {str(e)[:70]}"
    print(f"{name:55s} {time.time()-t:5.1f}s  {out}"); res.append((name, out))

def jl(lines):
    p = tmp / f"p{len(res)}.jsonl"; p.write_text("\n".join(lines)); return p
def imp(lines, **kw):
    with Database(tmp / f"d{len(res)}") as db:
        r = import_jsonl(db, "c", jl(lines), metric="l2", index="flat", **kw); return str(r), r.skipped[:2]
v = json.dumps(D[0].tolist())
print("== files")
probe("deeply nested JSON line (200k [)", lambda: imp([f'{{"id":"a","vector":{v},"metadata":{"[" * 200000}{"]" * 200000}}}']))
probe("deeply nested metadata dict (5k)", lambda: imp([f'{{"id":"a","vector":{v},"metadata":' + '{"a":' * 5000 + "1" + "}" * 5000 + "}"]))
probe("4300+ digit integer in vector", lambda: imp(['{"id":"a","vector":[' + "9" * 5000 + ',1,2,3,4,5,6,7]}']))
probe("1e999 in vector", lambda: imp(['{"id":"a","vector":[1e999,1,2,3,4,5,6,7]}']))
probe("200k-dim vector then normal rows", lambda: imp(['{"id":"a","vector":' + json.dumps([0.5] * 200000) + "}", f'{{"id":"b","vector":{v}}}']))
probe("single 50 MB line of junk", lambda: imp(["x" * 50_000_000]))
probe("binary file as jsonl", lambda: (tmp / "bin.jsonl").write_bytes(os.urandom(100000)) or import_jsonl(Database(tmp / "dbb"), "c", tmp / "bin.jsonl", metric="l2", index="flat"))
probe("invalid utf-8", lambda: (tmp / "u.jsonl").write_bytes(b'{"id":"a","vector":[1,2,3,4,5,6,7,8]}\n\xff\xfe\n') or import_jsonl(Database(tmp / "dbu"), "c", tmp / "u.jsonl", metric="l2", index="flat"))
probe("directory as path", lambda: import_jsonl(Database(tmp / "dbd"), "c", tmp, metric="l2", index="flat"))
probe("npy with object dtype (pickle)", lambda: (np.save(tmp / "o.npy", np.array([{"a": 1}], dtype=object), allow_pickle=True), import_npy(Database(tmp / "dbo"), "c", tmp / "o.npy", metric="l2", index="flat"))[1])
probe("npy 3-D array", lambda: (np.save(tmp / "t.npy", np.zeros((2, 3, 4), np.float32)), import_npy(Database(tmp / "dbt"), "c", tmp / "t.npy", metric="l2", index="flat"))[1])
probe("npy 1-D array", lambda: (np.save(tmp / "o1.npy", np.arange(5, dtype=np.float32)), import_npy(Database(tmp / "db1"), "c", tmp / "o1.npy", metric="l2", index="flat"))[1])
probe("npz without vectors key", lambda: (np.savez(tmp / "n.npz", other=np.zeros((2, 2))), import_npy(Database(tmp / "dbn"), "c", tmp / "n.npz", metric="l2", index="flat"))[1])
probe("npy of strings", lambda: (np.save(tmp / "s.npy", np.array([["a", "b"]])), import_npy(Database(tmp / "dbs"), "c", tmp / "s.npy", metric="l2", index="flat"))[1])
probe("collection name from user: '../escape'", lambda: import_arrays(Database(tmp / "dbe"), "../escape", D[:2], metric="l2", index="flat"))
probe("collection name with NUL", lambda: import_arrays(Database(tmp / "dbe2"), "a\x00b", D[:2], metric="l2", index="flat"))
probe("ids: path-like and control chars", lambda: import_arrays(Database(tmp / "dbi"), "c", D[:3], ids=["a/../b", "x\x00y", "ok"], metric="l2", index="flat").skipped)
print("== certificate as hostile input")
with Database(tmp / "cdb") as db:
    c = db.create_collection("c", 8, metric="l2", index="flat")
    for i in range(40): c.upsert(f"d{i}", D[i], {"g": i % 3})
    cert = c.search(D[0], k=3, certify=True).certificate
    deep = {"$and": [{"g": 1}]}; node = deep
    for _ in range(3000): nxt = {"$and": [{"g": 1}]}; node["$and"].append(nxt); node = nxt
    probe("filter nested 3000 deep in a certificate", lambda: c.verify({**cert, "filter": deep}, D[0])["ok"])
    probe("filter with $regex catastrophic pattern", lambda: c.verify({**cert, "filter": {"g": {"$regex": "(a+)+$"}}}, D[0])["ok"])
    probe("hits list of 1e6 entries", lambda: c.verify({**cert, "hits": cert["hits"] * 300000}, D[0])["ok"])
    probe("k = 10**400", lambda: c.verify({**cert, "k": 10**400}, D[0])["ok"])
    probe("dim = 10**9", lambda: c.verify({**cert, "dim": 10**9}, D[0])["ok"])
    probe("snapshot = -1", lambda: c.verify({**cert, "snapshot": -1}, D[0])["ok"])
    probe("distance hex 'nan' / 'inf'", lambda: c.verify({**cert, "hits": [{"id": cert["hits"][0]["id"], "distance": "nan"}] * 1}, D[0])["ok"])
    probe("certificate with extra giant field", lambda: c.verify({**cert, "junk": "x" * 100_000_000}, D[0])["ok"])
print("== facade under threads")
idx = ah.Index("l2", 8); idx.init_index(5000)
errs = []
def worker(w):
    try:
        for j in range(100):
            idx.add_items(rng.standard_normal((1, 8)).astype(np.float32), [w * 1000 + j])
            idx.knn_query(D[:1], k=1)
    except Exception as e:  # noqa
        errs.append(f"{type(e).__name__}: {e}")
ts = [threading.Thread(target=worker, args=(w,)) for w in range(6)]
[t.start() for t in ts]; [t.join() for t in ts]
print("threads: errors", len(errs), errs[:3], "| count", idx.get_current_count(), "expected 600")
print("max RSS MB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024)
