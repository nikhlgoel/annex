# ruff: noqa
"""Does a lexical score depend on the write history, not only on the live documents?"""
import tempfile, pathlib
import numpy as np
from annex import Database

tmp = pathlib.Path(tempfile.mkdtemp())
v = lambda i: np.eye(4, dtype=np.float32)[i % 4]


def build(name, history):
    db = Database(tmp / name)
    c = db.create_collection("c", 4, index="flat", metric="l2", text=True) if False else db.create_collection("c", 4, index="flat", metric="l2")
    if history:
        for i in range(5):  # old versions, then deleted rows
            c.upsert(f"d{i % 2}", v(i), {}, text="zzz filler words everywhere alpha") if False else c.upsert(f"d{i % 2}", v(i), {}, text=f"alpha old{i} filler filler")
        c.delete("d0"); c.delete("d1")
        c.upsert("gone", v(0), {}, text="alpha alpha alpha")
        c.delete("gone")
    c.upsert("d0", v(0), {}, text="alpha beta")
    c.upsert("d1", v(1), {}, text="alpha gamma delta")
    c.upsert("d2", v(2), {}, text="gamma")
    return db, c


for hist in (False, True):
    db, c = build(f"h{hist}", hist)
    r = c.search(None, text="alpha beta", k=5)
    print("history" if hist else "fresh  ", [(h.id, round(h.score, 6)) for h in r.hits], c._bm25.stats() if c._bm25 else None)
    if hist:
        c.vacuum()
        r = c.search(None, text="alpha beta", k=5)
        print("vacuumed", [(h.id, round(h.score, 6)) for h in r.hits])
