# ruff: noqa
import tempfile, pathlib
import numpy as np, faiss, hnswlib
from annex import Database
from annex.migrate import import_faiss, import_hnswlib
rng = np.random.default_rng(5)
D = rng.standard_normal((400, 16)).astype(np.float32); Q = rng.standard_normal((9, 16)).astype(np.float32)
tmp = pathlib.Path(tempfile.mkdtemp())
fi = faiss.IndexFlatL2(16); fi.add(D); faiss.write_index(fi, str(tmp / "f.idx"))
hi = hnswlib.Index(space="cosine", dim=16); hi.init_index(max_elements=500, ef_construction=100, M=16); hi.add_items(D, np.arange(400)); hi.save_index(str(tmp / "h.bin"))
with Database(tmp / "db") as db:
    r1 = import_faiss(db, "f", tmp / "f.idx", index="flat"); r2 = import_hnswlib(db, "h", tmp / "h.bin", dim=16, space="cosine", index="flat")
    print(r1, "|", r2)
    fd, fl = fi.search(Q, 3)
    got = [[int(i) for i in db.open_collection("f").search(q, k=3).ids()] for q in Q]
    print("faiss import answers equal faiss:", got == fl.tolist())
    hi.set_ef(400); hl, hd = hi.knn_query(Q, k=3)
    got = [[int(i) for i in db.open_collection("h").search(q, k=3, ef=200).ids()] for q in Q]
    print("hnswlib import answers equal hnswlib:", got == hl.astype(int).tolist())
    # and the facade against the real library, same calls
    from annex.compat import hnswlib as ah
    a = ah.Index("l2", 16); a.init_index(500, 16, 200); a.add_items(D); a.set_ef(200)
    r = hnswlib.Index("l2", 16); r.init_index(500, 16, 200); r.add_items(D); r.set_ef(200)
    la, da = a.knn_query(Q, 5); lr, dr = r.knn_query(Q, 5)
    print("facade vs real hnswlib: same labels", (la == lr).all(), "| max distance difference", float(abs(da - dr).max()), "| dtypes", la.dtype, lr.dtype, da.dtype, dr.dtype)
    from annex.compat import faiss as af
    x = af.IndexFlatL2(16); x.add(D); y = faiss.IndexFlatL2(16); y.add(D)
    (d1, i1), (d2, i2) = x.search(Q, 5), y.search(Q, 5)
    print("facade vs real faiss flat: same ids", (i1 == i2).all(), "| max distance difference", float(abs(d1 - d2).max()), "| dtypes", i1.dtype, i2.dtype, d1.dtype, d2.dtype)
