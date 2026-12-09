# ruff: noqa
"""Hunt 1: odd inputs against the new surface (certify, facades, importers); prints every outcome and flags the suspicious ones.

Run from the repository root: .venv/bin/python benchmarks/experiments/hunt/adversarial_inputs.py
"""

import json
import pathlib
import tempfile

import numpy as np

from annex import Database
from annex.compat import faiss as af
from annex.compat import hnswlib as ah
from annex.migrate import import_arrays, import_jsonl

rng = np.random.default_rng(11)
D = rng.standard_normal((60, 8)).astype(np.float32)
Q = rng.standard_normal((3, 8)).astype(np.float32)
found = []


def case(name, f, expect=None):
    try:
        r = f()
        out = f"ok -> {str(r)[:90]}"
        bad = expect == "error"
    except Exception as e:  # noqa
        out = f"{type(e).__name__}: {str(e)[:90]}"
        bad = (
            expect == "ok"
            or type(e).__name__
            in (
                "AttributeError",
                "KeyError",
                "IndexError",
                "TypeError",
                "ZeroDivisionError",
                "OverflowError",
                "AssertionError",
                "UnboundLocalError",
                "ValueError",
            )
            and expect != "error-ok"
        )
    flag = "  <-- LOOK" if bad else ""
    print(f"{name:52s} {out}{flag}")
    if bad:
        found.append(name)


def new_h(space="l2", n=60):
    i = ah.Index(space, 8)
    i.init_index(200)
    i.add_items(D[:n])
    i.set_ef(100)
    return i


print("== hnswlib facade")
case("labels above 2**63", lambda: new_h().add_items(D[:2], [2**63 + 5, 2**64 - 1]))
case("labels uint64 array", lambda: new_h().add_items(D[:2], np.array([7, 8], dtype=np.uint64)))
case("negative label", lambda: new_h().add_items(D[:1], [-3]))
case("float labels", lambda: new_h().add_items(D[:2], [1.5, 2.5]))
case(
    "duplicate labels in one call",
    lambda: (
        (lambda i: (i.add_items(D[:2], [5, 5]), i.get_current_count()))(ah.Index("l2", 8))
        if False
        else None
    ),
)


def dup():
    i = ah.Index("l2", 8)
    i.init_index(50)
    i.add_items(D[:3], [5, 5, 6])
    return i.get_current_count(), i.get_items([5])[0][:2], D[1][:2]


case("duplicate labels in one call", dup)
case("NaN vector", lambda: new_h().add_items(np.full((1, 8), np.nan, np.float32)))
case("inf vector", lambda: new_h().add_items(np.full((1, 8), np.inf, np.float32)))
case("zero vector, cosine", lambda: new_h("cosine").add_items(np.zeros((1, 8), np.float32)))
case("1-D data", lambda: new_h().add_items(D[0]))
case("wrong dim", lambda: new_h().add_items(np.zeros((1, 5), np.float32)))
case("k = 0", lambda: new_h().knn_query(Q, k=0))
case(
    "empty index query",
    lambda: (lambda i: (i.init_index(10), i.knn_query(Q, k=1)))(ah.Index("l2", 8)),
)
case("ef below k", lambda: (lambda i: (i.set_ef(1), i.knn_query(Q, k=5)[0].shape))(new_h()))
case("filter rejects all", lambda: new_h().knn_query(Q, k=3, filter=lambda lb: False))
case("filter raises", lambda: new_h().knn_query(Q, k=3, filter=lambda lb: 1 / 0))
case("mark_deleted twice", lambda: (lambda i: (i.mark_deleted(3), i.mark_deleted(3)))(new_h()))
case(
    "get_items of a deleted label",
    lambda: (lambda i: (i.mark_deleted(3), i.get_items([3])))(new_h()),
)
case(
    "re-add a deleted label",
    lambda: (
        lambda i: (
            i.mark_deleted(3),
            i.add_items(D[:1], [3]),
            i.get_current_count(),
            i.knn_query(D[:1], 1)[0],
        )
    )(new_h()),
)


def count_after_delete():
    i = new_h()
    c0 = i.get_current_count()
    i.mark_deleted(3)
    return c0, i.get_current_count(), len(i.get_ids_list())


case("count after delete (hnswlib keeps it counted)", count_after_delete)
case("knn_query with 1-D query", lambda: new_h().knn_query(Q[0], k=2)[0].shape)
case("knn_query NaN query", lambda: new_h().knn_query(np.full((1, 8), np.nan, np.float32), k=2))
case(
    "max_elements exceeded by re-adding same labels",
    lambda: (lambda i: (i.add_items(D[:5], list(range(5))), i.add_items(D[:5], list(range(5)))))(
        (lambda: (lambda x: (x.init_index(5), x)[1])(ah.Index("l2", 8)))()
    ),
)
case("space typo", lambda: ah.Index("euclid", 8), "error")


def load_missing():
    ah.Index("l2", 8).load_index("/nonexistent/path")


case("load_index missing path", load_missing)


def load_with_space_mismatch():
    t = pathlib.Path(tempfile.mkdtemp()) / "s"
    i = new_h("l2")
    i.save_index(str(t))
    j = ah.Index("cosine", 8)
    j.load_index(str(t))
    return j.knn_query(Q, 1)[1]


case("load an l2 index as cosine", load_with_space_mismatch)


def save_over_existing_dir():
    t = pathlib.Path(tempfile.mkdtemp())
    (t / "precious.txt").write_text("x")
    i = new_h()
    i.save_index(str(t))
    return (t / "precious.txt").exists()


case("save_index onto an existing directory (deletes it?)", save_over_existing_dir)

print("== faiss facade")


def fnew(cls=af.IndexFlatL2, n=60):
    i = cls(8)
    i.add(D[:n])
    return i


case("add 1-D", lambda: af.IndexFlatL2(8).add(D[0]))
case("search before add", lambda: af.IndexFlatL2(8).search(Q, 3)[1].tolist())
case("search k=0", lambda: fnew().search(Q, 0))
case("add NaN", lambda: af.IndexFlatL2(8).add(np.full((1, 8), np.nan, np.float32)))
case("k > n (padding)", lambda: fnew(n=2).search(Q[:1], 5)[1].tolist())
case("IP k > n", lambda: fnew(af.IndexFlatIP, 2).search(Q[:1], 5)[0].tolist())
case("HNSW M=3", lambda: af.IndexHNSWFlat(8, 3))
case("HNSW M=1", lambda: af.IndexHNSWFlat(8, 1))
case("reconstruct out of range", lambda: fnew().reconstruct(999))
case("reconstruct negative", lambda: fnew().reconstruct(-1))
case("reconstruct_n beyond ntotal", lambda: fnew().reconstruct_n(55, 10).shape)


def ids_consecutive_after_two_adds():
    i = af.IndexFlatL2(8)
    i.add(D[:3])
    i.add(D[3:5])
    return i.ntotal, i.search(D[4:5], 1)[1].tolist()


case("ids across two adds", ids_consecutive_after_two_adds)


def failed_add_leaves_count():
    i = af.IndexFlatL2(8)
    i.add(D[:3])
    try:
        i.add(np.vstack([D[3:5], np.full((1, 8), np.nan, np.float32)]))
    except Exception:
        pass
    return i.ntotal, len(i.collection)


case("failed add: ntotal vs stored rows", failed_add_leaves_count)
case("read_index on a non-index", lambda: af.read_index("/tmp"))

print("== importers and certify")
tmp = pathlib.Path(tempfile.mkdtemp())


def jl(lines):
    p = tmp / "x.jsonl"
    p.write_text("\n".join(lines))
    return p


def run(lines, **kw):
    with Database(tmp / ("db" + str(rng.integers(1e9)))) as db:
        r = import_jsonl(db, "c", jl(lines), metric="l2", index="flat", **kw)
        return str(r), r.skipped[:2]


v = lambda i=0: json.dumps(D[i].tolist())
case("int ids", lambda: run([f'{{"id": 1, "vector": {v()}}}', f'{{"id": 2, "vector": {v(1)}}}']))
case("null id", lambda: run([f'{{"id": null, "vector": {v()}}}']))
case("no id field", lambda: run([f'{{"vector": {v()}}}', f'{{"vector": {v(1)}}}']))
case("empty file", lambda: run([]))
case("bad json line", lambda: run([f'{{"id":"a","vector": {v()}}}', "{oops"]), "error-ok")
case(
    "vectors of different length",
    lambda: run([f'{{"id":"a","vector": {v()}}}', '{"id":"b","vector":[1,2]}']),
    "error-ok",
)
case("vector of strings", lambda: run(['{"id":"a","vector":["x","y"]}']), "error-ok")
case("nested metadata", lambda: run([f'{{"id":"a","vector": {v()},"metadata":{{"a":{{"b":1}}}}}}']))
case(
    "metadata not a dict",
    lambda: run([f'{{"id":"a","vector": {v()},"metadata":[1,2]}}']),
    "error-ok",
)
case("NaN in vector", lambda: run(['{"id":"a","vector":[NaN,1,2,3,4,5,6,7]}']), "error-ok")
case(
    "id with newline / slash / dots",
    lambda: run([f'{{"id":"../x\\ny","vector": {v()}}}', f'{{"id":"..","vector": {v(1)}}}']),
)
case(
    "huge id (100k chars)", lambda: run([f'{{"id":"{"a" * 100000}","vector": {v()}}}']), "error-ok"
)
case(
    "missing file", lambda: import_jsonl(Database(tmp / "dbm"), "c", tmp / "nope.jsonl"), "error-ok"
)
case("text not a string", lambda: run([f'{{"id":"a","vector": {v()},"text":123}}']))
case(
    "import twice into one collection",
    lambda: (
        lambda db: (
            import_arrays(db, "c", D[:5], metric="l2", index="flat"),
            import_arrays(db, "c", D[5:8], metric="l2", index="flat"),
            len(db.open_collection("c")),
        )
    )(Database(tmp / "dbtwice")),
)
case(
    "import with other dim into existing collection",
    lambda: (
        lambda db: (
            import_arrays(db, "c", D[:5], metric="l2", index="flat"),
            import_arrays(db, "c", D[:5, :4], metric="l2", index="flat"),
        )
    )(Database(tmp / "dbdim")),
    "error-ok",
)
case(
    "import other metric into existing collection",
    lambda: (
        lambda db: (
            import_arrays(db, "c", D[:5], metric="l2", index="flat"),
            import_arrays(db, "c", D[5:8], metric="cosine", index="flat"),
            db.open_collection("c").metric,
        )
    )(Database(tmp / "dbmet")),
)

print("== certify")
with Database(tmp / "cert") as db:
    c = db.create_collection("c", 8, metric="cosine", index="flat")
    for i in range(60):
        c.upsert(f"d{i}", D[i], {"g": i % 3})
    case("k=0", lambda: c.search(Q[0], k=0, certify=True))
    case("k=2**40", lambda: len(c.search(Q[0], k=2**40, certify=True)))
    case("NaN query", lambda: c.search(np.full(8, np.nan, np.float32), k=3, certify=True))
    case("zero query, cosine", lambda: c.search(np.zeros(8, np.float32), k=3, certify=True))
    case(
        "filter $or",
        lambda: c.verify(
            c.search(Q[0], k=3, filter={"$or": [{"g": 1}, {"g": 2}]}, certify=True).certificate,
            Q[0],
        )["ok"],
    )
    case(
        "filter $not",
        lambda: c.verify(
            c.search(Q[0], k=3, filter={"g": {"$ne": 1}}, certify=True).certificate, Q[0]
        )["ok"],
    )
    case(
        "verify a certificate for a missing field",
        lambda: c.verify({"format": "annex-certificate/1", "claim": "exact_top_k"}, Q[0]),
        "error-ok",
    )
    case("verify with junk", lambda: c.verify({}, Q[0]))
    case("verify with None", lambda: c.verify(None, Q[0]), "error-ok")
    case(
        "verify hits not a list",
        lambda: c.verify({**c.search(Q[0], k=3, certify=True).certificate, "hits": 5}, Q[0]),
        "error-ok",
    )
    case(
        "verify hit ids unknown",
        lambda: c.verify(
            {
                **c.search(Q[0], k=3, certify=True).certificate,
                "hits": [{"id": "zzz", "distance": "0x0p+0"}],
            },
            Q[0],
        ),
    )
    case(
        "verify distance not hex",
        lambda: c.verify(
            {
                **c.search(Q[0], k=3, certify=True).certificate,
                "hits": [{"id": "d1", "distance": "oops"}],
            },
            Q[0],
        ),
        "error-ok",
    )
    case(
        "verify duplicate hit ids",
        lambda: (lambda cert: c.verify({**cert, "hits": [cert["hits"][0]] * 3}, Q[0]))(
            c.search(Q[0], k=3, certify=True).certificate
        ),
    )
    case(
        "verify k lowered (fewer hits claimed)",
        lambda: (lambda cert: c.verify({**cert, "k": 1, "hits": cert["hits"][:1]}, Q[0]))(
            c.search(Q[0], k=3, certify=True).certificate
        ),
    )
    case(
        "verify scope snapshot in the future",
        lambda: (lambda cert: c.verify({**cert, "snapshot": 10**9}, Q[0]))(
            c.search(Q[0], k=3, certify=True).certificate
        ),
    )
    case(
        "deleted-then-recreated id keeps old certificate valid?",
        lambda: (lambda cert: (c.delete("d5"), c.upsert("d5", D[5]), c.verify(cert, Q[0])["ok"]))(
            c.search(Q[0], k=3, certify=True).certificate
        ),
    )
print("\nflagged:", found)
