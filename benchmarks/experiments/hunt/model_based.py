# ruff: noqa
"""Hunt 3: random operations against a plain-dict model with random close and reopen; python model_based.py SEED RUNS.

Run from the repository root: .venv/bin/python benchmarks/experiments/hunt/model_based.py
"""

import pathlib
import random
import sys
import tempfile

import numpy as np

from annex import Database

seed0 = int(sys.argv[1]) if len(sys.argv) > 1 else 1
runs = int(sys.argv[2]) if len(sys.argv) > 2 else 20
bad = []
tmp = pathlib.Path(tempfile.mkdtemp())


def check(db, name, model, dim, metric, rng, tag):
    c = db.open_collection(name)
    if len(c) != len(model):
        bad.append((tag, "length", len(c), len(model)))
        return
    for doc_id, (vec, meta, text) in model.items():
        h = c.get(doc_id, include_vector=True)
        if h is None:
            bad.append((tag, "missing", doc_id))
            return
        if h.metadata != meta or h.text != text:
            bad.append((tag, "metadata/text differ", doc_id, h.metadata, meta))
            return
        if not np.allclose(
            np.asarray(h.vector),
            vec if metric != "cosine" else vec / np.linalg.norm(vec),
            atol=1e-6,
        ):
            bad.append((tag, "vector differs", doc_id))
            return
    if model:
        q = rng.standard_normal(dim).astype(np.float32)
        ids = list(model)
        V = np.stack([model[i][0] for i in ids]).astype(np.float64)
        if metric == "l2":
            d = ((V - q) ** 2).sum(1)
        elif metric == "cosine":
            d = 1 - (V / np.linalg.norm(V, axis=1, keepdims=True)) @ (q / np.linalg.norm(q)).astype(
                np.float64
            )
        else:
            d = -(V @ q.astype(np.float64))
        k = min(5, len(ids))
        res = c.search(q, k=k, certify=True)
        got = sorted(res.ids())
        want_d = np.sort(d)[:k]
        got_d = np.sort(
            [float(np.sort(d)[ids.index(i)] if False else d[ids.index(i)]) for i in got]
        )
        if (np.abs(got_d - want_d) > 1e-5 * (1 + np.abs(want_d))).any():
            bad.append((tag, "search differs from brute force", metric))
        if not c.verify(res.certificate, q)["ok"]:
            bad.append((tag, "certificate failed after reopen", metric))


for run in range(runs):
    rng = np.random.default_rng(seed0 * 100 + run)
    py = random.Random(seed0 * 100 + run)
    metric = ["l2", "cosine", "dot"][run % 3]
    dim = int(rng.integers(2, 20))
    index = py.choice(["flat", "hnsw"])
    path = tmp / f"r{seed0}-{run}"
    db = Database(path)
    c = db.create_collection("c", dim, metric=metric, index=index)
    model: dict[str, tuple] = {}
    snaps = []
    for step in range(int(rng.integers(30, 120))):
        op = py.choice(["up", "up", "up", "del", "txn", "erase", "reopen", "snap", "many", "vac"])
        did = f"id{py.randrange(25)}"
        try:
            if op == "up":
                v = rng.standard_normal(dim).astype(np.float32) + (
                    0.01 if metric == "cosine" else 0
                )
                meta = {"g": py.randrange(3), "s": py.choice(["a", "b", "ü"])}
                text = py.choice([None, "hello world", "vector search ü"])
                c.upsert(did, v, meta, text=text)
                model[did] = (v.copy(), meta, text)
            elif op == "many":
                recs = []
                for j in range(3):
                    v = rng.standard_normal(dim).astype(np.float32) + (
                        0.01 if metric == "cosine" else 0
                    )
                    recs.append(
                        {
                            "id": f"id{py.randrange(25)}",
                            "vector": v,
                            "metadata": {"g": j},
                            "text": None,
                        }
                    )
                c.upsert_many(recs)
                for r in recs:
                    model[r["id"]] = (r["vector"].copy(), r["metadata"], None)
            elif op == "del":
                c.delete(did)
                model.pop(did, None)
            elif op == "txn":
                with c.transaction() as t:
                    v = rng.standard_normal(dim).astype(np.float32) + (
                        0.01 if metric == "cosine" else 0
                    )
                    t.upsert(did, v, {"g": 9})
                    other = f"id{py.randrange(25)}"
                    t.delete(other)
                model[did] = (v.copy(), {"g": 9}, None)
                model.pop(other, None) if other != did else None
                if other == did:
                    model.pop(did, None)
            elif op == "erase":
                if did in model:
                    c.erase(did)
                    model.pop(did)
                    for _, m in snaps:
                        m.pop(
                            did, None
                        )  # erasure outranks repeatability (R13): an erased row leaves open snapshots too
            elif op == "snap":
                snaps.append((c.snapshot(), {k: v for k, v in model.items()}))
                if len(snaps) > 3:
                    snaps.pop(0)[0].close()
            elif op == "vac":
                c.vacuum()
            elif op == "reopen":
                for s, _ in snaps:
                    s.close()
                snaps.clear()
                db.close()
                db = Database(path)
                c = db.open_collection("c")
        except Exception as e:  # noqa
            bad.append((f"run{run}", f"step {step} {op} raised", type(e).__name__, str(e)[:100]))
            break
    # snapshots still show what they showed
    for s, m in snaps:
        try:
            got = {
                h.id
                for h in c.search(rng.standard_normal(dim).astype(np.float32), k=100, snapshot=s)
            }
        except Exception as e:
            bad.append((f"run{run}", "snapshot search raised", str(e)[:80]))
            continue
        if got != set(m) and len(m) <= 100 and metric != "cosine":
            bad.append((f"run{run}", "snapshot lost or gained rows", len(got), len(m)))
        s.close()
    check(db, "c", model, dim, metric, rng, f"run{run}-live")
    db.close()
    db = Database(path)
    check(db, "c", model, dim, metric, rng, f"run{run}-reopened")
    db.close()
print("seed", seed0, "runs", runs, "problems", len(bad))
for b in bad[:10]:
    print(" ", b)
