"""The visibility arrays, the live-key cache and the predicate skip must not change any answer.

Every check compares the fast code with a slow reference written the way the engine used to do
it: one Python call per stored version (``versions.get``, ``visible_at``, ``predicate``), keys in
the order of ``_versions``.
"""

from __future__ import annotations

import itertools
import random
import threading
import time

import numpy as np
import pytest

from annex import Database, kernel
from annex import db as db_module
from annex.config import HNSWConfig
from annex.errors import QueryError
from annex.query import payload as payload_module
from annex.query.filter import compile_filter
from annex.query.payload import PayloadIndex
from annex.util.math import score_from_distance
from test_index_plan import adv_meta, rand_tree


# ------------------------------------------------------------------ reference
def ref_live_keys(coll, snap, spec) -> np.ndarray:
    """``Collection._live_keys`` as it was before the arrays existed."""
    filt = compile_filter(spec)
    versions = coll._versions

    def allow(key):
        ver = versions.get(key)
        if ver is None or not ver.visible_at(snap):
            return False
        return filt.predicate(ver.metadata)

    cands = None if filt.is_trivial else coll._candidates(filt)
    source = versions if cands is None else sorted(cands)
    return np.fromiter((k for k in source if allow(k)), dtype=np.int64)


def fast_live_keys(coll, snap, spec) -> np.ndarray:
    filt = compile_filter(spec)
    cands, exact = (None, False) if filt.is_trivial else coll._narrow(filt)
    allow = coll._visibility(snap, filt)
    return coll._live_keys(snap, allow, cands, filt=filt, exact=exact)


def assert_same_allow(coll, snap, spec):
    """The per-key test given to the graph walk and the lexical scan, for keys never used too."""
    filt = compile_filter(spec)
    cands, exact = (None, False) if filt.is_trivial else coll._narrow(filt)
    fast = coll._visibility(snap, filt, cands if exact else None)
    versions = coll._versions

    def ref(key):
        ver = versions.get(key)
        return ver is not None and ver.visible_at(snap) and bool(filt.predicate(ver.metadata))

    top = max(versions, default=0) + 40
    for key in range(top):
        assert bool(fast(key)) is ref(key), (key, snap, spec)


def assert_same_keys(coll, snap, spec):
    assert_same_allow(coll, snap, spec)
    want, got = ref_live_keys(coll, snap, spec), fast_live_keys(coll, snap, spec)
    assert got.dtype == np.int64 and not got.flags.writeable
    assert got.tolist() == want.tolist(), f"snap={snap} filter={spec}"


# ------------------------------------------------------------------ random workload
def rand_meta(rng: random.Random) -> dict:
    meta = {"g": rng.randint(0, 9), "p": float(rng.randint(0, 500))}
    if rng.random() < 0.5:
        meta["s"] = rng.choice(["a", "b", "c"])
    if rng.random() < 0.4:
        meta["x"] = rng.choice([1, 1.0, True, "1", None, [1, 2], 0, False])
    if rng.random() < 0.3:
        meta["n"] = {"b": rng.randint(0, 3)}
    return meta


def rand_filter(rng: random.Random):
    g, v = rng.randint(0, 9), rng.randint(0, 500)
    return rng.choice(
        [
            None,
            {},
            {"$or": []},
            {"$and": []},
            {"$not": {}},
            {"g": g},
            {"g": {"$in": [g, (g + 3) % 10, 99]}},
            {"p": {"$lt": v}},
            {"p": {"$gte": v, "$lt": v + 100}},
            {"p": {"$between": [v, v + 50]}},
            {"g": g, "p": {"$lt": v}},
            {"$or": [{"g": g}, {"p": {"$lt": 20}}]},
            {"s": "a"},
            {"x": 1},
            {"x": True},
            {"x": None},
            {"n.b": 1},
            {"$not": {"g": g}},
            {"g": {"$ne": g}},
            {"x": [1, 2]},
            {"$and": [{"g": 1}, {"g": 2}]},
            {"g": {"$exists": True}},
            {"nothing": 1},
        ]
    )


class Workload:
    """A random sequence of every operation that touches versions."""

    def __init__(self, path, kind: str, seed: int) -> None:
        self.path, self.kind = path, kind
        self.rng = random.Random(seed)
        self.nprng = np.random.default_rng(seed)
        self.db = Database(path)
        self.coll = self._create()
        self.snaps: list = []
        self.next_id = 0

    DIM = 8

    def _create(self):
        kw = {}
        if self.kind == "hnsw":
            kw["hnsw"] = HNSWConfig(m=6, ef_construction=12, ef_search=12)
        return self.db.create_collection("c", dim=self.DIM, metric="l2", index=self.kind, **kw)

    def vec(self):
        return self.nprng.normal(size=self.DIM).astype(np.float32)

    def doc_id(self) -> str:
        if self.next_id == 0 or self.rng.random() < 0.3:
            self.next_id += 1
            return f"d{self.next_id}"
        return f"d{self.rng.randint(1, self.next_id)}"

    def step(self) -> None:
        r, c = self.rng.random(), self.coll
        if r < 0.38:
            c.upsert(self.doc_id(), self.vec(), rand_meta(self.rng), text="some words here")
        elif r < 0.50:
            c.delete(f"d{self.rng.randint(1, self.next_id + 1)}")
        elif r < 0.58:
            c.upsert_many(
                {"id": self.doc_id(), "vector": self.vec(), "metadata": rand_meta(self.rng)}
                for _ in range(3)
            )
        elif r < 0.68:
            with c.transaction() as txn:
                txn.upsert(self.doc_id(), self.vec(), rand_meta(self.rng))
                txn.delete(f"d{self.rng.randint(1, self.next_id + 1)}")
                txn.upsert(self.doc_id(), self.vec(), rand_meta(self.rng))
        elif r < 0.71:
            c.erase(f"d{self.rng.randint(1, self.next_id + 1)}")
        elif r < 0.76:
            c.vacuum()
        elif r < 0.78:
            c.rebuild_index()
        elif r < 0.86:
            if len(self.snaps) < 4:
                self.snaps.append(c.snapshot())
        elif r < 0.93:
            if self.snaps:
                self.snaps.pop(self.rng.randrange(len(self.snaps))).close()
        elif r < 0.94:
            self.reopen()
        else:
            c.upsert(self.doc_id(), self.vec(), rand_meta(self.rng))

    def reopen(self) -> None:
        for s in self.snaps:
            s.close()
        self.snaps.clear()
        self.db.close()
        self.db = Database(self.path)
        self.coll = self.db.open_collection("c")

    def seqs(self) -> list[int]:
        cur = self.coll.current_seq
        return [cur, cur, *[s.seq for s in self.snaps], self.rng.randint(0, cur + 1), 0, cur + 5]

    def close(self) -> None:
        for s in self.snaps:
            s.close()
        self.db.close()


@pytest.mark.parametrize("kind", ["flat", "hnsw"])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_fast_keys_equal_reference_after_random_operations(tmp_path, kind, seed):
    w = Workload(tmp_path / "db", kind, seed)
    try:
        for i in range(1, 1501):
            w.step()
            if i % 50 == 0:
                w.coll._check_visibility_arrays()
            if i % 300 == 0 or i == 1500:
                seqs = w.seqs()
                for _ in range(30):
                    assert_same_keys(w.coll, w.rng.choice(seqs), rand_filter(w.rng))
    finally:
        w.close()


def test_check_visibility_arrays_detects_drift(tmp_path):
    db = Database(tmp_path / "db")
    coll = db.create_collection("c", dim=4, index="flat")
    for i in range(5):
        coll.upsert(f"d{i}", np.ones(4, "float32") * (i + 1))
    coll._check_visibility_arrays()
    coll._dead[2] = 1  # as if a ``dead`` were set without telling the arrays
    with pytest.raises(AssertionError):
        coll._check_visibility_arrays()
    coll._dead[2] = coll._versions[2].dead
    coll._check_visibility_arrays()
    coll._versions[1].dead = 99
    with pytest.raises(AssertionError):
        coll._check_visibility_arrays()
    db.close()


def test_versions_stay_in_ascending_key_order(tmp_path):
    """Why ascending order of the array equals the order of the dict walk it replaced."""
    for kind in ("flat", "hnsw"):
        w = Workload(tmp_path / kind, kind, 7)
        try:
            for _ in range(400):
                w.step()
                keys = list(w.coll._versions)
                assert keys == sorted(keys)
        finally:
            w.close()


# ------------------------------------------------------------------ brute force on the flat index
def brute_search(coll, query, k, spec, snap):
    keys = ref_live_keys(coll, snap, spec)
    if keys.size == 0:
        return []
    rows = coll._index.space._data[keys]  # the old fancy-index copy
    dists = kernel.canon_rows(rows, coll._prepare(query), coll.metric)
    order = np.lexsort((keys, dists))[:k]
    return [
        (
            coll._versions[int(keys[i])].doc_id,
            float(score_from_distance(dists[i], coll.metric)).hex(),
        )
        for i in order
    ]


def hits_of(res):
    return [(h.id, float(h.score).hex()) for h in res.hits]


@pytest.mark.parametrize("metric", ["l2", "cosine", "dot"])
@pytest.mark.parametrize("dim", [7, 33, 128])
def test_flat_search_matches_brute_force_bits(tmp_path, metric, dim):
    rng = np.random.default_rng(dim)
    db = Database(tmp_path / "db")
    coll = db.create_collection("c", dim=dim, metric=metric, index="flat", enable_text_index=False)
    n = 3000
    vecs = rng.normal(size=(n, dim)).astype(np.float32)
    coll.upsert_many(
        {"id": f"d{i}", "vector": vecs[i], "metadata": {"g": i % 10, "p": float(i)}}
        for i in range(n)
    )
    queries = rng.normal(size=(8, dim)).astype(np.float32)
    specs = [None, {"g": 3}, {"p": {"$lt": 500}}, {"$or": [{"g": 3}, {"p": {"$lt": 100}}]}]

    def check():
        for q, spec in itertools.product(queries, specs):
            for snap in (None, old):
                seq = coll.current_seq if snap is None else snap.seq
                got = hits_of(coll.search(q, k=10, filter=spec, snapshot=snap))
                assert got == brute_search(coll, q, 10, spec, seq), (spec, snap)

    old = coll.snapshot()
    check()  # every row live: the contiguous view path
    for i in range(0, n, 3):
        coll.delete(f"d{i}")
    for i in range(1, n, 7):
        coll.upsert(f"d{i}", rng.normal(size=dim).astype(np.float32), {"g": i % 10, "p": float(i)})
    check()  # holes, overwrites, an old snapshot
    coll.vacuum()
    old.close()
    old = coll.snapshot()
    check()
    db.close()


# ------------------------------------------------------------------ step 3: exactness
ADVERSARIAL = [
    1, 1.0, True, "1", None, [1, 2], 0, 0.0, -0.0, False, "", "a", 1.5, 2**60, 2.0**60, (1, 2),
    {"a": 1}, [], [1], [True], "true", 10, 11.0, -1,
]  # fmt: skip


def adversarial_meta(rng: random.Random) -> dict:
    meta: dict = {}
    for field in ("x", "y"):
        if rng.random() < 0.85:  # sometimes missing
            meta[field] = rng.choice(ADVERSARIAL)
    if rng.random() < 0.6:
        meta["n"] = {"b": rng.choice(ADVERSARIAL)} if rng.random() < 0.8 else rng.choice([1, "n"])
    meta["id"] = rng.randint(0, 5)
    return meta


def adversarial_filter(rng: random.Random):
    def operand():
        return rng.choice([*ADVERSARIAL, float("nan"), 3, 2.5, "zzz"])

    def clause():
        field = rng.choice(["x", "y", "n.b", "id", "missing"])
        kind = rng.randrange(8)
        if kind == 0:
            return {field: operand()}
        if kind == 1:
            return {field: {"$eq": operand()}}
        if kind == 2:
            return {field: {"$in": [operand() for _ in range(rng.randint(0, 3))]}}
        if kind == 3:
            return {field: {rng.choice(["$gt", "$gte", "$lt", "$lte"]): operand()}}
        if kind == 4:
            return {field: {"$between": [operand(), operand()]}}
        if kind == 5:
            return {
                field: {
                    rng.choice(["$gt", "$gte"]): rng.choice([0, 1, 1.0, True]),
                    rng.choice(["$lt", "$lte"]): rng.choice([2, 10, 11.0]),
                }
            }
        if kind == 6:
            return {field: {rng.choice(["$ne", "$exists", "$nin", "$contains"]): operand()}}
        return {field: {"$eq": operand(), "$gt": operand()}}

    mode = rng.randrange(6)
    if mode == 0:
        return clause()
    if mode == 1:
        return {"$and": [clause(), clause()]}
    if mode == 2:
        return {**clause(), **clause()}
    if mode == 3:
        return {"$or": [clause(), clause()]}
    if mode == 4:
        return {"$not": clause()}
    return {**clause(), "$and": [clause()]}


def exactness_collection(tmp_path, n=300):
    rng = random.Random(5)
    db = Database(tmp_path / "db")
    coll = db.create_collection("c", dim=4, index="flat", enable_text_index=False)
    for i in range(n):
        coll.upsert(f"d{i}", np.full(4, 1.0 + i, "float32"), adversarial_meta(rng))
    for i in range(0, n, 5):  # dead versions stay in the payload index until vacuum
        coll.upsert(f"d{i}", np.full(4, 1.0 + i, "float32"), adversarial_meta(rng))
    return db, coll


@pytest.mark.parametrize("config", ["default", "refused_index", "narrow_fraction"])
def test_predicate_is_skipped_only_when_candidates_are_exactly_the_matches(tmp_path, config):
    db, coll = exactness_collection(tmp_path)
    if config == "refused_index":
        coll._payload.min_distinct_allowed = 0  # a field with any value is "too distinct"
        coll._payload.max_cardinality_ratio = 0.0
    elif config == "narrow_fraction":
        coll.RANGE_NARROW_FRACTION = 0.05
    rng = random.Random(11)
    skipped = checked = 0
    for _ in range(1500):
        spec = adversarial_filter(rng)
        try:
            filt = compile_filter(spec)
        except QueryError:
            continue
        if filt.is_trivial:
            continue
        cands, exact = coll._narrow(filt)
        matches = {k for k, v in coll._versions.items() if filt.predicate(v.metadata)}
        if cands is not None:
            assert matches <= cands, spec  # a candidate set never loses a match
        if exact:
            skipped += 1
            if config == "refused_index":
                assert not filt.equalities or not cands, spec  # ranges have their own index
            assert cands is not None and cands == matches, spec
        checked += 1
        assert_same_keys(coll, coll.current_seq, spec)
    assert checked > 500
    if config == "default":
        assert skipped > 50  # the property is not vacuous
    db.close()


def test_exactness_requires_every_clause_to_be_pure(tmp_path):
    db, coll = exactness_collection(tmp_path)

    def exact(spec):
        return coll._narrow(compile_filter(spec))[1]

    assert exact({"id": 1})
    assert exact({"id": {"$eq": 1.0}})  # 1 == 1.0 == True: one bucket, as the predicate says
    assert exact({"id": True})
    assert exact({"id": {"$in": [1, 2]}, "x": None})
    assert exact({"$and": [{"id": 2}, {"y": 1}]})
    assert exact({"id": {"$gte": 5}})  # a narrow range the sorted index answers
    assert exact({"id": {"$gt": 4, "$lte": 5}})
    assert not exact({"id": {"$gte": 0}})  # more than RANGE_NARROW_FRACTION: left to the predicate
    assert not exact({"id": 5, "x": {"$gte": 0}})  # the range loses to the smaller equality set
    for spec in (
        {"id": float("nan")},  # a dict finds the same NaN object, == never does
        {"id": [1, 2]},  # unhashable operand: the index cannot use it
        {"id": {"a": 1}},
        {"id": (1, 2)},
        {"id": {"$ne": 1}},
        {"id": {"$nin": [1]}},
        {"id": {"$exists": True}},
        {"id": {"$contains": 1}},
        {"id": {"$eq": 1, "$gt": 0}},
        {"id": {"$in": [1, [2]]}},
        {"id": {"$gt": "a"}},
        {"id": {"$between": [1, "a"]}},
        {"$and": [{"id": 1}, {"id": 2}]},  # the index keeps one clause per field
        {"id": 1, "$or": []},  # clauses == 1, yet nothing matches
    ):
        cands, flag = coll._narrow(compile_filter(spec))
        assert not flag or not cands, spec  # "exact" only for the empty set, which is trivially so
    # $or / $not of exact clauses are answered by set algebra (query/index_plan.py): exact, and
    # equal to what the predicate selects
    for spec in ({"$or": [{"id": 1}, {"id": 2}]}, {"$not": {"id": 1}}):
        filt = compile_filter(spec)
        cands, flag = coll._narrow(filt)
        truth = {k for k, v in coll._versions.items() if filt.predicate(v.metadata)}
        assert flag and cands == truth, spec
    db.close()


def test_zero_clause_filters_are_not_always_true(tmp_path):
    """``is_trivial`` (no clauses) is not "accepts everything": ``{"$or": []}`` matches nothing."""
    db = Database(tmp_path / "db")
    coll = db.create_collection("c", dim=4, index="flat", enable_text_index=False)
    for i in range(4):
        coll.upsert(f"d{i}", np.full(4, 1.0 + i, "float32"))
    q = np.ones(4, "float32")
    assert coll.search(q, k=3, filter={"$or": []}).hits == []
    assert len(coll.search(q, k=3, filter={"$and": []}).hits) == 3
    assert coll.search(q, k=3, filter={"$not": {}}).hits == []
    assert len(coll.search(q, k=3, filter={"$or": [{}]}).hits) == 3
    db.close()


# ------------------------------------------------------------------ cache
def test_write_between_identical_queries_changes_the_second_answer(tmp_path):
    db = Database(tmp_path / "db")
    coll = db.create_collection("c", dim=4, metric="l2", index="flat", enable_text_index=False)
    for i in range(6):
        coll.upsert(f"d{i}", np.full(4, 1.0 + i, "float32"), {"g": i % 2})
    q = np.full(4, 1.0, "float32")
    first = coll.search(q, k=3).ids()
    assert coll.search(q, k=3).ids() == first  # warm: second one is served from the cache
    coll.upsert("near", np.full(4, 1.01, "float32"), {"g": 1})
    assert coll.search(q, k=3).ids() == ["d0", "near", "d1"]
    coll.delete("d0")
    assert coll.search(q, k=3).ids() == ["near", "d1", "d2"]
    coll.upsert("d1", np.full(4, 50.0, "float32"))  # overwrite: old key dies, new key is born
    assert coll.search(q, k=3).ids() == ["near", "d2", "d3"]
    n_keys = len(coll._live_keys(coll.current_seq, None, None, filt=compile_filter(None)))
    assert n_keys == len(coll) == 6
    # transactions and bulk writes invalidate too
    with coll.transaction() as txn:
        txn.upsert("t", np.full(4, 1.001, "float32"))
        txn.delete("near")
    assert coll.search(q, k=2).ids() == ["t", "d2"]
    coll.upsert_many([{"id": "u", "vector": np.full(4, 1.0, "float32")}])
    assert coll.search(q, k=1).ids() == ["u"]
    coll.vacuum()
    assert coll.search(q, k=2).ids() == ["u", "t"]
    coll.erase("u")
    assert coll.search(q, k=2).ids() == ["t", "d2"]
    coll.rebuild_index()
    assert coll.search(q, k=2).ids() == ["t", "d2"]
    coll._check_visibility_arrays()
    db.close()


def test_returned_key_arrays_are_read_only(tmp_path):
    db = Database(tmp_path / "db")
    coll = db.create_collection("c", dim=4, index="flat", enable_text_index=False)
    for i in range(20):
        coll.upsert(f"d{i}", np.full(4, 1.0 + i, "float32"), {"g": i % 3, "p": float(i)})
    for spec in (None, {"g": 1}, {"p": {"$lt": 5}}, {"$or": [{"g": 1}, {"p": 3}]}, {"$or": []}):
        keys = fast_live_keys(coll, coll.current_seq, spec)
        assert not keys.flags.writeable
        with pytest.raises(ValueError):
            keys[:] = 0
    # the cached array is handed out again; a failed write cannot have damaged it
    again = fast_live_keys(coll, coll.current_seq, None)
    assert again.tolist() == list(range(20))
    assert fast_live_keys(coll, coll.current_seq, None) is again
    db.close()


def test_snapshots_keep_old_data_while_latest_sees_new(tmp_path):
    rng = np.random.default_rng(0)
    pyrng = random.Random(0)
    db = Database(tmp_path / "db")
    coll = db.create_collection("c", dim=6, metric="l2", index="flat", enable_text_index=False)
    model: dict[str, np.ndarray] = {}
    views: list[tuple[object, dict[str, np.ndarray]]] = []

    def expected(state, q, k=5):
        ids = sorted(state)
        if not ids:
            return []
        rows = np.stack([state[i] for i in ids])
        d = np.einsum("ij,ij->i", rows - q, rows - q, dtype=np.float32)
        order = np.argsort(d, kind="stable")[:k]
        return [ids[i] for i in order]

    for rnd in range(200):
        snap = coll.snapshot()
        views.append((snap, dict(model)))
        doc = f"d{pyrng.randint(0, 40)}"
        if pyrng.random() < 0.3 and doc in model:
            coll.delete(doc)
            del model[doc]
        else:
            v = rng.normal(size=6).astype(np.float32)
            coll.upsert(doc, v, {"r": rnd})
            model[doc] = v
        q = rng.normal(size=6).astype(np.float32)
        assert coll.search(q, k=5).ids() == expected(model, q)
        for old_snap, old_state in pyrng.sample(views, min(3, len(views))):
            assert coll.search(q, k=5, snapshot=old_snap).ids() == expected(old_state, q)
        if len(views) > 12:
            views.pop(pyrng.randrange(len(views)))[0].close()
        if rnd % 50 == 49:
            coll.vacuum()  # reclaims only what no open snapshot can see
    for s, _ in views:
        s.close()
    db.close()


# ------------------------------------------------------------------ concurrency
@pytest.mark.parametrize("kind", ["flat", "hnsw"])
def test_concurrent_readers_and_a_writer(tmp_path, kind):
    dim = 8
    rng = np.random.default_rng(3)
    db = Database(tmp_path / "db")
    kw = {"hnsw": HNSWConfig(m=6, ef_construction=12, ef_search=16)} if kind == "hnsw" else {}
    coll = db.create_collection("c", dim=dim, metric="l2", index=kind, **kw)
    written: set[str] = set()
    base = 300  # above the planner's small-collection sample so readers never walk a live dict
    coll.upsert_many(
        {
            "id": f"b{i}",
            "vector": rng.normal(size=dim).astype(np.float32),
            "metadata": {"g": i % 10, "p": float(i)},
            "text": f"w{i % 7} w{i % 11}",
        }
        for i in range(base)
    )
    written.update(f"b{i}" for i in range(base))
    errors: list[BaseException] = []
    stop = threading.Event()
    searches = [0]
    filters = [None, {"g": 3}, {"p": {"$lt": 100}}, {"$or": [{"g": 1}, {"p": {"$lt": 20}}]}]

    def writer():
        wr = np.random.default_rng(99)
        n = 0
        try:
            while not stop.is_set():
                n += 1
                doc = f"w{n % 150}"
                written.add(doc)  # recorded before the write: a reader may see it at once
                coll.upsert(
                    doc, wr.normal(size=dim).astype(np.float32), {"g": n % 10, "p": float(n)}
                )
                if n % 5 == 0:
                    coll.delete(f"w{(n * 7) % 150}")
        except BaseException as exc:  # noqa: BLE001 - reported by the main thread
            errors.append(exc)

    def reader(seed):
        rr = np.random.default_rng(seed)
        try:
            while not stop.is_set():
                q = rr.normal(size=dim).astype(np.float32)
                spec = filters[int(rr.integers(len(filters)))]
                text = "w3 w5" if rr.random() < 0.3 else None
                res = coll.search(q, k=10, filter=spec, text=text)
                scores = [h.score for h in res.hits]
                assert scores == sorted(scores, reverse=True)
                assert len({h.id for h in res.hits}) == len(res.hits)
                for h in res.hits:
                    assert h.id in written
                searches[0] += 1
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=reader, args=(s,)) for s in range(4)]
    threads.append(threading.Thread(target=writer))
    for t in threads:
        t.start()
    time.sleep(2.0)
    stop.set()
    for t in threads:
        t.join(timeout=30)
    assert not errors, errors[:3]
    assert searches[0] > 20
    coll._check_visibility_arrays()
    db.close()


def test_stored_metadata_is_not_aliased_with_callers_or_hits(tmp_path):
    from annex import Database

    coll = Database(tmp_path / "alias").create_collection("m", dim=2, index="flat", metric="l2")
    meta = {"g": 1, "n": {"x": 1}}
    coll.upsert("a", [0, 0], metadata=meta)
    meta["g"] = 2
    meta["n"]["x"] = 9
    assert coll.get("a").metadata == {"g": 1, "n": {"x": 1}}
    for hit in (coll.get("a"), coll.search([0, 0], k=1).hits[0]):
        hit.metadata["g"] = 7
        hit.metadata["n"]["x"] = 5
    assert coll.get("a").metadata == {"g": 1, "n": {"x": 1}}
    assert [h.id for h in coll.search([0, 0], k=1, filter={"g": 1}).hits] == ["a"]
    assert coll.search([0, 0], k=1, filter={"g": 7}).hits == []


# ------------------------------------------------------------------ masks brought up to date, keys from arrays
def ref_mask(coll, seq: int, size: int) -> np.ndarray:
    return np.array(
        [(v := coll._versions.get(k)) is not None and v.visible_at(seq) for k in range(size)],
        dtype=bool,
    )


def conjunction(rng: random.Random):
    g, v = rng.randint(0, 9), rng.randint(0, 500)
    return rng.choice(
        [
            {"g": g, "s": "a"},
            {"g": {"$in": [g, (g + 1) % 10]}, "s": "a", "p": {"$between": [v, v + 90]}},
            {"x": {"$in": [1, True, 0]}},
            {"s": "b", "x": None},
        ]
    )


@pytest.mark.parametrize("kind", ["flat", "hnsw"])
@pytest.mark.parametrize("seed", [4, 5])
def test_updated_masks_and_key_arrays_change_no_answer(tmp_path, monkeypatch, kind, seed):
    """After any history: the mask is the one a pass over the versions gives, the candidate arrays are the candidate
    sets, and searches (with their certificates, on the flat index) answer as without either shortcut."""
    updated = [0]
    real = db_module._patched_mask

    def counting(*args):
        mask = real(*args)
        updated[0] += mask is not None
        return mask

    monkeypatch.setattr(db_module, "_patched_mask", counting)
    w = Workload(tmp_path / "db", kind, seed)
    held: list = []  # views a reader could still be using, with what they said
    try:
        for i in range(1, 1201):
            w.step()
            if i % 3:
                continue
            coll, rng = w.coll, w.rng
            view = coll._live_view(rng.choice(w.seqs()))
            assert np.array_equal(view.mask, ref_mask(coll, view.snap, len(view.mask))), i
            held = [*held[-8:], (view, view.mask.copy())]
            assert all(np.array_equal(v.mask, was) for v, was in held), i

            spec = conjunction(rng) if rng.random() < 0.5 else rand_filter(rng)
            filt = compile_filter(spec)
            if not filt.is_trivial and not filt.has_boolean:
                keys, exact = coll._narrow(filt, arrays=True)
                cands, same = coll._narrow(filt)
                assert exact == same, spec
                if cands is None:
                    assert keys is None, spec
                else:
                    assert keys.tolist() == sorted(cands), spec
                    snap = rng.choice(w.seqs())
                    want = ref_live_keys(coll, snap, spec)
                    got = coll._live_keys(snap, None, keys, filt=filt, exact=exact)
                    assert got.tolist() == want.tolist(), (snap, spec)
                    if exact:
                        allow = coll._visibility(snap, filt, keys)
                        top = max(coll._versions, default=0) + 40
                        assert [k for k in range(top) if allow(k)] == want.tolist(), (snap, spec)

            if i % 15:
                continue
            q, snap_of = w.vec(), rng.choice([None, *w.snaps])
            text = rng.choice([None, "some words"])

            def answer(coll=coll, q=q, spec=spec, text=text, snapshot=snap_of):
                res = coll.search(
                    q,
                    k=7,
                    filter=spec,
                    text=text,
                    snapshot=snapshot,
                    certify=kind == "flat",
                )
                hits = [(h.id, h.score, h.version) for h in res.hits]
                return hits, res.candidates_scanned, res.plan, res.certificate

            got = answer()
            with monkeypatch.context() as plain:
                narrow = coll._narrow
                plain.setattr(coll, "_narrow", lambda filt, arrays=False, f=narrow: f(filt))
                plain.setattr(db_module, "_patched_mask", lambda *args: None)
                coll._live_cache = None
                assert got == answer(), (i, spec, text)
        assert updated[0] > 100  # the property is not vacuous
    finally:
        w.close()


def test_the_write_log_is_bounded_and_masks_stay_right_across_a_new_one(tmp_path):
    with Database(tmp_path / "db") as db:
        coll = db.create_collection("c", dim=2, index="flat", metric="l2")
        rows = [{"id": f"d{i}", "vector": [i, 0]} for i in range(700)]
        coll.upsert_many(rows)
        with coll.snapshot() as old:
            for step in (1, 5, 40, 700, 700):
                coll.upsert_many(rows[:step])
                for seq in (coll.current_seq, old.seq, coll.current_seq):
                    view = coll._live_view(seq)
                    assert np.array_equal(view.mask, ref_mask(coll, seq, len(view.mask)))
            assert len(coll._vis_log[1]) <= max(1024, coll._vis[2] >> 4)


def test_pinned_readers_see_their_own_mask_while_a_writer_works(tmp_path):
    with Database(tmp_path / "db") as db:
        coll = db.create_collection("c", dim=2, index="flat", metric="l2")
        coll.upsert_many({"id": f"d{i}", "vector": [i, 0]} for i in range(3000))
        stop = threading.Event()
        errors: list[BaseException] = []
        reads = [0]

        def writer():
            rng = random.Random(0)
            try:
                while not stop.is_set():
                    doc = f"d{rng.randrange(3500)}"
                    if rng.random() < 0.3:
                        coll.delete(doc)
                    else:
                        coll.upsert(doc, [1, 0])
                    if rng.random() < 0.01:
                        coll.vacuum()
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        def reader():
            try:
                while not stop.is_set():
                    with coll.snapshot() as snap:
                        with coll._lock:
                            want = [k for k, v in coll._versions.items() if v.visible_at(snap.seq)]
                        for _ in range(3):
                            view = coll._live_view(snap.seq)
                            assert np.flatnonzero(view.mask).tolist() == want
                        reads[0] += 1
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=reader) for _ in range(3)]
        threads.append(threading.Thread(target=writer))
        for t in threads:
            t.start()
        time.sleep(2.0)
        stop.set()
        for t in threads:
            t.join(timeout=30)
        assert not errors, errors[:3]
        assert reads[0] > 20


class _Counted(np.ndarray):
    """Records the longest array any NumPy operation on it was given."""

    longest = 0

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        _Counted.longest = max(
            _Counted.longest, *(a.size for a in inputs if isinstance(a, np.ndarray))
        )
        plain = [a.view(np.ndarray) if isinstance(a, _Counted) else a for a in inputs]
        return getattr(ufunc, method)(*plain, **kwargs)


def test_the_mask_after_a_write_looks_at_the_written_keys_only(tmp_path):
    with Database(tmp_path / "db") as db:
        coll = db.create_collection("c", dim=2, index="flat", metric="l2")
        coll.upsert_many({"id": f"d{i}", "vector": [i, 0]} for i in range(20_000))
        coll._live_view(coll.current_seq)
        coll.upsert("d1", [1, 1])
        coll.delete("d2")
        born, dead, *rest = coll._vis
        coll._vis = (born.view(_Counted), dead.view(_Counted), *rest)
        _Counted.longest = 0
        view = coll._live_view(coll.current_seq)
        assert _Counted.longest < 100
        assert np.array_equal(view.mask, ref_mask(coll, coll.current_seq, len(view.mask)))


def test_cached_postings_follow_writes_vacuum_and_erasure(tmp_path):
    with Database(tmp_path / "db") as db:
        coll = db.create_collection("c", dim=2, index="flat", metric="l2")
        coll.upsert_many(
            {"id": f"d{i}", "vector": [i, 0], "metadata": {"g": i % 2}} for i in range(40)
        )
        filt = compile_filter({"g": 1})

        def check():
            keys, exact = coll._narrow(filt, arrays=True)
            want = sorted(k for k, v in coll._versions.items() if v.metadata["g"] == 1)
            assert exact and keys.tolist() == want

        check()
        coll.upsert("d1", [1, 1], {"g": 1})
        coll.upsert("new", [2, 1], {"g": 1})
        check()
        coll.delete("d3")
        assert coll.vacuum() > 0
        check()
        coll.erase("d5")
        check()


@pytest.mark.parametrize(
    "spec",
    [
        {"g": {"$in": [1, True]}},
        {"g": {"$in": [1, 2]}},
        {"g": 1, "s": 1},
        {"$or": [{"g": 1}, {"g": 2}]},
        {"$not": {"g": 2}},
    ],
)
def test_a_write_between_two_posting_reads_leaves_one_state(tmp_path, spec):
    """``1`` and ``True`` share a bucket: read before and after a write, its two arrays counted every key twice."""
    with Database(tmp_path / "db") as db:
        coll = db.create_collection("c", dim=2, index="flat", metric="l2")
        for i in range(6):
            coll.upsert(f"d{i}", [i, 0], {"g": 1 + i % 2, "s": 1})
        coll.search([0, 0], k=9, filter=spec)

        def write():
            coll.upsert("one", [9, 9], {"g": 1, "s": 1})
            coll.upsert("two", [9, 9], {"g": 2, "s": 1})

        class WritesAfterTheFirstRead(dict):
            reads = 0

            def get(self, key, default=None):
                found = super().get(key, default)
                self.reads += 1
                if self.reads == 1:
                    write()
                return found

        field = next((f for f in spec if not f.startswith("$")), "g")
        cached = coll._payload._postings
        cached[field] = WritesAfterTheFirstRead(cached[field])
        res = coll.search([0, 0], k=9, filter=spec, certify=True)
        assert cached[field].reads > 1
        ids = [h.id for h in res.hits]
        assert len(ids) == len(set(ids))
        assert coll.verify(res.certificate, [0, 0])["ok"]
        filt = compile_filter(spec)
        matches = [k for k, v in coll._versions.items() if filt.predicate(v.metadata)]
        # the query pinned its snapshot before the write; what it counted is the index after all of it
        assert res.plan["payload_candidates"] == len(matches)


def test_a_write_appends_to_a_cached_posting_without_copying_it(tmp_path):
    with Database(tmp_path / "db") as db:
        coll = db.create_collection("c", dim=2, index="flat", metric="l2")
        coll.upsert_many(
            {"id": f"d{i}", "vector": [i, 0], "metadata": {"g": 1}} for i in range(100)
        )

        def postings():
            return coll._payload.postings("g", [1])

        coll.search([0, 0], k=1, filter={"g": 1})
        coll.upsert("a", [1, 1], {"g": 1})  # makes the spare room
        held, was = postings(), postings().tolist()
        coll.upsert("b", [1, 1], {"g": 1})
        assert np.shares_memory(held, postings())
        assert held.tolist() == was
        assert postings().tolist() == [*was, max(coll._versions)]


def test_a_filtered_search_copies_no_payload_bucket_into_a_set(tmp_path, monkeypatch):
    with Database(tmp_path / "db") as db:
        coll = db.create_collection("c", dim=2, index="flat", metric="l2")
        coll.upsert_many(
            {"id": f"d{i}", "vector": [i, 0], "metadata": {"g": i % 4, "s": i % 3, "n": i % 100}}
            for i in range(3000)
        )

        def refuse(*args):
            raise AssertionError("a set of keys was built")

        monkeypatch.setattr(PayloadIndex, "lookup", refuse)
        monkeypatch.setattr(PayloadIndex, "range_keys", refuse)
        for spec in ({"g": 1}, {"g": {"$in": [1, 2]}}, {"g": 1, "s": 2}, {"n": {"$lt": 10}}):
            for x in (-1, -2):
                coll.upsert(f"new{x}", [x, 0], {"g": 1, "s": 2, "n": 5})
                res = coll.search([x, 0], k=1, filter=spec)
                assert [h.id for h in res.hits] == [f"new{x}"], spec
            keys, exact = coll._narrow(compile_filter(spec), arrays=True)
            assert exact
            # a narrow range leaves writers nothing more to keep up to date
            assert not coll._payload.has_key_array("n")
            # and the graph walk is handed an array, not a Python call per node
            assert coll._visibility(coll.current_seq, compile_filter(spec), keys).mask.any()


def year_filter(rng: random.Random) -> dict:
    """Ranges over a field whose numbers a column holds, alone and beside what it cannot answer."""
    lo = rng.randint(0, 90)
    span = {"year": {"$gte": lo, "$lt": lo + rng.choice([1, 10, 80])}}
    other = rand_tree(rng, 1)
    many = {"$or": [{"year": rng.randint(0, 99)} for _ in range(40)] + [other]}
    return rng.choice([span, {**other, **span}, {"$or": [span, other]}, {"$not": span}, many])


@pytest.mark.parametrize("kind", ["flat", "hnsw"])
@pytest.mark.parametrize("seed", [6, 7])
def test_filters_answered_from_the_index_are_the_predicate_applied_to_every_version(
    tmp_path, monkeypatch, kind, seed
):
    rng, nprng = random.Random(seed), np.random.default_rng(seed)
    vector = lambda: nprng.normal(size=4).astype(np.float32)  # noqa: E731
    kw = {"hnsw": HNSWConfig(m=6, ef_construction=12, ef_search=12)} if kind == "hnsw" else {}

    def meta():
        year = rng.choice([rng.randint(0, 99), rng.randint(0, 99) + 0.5, True, None, "7"])
        return {**adv_meta(rng), **({"year": year} if rng.random() < 0.9 else {})}

    with Database(tmp_path / "db") as db:
        coll = db.create_collection("c", dim=4, metric="l2", index=kind, **kw)
        coll.planner.small_collection_threshold = 20
        coll.upsert_many(
            {"id": f"d{i}", "vector": vector(), "metadata": meta()} for i in range(500)
        )
        held: list = []
        for step in range(600):
            roll, doc = rng.random(), f"d{rng.randrange(700)}"
            if roll < 0.55:
                coll.upsert(doc, vector(), meta())
            elif roll < 0.75:
                coll.delete(doc)
            elif roll < 0.8:
                held.append(coll.snapshot())
                if len(held) > 3:
                    held.pop(0).close()
            elif roll < 0.83:
                coll.vacuum()
            elif roll < 0.835:
                coll.erase(doc)
            if step % 4:
                continue
            spec = year_filter(rng) if rng.random() < 0.5 else rand_tree(rng, 3)
            snapshot = rng.choice([None, *held])
            q = vector()

            def answer(k=10, q=q, spec=spec, snapshot=snapshot):
                certify = kind == "flat" and k == 10 and "nan" not in repr(spec)  # JSON has no NaN
                res = coll.search(q, k=k, filter=spec, snapshot=snapshot, certify=certify)
                hits = [(h.id, h.score, h.version) for h in res.hits]
                return hits, res.candidates_scanned, res.plan, res.certificate

            if kind == "flat":
                snap = coll.current_seq if snapshot is None else snapshot.seq
                filt = compile_filter(spec)
                want = {
                    v.doc_id
                    for v in coll._versions.values()
                    if v.visible_at(snap) and filt.predicate(v.metadata)
                }
                assert {hit[0] for hit in answer(k=10_000)[0]} == want, (step, spec)
            got = answer()
            with monkeypatch.context() as plain:
                narrow = coll._narrow
                plain.setattr(coll, "_narrow", lambda filt, arrays=False, f=narrow: f(filt))
                plain.setattr(db_module, "index_mask", lambda *a, **kw: (None, False))
                assert got == answer(), (step, spec)
        for snapshot in held:
            snapshot.close()


def test_filters_the_index_can_answer_cost_no_python_work_per_candidate(tmp_path, monkeypatch):
    calls = [0]
    real = db_module.compile_filter

    def counting(spec):
        filt = real(spec)
        inner = filt.predicate

        def predicate(meta):
            calls[0] += 1
            return inner(meta)

        filt.predicate = predicate
        return filt

    def refuse(*args):
        raise AssertionError("keys were read one at a time")

    with Database(tmp_path / "db") as db:
        coll = db.create_collection("c", dim=2, index="flat", metric="l2")
        coll.upsert_many(
            {"id": f"d{i}", "vector": [i, 0], "metadata": {"g": i % 4, "n": i % 100}}
            for i in range(3000)
        )
        monkeypatch.setattr(db_module, "compile_filter", counting)
        for spec in (
            {"n": {"$lt": 60}},
            {"g": 1, "n": {"$lt": 60}},
            {"g": {"$ne": 1}},
            {"g": 1, "n": {"$nin": [1, 2]}},
            {"$or": [{"g": 1}, {"n": {"$lt": 60}}]},
        ):
            calls[0] = 0
            res = coll.search([0, 0], k=3, filter=spec)
            assert len(res.hits) == 3 and calls[0] <= coll.SAMPLE_SIZE, (spec, calls[0])
        # exact candidates of a range, $or or $not are made from columns and arrays
        monkeypatch.setattr(PayloadIndex, "lookup", refuse)
        monkeypatch.setattr(PayloadIndex, "range_keys", refuse)
        monkeypatch.setattr(payload_module, "_KEY_OF_PAIR", refuse)
        for spec in (
            {"n": {"$lt": 10}},
            {"$or": [{"g": 1}, {"g": 2}]},
            {"$not": {"g": 1}},
            {"g": 1, "$not": {"n": {"$lt": 10}}},
        ):
            assert len(coll.search([0, 0], k=3, filter=spec).hits) == 3, spec
