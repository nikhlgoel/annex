"""Index-set algebra for boolean filters must be a superset of the matches, and exact only when
it is the match set.  Every check compares against the predicate, applied to every stored version
(overwritten and deleted ones included, as ``_versions`` keeps them until vacuum)."""

from __future__ import annotations

import random

import numpy as np
import pytest

from annex import Database
from annex.query import index_plan
from annex.query.filter import compile_filter
from annex.query.index_plan import index_set

INF = float("inf")
NAN = float("nan")
MISSING = object()  # sentinel: leave the field out of the metadata

# ------------------------------------------------------------------ adversarial data
ADV_G = [
    1,
    1.0,
    True,
    "1",
    None,
    MISSING,
    [1, 2],
    {"a": 1},
    2**60 + 1,
    -0.0,
    0,
    2.5,
    3,
    "x",
    False,
    2**60,
    7,
]
ADV_P = [0, -0.0, 1.5, 100, 99.9, True, "p", None, 2**60, [5], 7, 3, 2.0, 50]
ADV_S = ["a", "ab", "b", "1", None, MISSING, 1, "abc"]
ADV_X = [1, 1.0, True, "1", None, MISSING, [1, 2], {"a": 1}, 0, -0.0, 2]  # nested.x
ADV_TAGS = [["a", "b"], ["1"], [1], "a", None, MISSING, [1, 2], [], ["ab"]]


def adv_meta(rng: random.Random) -> dict:
    meta: dict = {}
    for name, pool in (("g", ADV_G), ("p", ADV_P), ("s", ADV_S), ("tags", ADV_TAGS)):
        value = rng.choice(pool)
        if value is not MISSING:
            meta[name] = value
    roll = rng.random()
    if roll < 0.15:
        meta["nested"] = 5  # a path through a non-dict
    elif roll < 0.9:
        x = rng.choice(ADV_X)
        meta["nested"] = {} if x is MISSING else {"x": x}
    return meta


# ------------------------------------------------------------------ random filters
OPERANDS = [
    0,
    1,
    2,
    3,
    7,
    1.0,
    2.5,
    -0.0,
    True,
    False,
    "a",
    "1",
    "b",
    "p",
    None,
    2**60,
    2**60 + 1,
    [1, 2],
    {"a": 1},
    [5],
    NAN,
    "x",
]
NUM_OPERANDS = [0, 1, 2, 3, 2.5, -0.0, 7, 100, 2**60, NAN, "a", None]
NUM_NO_BOOL = [0, 1, 2, 3, 2.5, -0.0, 7, 100, 2**60]
FIELDS = ["g", "p", "s", "nested.x", "tags"]


def rand_leaf(rng: random.Random, *, bool_bounds: bool = True) -> dict:
    field = rng.choice(FIELDS)
    nums = NUM_OPERANDS if bool_bounds else NUM_NO_BOOL
    kind = rng.randrange(9)
    if kind == 0:
        return {field: rng.choice(OPERANDS)}
    if kind == 1:
        return {field: {"$eq": rng.choice(OPERANDS)}}
    if kind == 2:
        return {field: {"$in": rng.sample(OPERANDS, rng.randint(0, 3))}}
    if kind == 3:
        return {field: {rng.choice(["$gt", "$gte", "$lt", "$lte"]): rng.choice(nums)}}
    if kind == 4:
        return {field: {"$between": [rng.choice(nums), rng.choice(nums)]}}
    if kind == 5:
        return {field: {"$ne": rng.choice(OPERANDS)}}
    if kind == 6:
        return {field: {"$nin": rng.sample(OPERANDS, rng.randint(0, 3))}}
    if kind == 7:
        return {field: {"$exists": rng.random() < 0.5}}
    if rng.random() < 0.5:
        return {field: {"$contains": rng.choice(OPERANDS)}}
    return {field: {"$regex": rng.choice(["a", "^1", "b$", "p|x", ""])}}


def rand_tree(rng: random.Random, depth: int) -> dict:
    if depth == 0 or rng.random() < 0.35:
        leaf = rand_leaf(rng)
        if rng.random() < 0.1:  # two clauses in one dict: an implicit AND
            leaf = {**leaf, **rand_leaf(rng)}
        return leaf
    count = rng.randint(0, 4)
    roll = rng.random()
    if roll < 0.4:
        return {"$and": [rand_tree(rng, depth - 1) for _ in range(count)]}
    if roll < 0.75:
        return {"$or": [rand_tree(rng, depth - 1) for _ in range(count)]}
    if rng.random() < 0.5:
        return {"$not": {"$and": [rand_tree(rng, depth - 1) for _ in range(count)]}}
    return {"$not": rand_tree(rng, depth - 1)}


# ------------------------------------------------------------------ collections
def open_collection(tmp_path, name: str):
    db = Database(tmp_path / name)
    coll = db.create_collection("c", dim=4, metric="l2", index="flat", enable_text_index=False)
    return db, coll


def vec(rng: np.random.Generator) -> np.ndarray:
    return rng.normal(size=4).astype(np.float32)


def truth_of(coll, filt) -> set[int]:
    return {key for key, ver in coll._versions.items() if filt.predicate(ver.metadata)}


def check_one(coll, spec, range_limit: float) -> str:
    """Assert the invariant for one filter; return ``none``, ``inexact`` or ``exact``."""
    filt = compile_filter(spec)
    truth = truth_of(coll, filt)
    got, exact = index_set(filt.tree, coll._payload, coll._versions, range_limit=range_limit)
    if got is None:
        assert not exact, (spec, "exact without a set")
        return "none"
    assert truth <= got, (spec, range_limit, sorted(truth - got)[:5])
    if exact:
        assert got == truth, (spec, range_limit, sorted(got ^ truth)[:5])
        return "exact"
    return "inexact"


def run_property(tmp_path, seed: int, trees: int, *, refuse_some: bool = False) -> dict:
    rng = random.Random(seed)
    nprng = np.random.default_rng(seed)
    db, coll = open_collection(tmp_path, f"db{seed}")
    if refuse_some:  # make low-cardinality fields refused, so the None path is exercised too
        coll._payload.min_distinct_allowed = 5
        coll._payload.max_cardinality_ratio = 0.01
    try:
        n_docs = 300
        for i in range(150):
            coll.upsert(f"d{i}", vec(nprng), adv_meta(rng))
        for _ in range(20):  # build some payload indexes before the later writes
            check_one(coll, rand_tree(rng, 4), INF)
        for i in range(150, n_docs):
            coll.upsert(f"d{i}", vec(nprng), adv_meta(rng))
        for _ in range(60):  # overwrite: the old version stays in _versions, dead
            coll.upsert(f"d{rng.randrange(n_docs)}", vec(nprng), adv_meta(rng))
        for _ in range(30):
            coll.delete(f"d{rng.randrange(n_docs)}")
        assert len(coll._versions) > n_docs  # overwritten versions are present

        counts = {"none": 0, "inexact": 0, "exact": 0}
        for _ in range(trees):
            spec = rand_tree(rng, 4)
            limit = rng.choice([0, 0.3 * len(coll._versions), INF])
            counts[check_one(coll, spec, limit)] += 1
        return counts
    finally:
        db.close()


# ------------------------------------------------------------------ 1. randomized property
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_random_boolean_trees_are_superset_and_exact_only_when_equal(tmp_path, seed):
    counts = run_property(tmp_path, seed, 400, refuse_some=seed == 3)
    print(f"seed {seed}: {counts}")
    assert counts["exact"] > 50, counts
    assert counts["exact"] + counts["inexact"] > 50, counts  # the superset branch is exercised


# ------------------------------------------------------------------ shared small collection
ROWS = [
    {"g": 3, "p": 10.0, "s": "a"},
    {"g": 3, "p": 500.0, "s": "b"},
    {"g": 1, "p": 50.0, "s": "ab"},
    {"g": 1.0, "p": 99.0, "s": None},
    {"g": True, "p": 120.0},
    {"g": [1, 2], "p": -0.0, "s": "1"},
    {"g": None, "p": 5.0, "s": 1},
    {"p": 1.0, "s": "b"},
    {"g": 2**60, "p": 0.0, "s": "c"},
    {"g": 7, "p": 200.0, "nested": {"x": 1}},
]


@pytest.fixture
def small(tmp_path):
    db, coll = open_collection(tmp_path, "small")
    for i, meta in enumerate(ROWS):
        coll.upsert(f"d{i}", np.ones(4, np.float32) * (i + 1), meta)
    coll.upsert("d1", np.ones(4, np.float32), {"g": 9, "p": 1.0})  # overwrite
    coll.delete("d2")
    yield coll
    db.close()


@pytest.mark.parametrize(
    "spec",
    [
        {"$not": {"s": {"$regex": "a"}}},
        {"$not": {"g": [1, 2]}},
        {"$not": {"g": {"$ne": 3}}},
        {"$not": {"g": NAN}},
        {"$or": [{"g": 3}, {"s": {"$regex": "a"}}]},
        {"$or": [{"g": 3}, {"g": [1, 2]}]},
        {"$or": [{"g": 3}, {"p": {"$gt": "x"}}]},
        {"g": {"$in": [NAN]}},
    ],
)
def test_opaque_branch_under_not_or_gives_no_set(small, spec):
    got, exact = index_set(
        compile_filter(spec).tree, small._payload, small._versions, range_limit=INF
    )
    assert (got, exact) == (None, False)
    assert check_one(small, spec, INF) == "none"


def test_empty_or_and_not_empty_match_nothing(small):
    assert index_set(
        compile_filter({"$or": []}).tree, small._payload, small._versions, range_limit=INF
    ) == (set(), True)
    assert index_set(
        compile_filter({"$not": {}}).tree, small._payload, small._versions, range_limit=INF
    ) == (set(), True)
    for spec in ({"$or": []}, {"$not": {}}):
        assert not any(compile_filter(spec).predicate(v.metadata) for v in small._versions.values())


def test_empty_and_is_everything_and_contradiction_is_empty(small):
    assert index_set(
        compile_filter({"$and": []}).tree, small._payload, small._versions, range_limit=INF
    ) == (set(small._versions), True)
    spec = {"$and": [{"g": 1}, {"g": 2}]}
    assert index_set(
        compile_filter(spec).tree, small._payload, small._versions, range_limit=INF
    ) == (set(), True)
    assert check_one(small, spec, INF) == "exact"


def test_exact_not_is_complemented(small):
    spec = {"$not": {"$or": [{"g": 3}, {"p": {"$lt": 100}}]}}
    got, exact = index_set(
        compile_filter(spec).tree, small._payload, small._versions, range_limit=INF
    )
    assert exact and got == truth_of(small, compile_filter(spec))
    assert got is not None and got  # the fixture has keys that match


def test_range_limit_zero_leaves_ranges_to_the_predicate(small):
    spec = {"$or": [{"p": {"$lt": 100}}, {"g": 3}]}
    assert index_set(compile_filter(spec).tree, small._payload, small._versions, range_limit=0) == (
        None,
        False,
    )


def test_tree_shapes_of_compiled_filters():
    f = compile_filter
    assert f({"g": 3}).tree == ("eq", "g", (3,), True)
    assert f({"g": {"$in": [1, 2]}}).tree == ("eq", "g", (1, 2), True)
    assert f({"p": {"$gt": 1, "$lt": 5}}).tree == ("range", "p", (1, False, 5, False), True)
    assert f({"p": {"$between": [1, 5]}}).tree == ("range", "p", (1, True, 5, True), True)
    assert f({"p": {"$gte": True}}).tree == ("range", "p", (True, True, None, True), False)
    assert f({"g": [1, 2]}).tree == ("opaque",)
    assert f({"g": NAN}).tree == ("opaque",)
    assert f({"g": {"$ne": 1}}).tree == ("except", "g", (1,))
    assert f({"g": {"$nin": [1, "a"]}}).tree == ("except", "g", (1, "a"))
    assert f({"g": {"$ne": [1]}}).tree == ("opaque",)
    assert f({"s": {"$gt": "a"}}).tree == ("opaque",)
    assert f({"$not": {}}).tree == ("not", ("and", ()))
    assert f({"$or": []}).tree == ("or", ())
    assert f({"$or": [{"g": 3}, {"p": {"$lt": 100}}]}).tree == (
        "or",
        (("eq", "g", (3,), True), ("range", "p", (None, True, 100, False), True)),
    )
    assert f({"p": {"$gt": 1, "$ne": 3}}).tree == (
        "and",
        (("except", "p", (3,)), ("range", "p", (1, False, None, True), True)),
    )
    assert f({"g": 3, "p": {"$lt": 5}}).tree == (
        "and",
        (("eq", "g", (3,), True), ("range", "p", (None, True, 5, False), True)),
    )


def test_has_boolean_follows_or_and_not_only():
    assert compile_filter({"$or": [{"g": 3}]}).has_boolean
    assert compile_filter({"$and": [{"g": 1}, {"p": {"$lt": 2}}]}).has_boolean is False
    assert compile_filter({"g": {"$ne": 1}}).has_boolean is False
    assert compile_filter({"$and": [{"g": 1}, {"$not": {"p": 2}}]}).has_boolean


# ------------------------------------------------------------------ 3. broken rule is caught
def test_a_complement_of_inexact_sets_is_caught(tmp_path, monkeypatch):
    def unsafe_complement(child_set, child_exact, versions):
        if child_set is None:
            return None, False
        return set(versions) - child_set, True  # ignores child_exact: the bug under test

    monkeypatch.setattr(index_plan, "_complement", unsafe_complement)
    with pytest.raises(AssertionError):
        run_property(tmp_path, 1, 400)


# ------------------------------------------------------------------ 4. top-level AND shapes
def rand_and_only(rng: random.Random) -> dict:
    leaves = [rand_leaf(rng, bool_bounds=False) for _ in range(rng.randint(1, 3))]
    if rng.random() < 0.5:
        return {"$and": leaves}
    merged: dict = {}
    for leaf in leaves:
        merged.update(leaf)
    return merged


@pytest.mark.parametrize("seed", [4, 5])
def test_and_only_filters_agree_with_the_payload_index(tmp_path, seed):
    rng = random.Random(seed)
    nprng = np.random.default_rng(seed)
    db, coll = open_collection(tmp_path, f"and{seed}")
    try:
        for i in range(300):
            coll.upsert(f"d{i}", vec(nprng), adv_meta(rng))
        for i in range(0, 300, 7):
            coll.upsert(f"d{i}", vec(nprng), adv_meta(rng))
        for _ in range(200):
            spec = rand_and_only(rng)
            filt = compile_filter(spec)
            assert not filt.has_boolean
            truth = truth_of(coll, filt)
            tree_set, tree_exact = index_set(
                filt.tree, coll._payload, coll._versions, range_limit=INF
            )
            narrow_set, narrow_exact = coll._narrow(filt)
            for got, exact in ((tree_set, tree_exact), (narrow_set, narrow_exact)):
                if got is not None:
                    assert truth <= got, spec
                    if exact:
                        assert got == truth, spec
            if filt.pure_index:  # the planner's own exact case must be exact here too
                assert tree_exact and tree_set == truth, spec
    finally:
        db.close()


# ------------------------------------------------------------------ 5. performance sanity
def test_or_over_20000_records_is_exact_and_right_size(tmp_path):
    db = Database(tmp_path / "big")
    coll = db.create_collection("c", dim=4, metric="l2", index="flat", enable_text_index=False)
    try:
        n = 20_000
        nprng = np.random.default_rng(0)
        vectors = nprng.normal(size=(n, 4)).astype(np.float32)
        coll.upsert_many(
            {"id": f"d{i}", "vector": vectors[i], "metadata": {"g": i % 10, "p": float(i % 500)}}
            for i in range(n)
        )
        spec = {"$or": [{"g": 3}, {"p": {"$lt": 100}}]}
        filt = compile_filter(spec)
        expected = truth_of(coll, filt)
        assert len(expected) == 5600
        got, exact = index_set(
            filt.tree, coll._payload, coll._versions, range_limit=0.3 * len(coll._versions)
        )
        assert exact and got is not None
        assert got == expected and len(got) == 5600
        assert (
            index_set(
                filt.tree, coll._payload, coll._versions, range_limit=0.3 * len(coll._versions)
            )[0]
            is not got
        )  # fresh set
    finally:
        db.close()


@pytest.mark.parametrize("kind", ["flat", "hnsw"])
def test_search_hits_identical_with_and_without_set_algebra(tmp_path, kind, monkeypatch):
    """Answering $or/$not from the index changes the work done, never the hits (ids, score bits)."""
    import numpy as np

    from annex import Database
    from annex.query import filter as filter_mod

    rng = np.random.default_rng(0)
    dim, n = 32, 3000
    x = rng.normal(size=(n, dim)).astype(np.float32)
    coll = Database(tmp_path / kind).create_collection("m", dim=dim, index=kind, metric="l2")
    coll.upsert_many(
        {"id": f"d{i}", "vector": x[i], "metadata": {"g": i % 10, "p": float(i)}} for i in range(n)
    )
    coll.delete("d7")
    coll.upsert("d8", x[9], metadata={"g": 3, "p": 1.0})
    filters = [
        {"$or": [{"g": 3}, {"p": {"$lt": 100}}]},
        {"$not": {"g": 3}},
        {"$or": [{"g": 1}, {"$not": {"p": {"$gte": 50}}}]},
        {"$and": [{"$or": [{"g": 2}, {"g": 5}]}, {"p": {"$lt": 1500}}]},
        {"$not": {"$or": [{"g": 1}, {"g": 2}]}},
        {"$or": [{"g": 4}, {"g": {"$exists": False}}]},  # one branch the index cannot answer
    ]
    queries = rng.normal(size=(30, dim)).astype(np.float32)

    def run():
        return [
            [(h.id, float(h.score).hex()) for h in coll.search(q, k=10, filter=f).hits]
            for f in filters
            for q in queries
        ]

    with_sets = run()
    monkeypatch.setattr(filter_mod.Filter, "has_boolean", property(lambda self: False))
    assert run() == with_sets
