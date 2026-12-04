"""A broad numeric range filter answered with a boolean mask (issue #44) must say exactly what the predicate says.

`Collection.BROAD_RANGE_MASK = False` keeps the Python predicate; every test compares the two."""

import random

import numpy as np
import pytest

from annex import Database

DIM = 12
N = 600


@pytest.fixture
def coll(tmp_path):
    rng = np.random.default_rng(3)
    db = Database(tmp_path)
    c = db.create_collection("c", dim=DIM, index="hnsw", metric="cosine")
    vecs = rng.normal(size=(N, DIM)).astype("float32")
    for i in range(N):
        # numbers, floats, a bool, a missing field, a string: the index keeps the numeric ones
        meta = {"n": i % 100, "x": (i % 100) / 4.0}
        if i % 17 == 0:
            meta = {"n": i % 100 > 50, "x": "text"}
        if i % 23 == 0:
            meta = {"other": 1}
        c.upsert(f"d{i}", vecs[i], meta)
    # updates and deletes, so that versions are born and die at different sequence numbers
    for i in range(0, N, 7):
        c.upsert(f"d{i}", vecs[i], {"n": (i * 3) % 100, "x": 1.0})
    for i in range(1, N, 11):
        c.delete(f"d{i}")
    c.RANGE_MASK_AFTER = (
        1  # build the key array on the first broad query, so that the mask path runs
    )
    yield c, vecs
    db.close()


FILTERS = [
    {"n": {"$lt": 50}},
    {"n": {"$lte": 49}},
    {"n": {"$gt": 30}},
    {"n": {"$gte": 30}},
    {"n": {"$between": [20, 80]}},
    {"x": {"$lt": 12.5}},
    {"n": {"$gte": 0}},
    {"n": {"$lt": 0.5}},
]


def allow_table(c, filt_spec, snap):
    """The per-key test exactly as `search` builds it: `_narrow` first (it builds the range index), then `_visibility`."""
    from annex.query.filter import compile_filter

    filt = compile_filter(filt_spec)
    cands, exact = c._narrow(filt)
    allow = c._visibility(snap, filt, cands if exact else None)
    top = max(c._versions) + 3
    return filt, allow, [bool(allow(k)) for k in range(top)]


@pytest.mark.parametrize("spec", FILTERS)
def test_the_mask_and_the_predicate_agree_on_every_key_at_every_snapshot(coll, spec):
    c, vecs = coll
    snaps = [c.current_seq, c.current_seq - 5, c.current_seq // 2, 1]
    engaged = 0
    for snap in snaps:
        c.BROAD_RANGE_MASK = True
        _, allow_mask, with_mask = allow_table(c, spec, snap)
        engaged += hasattr(allow_mask, "mask")
        c.BROAD_RANGE_MASK = False
        _, allow_pred, with_predicate = allow_table(c, spec, snap)
        assert not hasattr(allow_pred, "mask")
        assert with_mask == with_predicate, (spec, snap)
    broad = spec in (
        {"n": {"$lt": 50}},
        {"n": {"$lte": 49}},
        {"n": {"$gt": 30}},
        {"n": {"$gte": 30}},
        {"n": {"$between": [20, 80]}},
        {"x": {"$lt": 12.5}},
        {"n": {"$gte": 0}},
    )
    if broad:
        assert engaged == len(snaps), (
            "the mask path did not run, so this compared the predicate with itself"
        )


def test_the_mask_path_really_runs_for_a_broad_range(coll):
    c, _ = coll
    from annex.query.filter import compile_filter

    filt = compile_filter({"n": {"$lt": 90}})
    c._narrow(filt)  # builds the range index, as a search does before asking for visibility
    allow = c._visibility(c.current_seq, filt, None)
    assert hasattr(allow, "mask"), "a broad range should be answered with a mask"
    assert allow.mask.dtype == bool


def test_search_results_are_identical_with_and_without_the_mask(coll):
    c, vecs = coll
    c.planner.small_collection_threshold = 0
    c.planner.scan_speedup = 0.001  # the graph walk, which is where the mask matters
    rng = random.Random(1)
    for spec in FILTERS:
        for _ in range(12):
            q = vecs[rng.randrange(N)] + 0.01
            c.BROAD_RANGE_MASK = True
            a = c.search(q, k=10, filter=spec)
            c.BROAD_RANGE_MASK = False
            b = c.search(q, k=10, filter=spec)
            assert [(h.id, h.score) for h in a.hits] == [(h.id, h.score) for h in b.hits], spec


def test_a_write_is_seen_by_the_next_query_and_the_key_array_follows_it(coll):
    c, vecs = coll
    c.planner.small_collection_threshold = 0
    c.planner.scan_speedup = 0.001
    spec = {"n": {"$lt": 90}}
    q = vecs[5].copy()
    c.search(q, k=5, filter=spec)  # builds the key array
    assert c._payload.has_key_array("n")
    new = (q * 1.0).astype("float32")
    c.upsert("fresh", new, {"n": 3})
    assert "fresh" in [h.id for h in c.search(q, k=5, filter=spec).hits]
    c.upsert("fresh", new, {"n": 95})  # moves out of the range
    assert "fresh" not in [h.id for h in c.search(q, k=5, filter=spec).hits]
    c.delete("fresh")
    c.upsert("fresh2", new, {"n": 2})
    c.delete("fresh2")
    assert not {"fresh", "fresh2"} & {h.id for h in c.search(q, k=20, filter=spec).hits}
    # and the array is still the keys of the sorted list, in its order
    pairs = c._payload._sorted["n"]
    assert list(c._payload._key_arrays["n"]) == [k for _, k in pairs]


def test_the_key_array_is_not_built_on_the_first_query_by_default(coll):
    c, vecs = coll
    c.RANGE_MASK_AFTER = 2
    spec = {"n": {"$lt": 90}}
    c.search(vecs[0], k=5, filter=spec)
    assert not c._payload.has_key_array("n")
    c.search(vecs[1], k=5, filter=spec)
    assert c._payload.has_key_array("n")


def test_a_narrow_range_and_other_filters_are_untouched(coll):
    c, _ = coll
    from annex.query.filter import compile_filter

    narrow = c._visibility(
        c.current_seq,
        compile_filter({"n": {"$lt": 3}}),
        c._candidates(compile_filter({"n": {"$lt": 3}})),
    )
    assert not hasattr(narrow, "mask"), "a narrow range is a set lookup, not a mask"
    two = c._visibility(c.current_seq, compile_filter({"n": {"$lt": 90}, "x": {"$gt": 0}}), None)
    assert not hasattr(two, "mask"), "two clauses are not a single range"
    eq = c._visibility(c.current_seq, compile_filter({"n": 5}), None)
    assert not hasattr(eq, "mask")


def test_randomised_ranges_and_boundaries_agree_with_the_predicate(coll):
    c, _ = coll
    rng = random.Random(11)
    ops = ["$lt", "$lte", "$gt", "$gte"]
    engaged = 0
    for _ in range(60):
        field = rng.choice(["n", "x"])
        hi = 100 if field == "n" else 25
        bound = rng.choice([rng.randrange(0, hi), rng.randrange(0, hi) + 0.5, 0, hi - 1, hi])
        spec = {field: {rng.choice(ops): bound}}
        if rng.random() < 0.25:
            lo, up = sorted((rng.randrange(0, hi), rng.randrange(0, hi)))
            spec = {field: {"$between": [lo, up]}}
        for snap in (c.current_seq, max(1, c.current_seq - rng.randrange(1, 60))):
            c.BROAD_RANGE_MASK = True
            _, allow_mask, with_mask = allow_table(c, spec, snap)
            engaged += hasattr(allow_mask, "mask")
            c.BROAD_RANGE_MASK = False
            _, _, with_predicate = allow_table(c, spec, snap)
            assert with_mask == with_predicate, (spec, snap)
    assert engaged > 20, "too few of the random filters were broad enough to use the mask"


def test_the_mask_cache_is_bounded_when_a_caller_varies_the_bounds(coll):
    c, vecs = coll
    for bound in range(1, 80):  # 79 different broad ranges against one state of the data
        c.search(vecs[0], k=3, filter={"n": {"$lt": 20 + bound}})
    assert len(c._range_masks) <= c.RANGE_MASK_CACHE  # noqa: SLF001
