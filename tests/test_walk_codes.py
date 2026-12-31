"""``ANNEX_WALK=codes``: the graph is walked on 8-bit codes and what comes back is rescored exactly.

The walk may pick different near-ties than the exact walk, so these hold it to what it promises: every score is the
exact one, recall stays close to the exact walk's, and writes and erasures behave as they do without codes."""

from __future__ import annotations

import numpy as np
import pytest

import annex
from annex import kernel

# the code walk is the native graph's: without it these would only build pure-Python graphs to compare with themselves
pytestmark = pytest.mark.skipif(not kernel.HAS_NATIVE_GRAPH, reason="no native kernel")

N, DIM, K, EF = 3_000, 48, 10, 96


def _data(seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(30, DIM))
    rows = centres[rng.integers(30, size=N)] + 0.35 * rng.normal(size=(N, DIM))
    queries = centres[rng.integers(30, size=60)] + 0.35 * rng.normal(size=(60, DIM))
    return rows.astype(np.float32), queries.astype(np.float32)


def _collection(tmp_path, monkeypatch, metric: str, walk: bool):
    monkeypatch.delenv("ANNEX_S5", raising=False)
    if walk:
        monkeypatch.setenv("ANNEX_WALK", "codes")
    else:
        monkeypatch.delenv("ANNEX_WALK", raising=False)
    db = annex.Database(str(tmp_path / f"{metric}-{walk}"))
    c = db.create_collection("s", dim=DIM, metric=metric, index="hnsw")
    rows, queries = _data(3)
    c.upsert_many({"id": str(i), "vector": rows[i]} for i in range(N))
    if walk and not getattr(c._index, "_codes", False):
        db.close()
        pytest.skip("no native kernel with the s5 feature")
    return db, c, rows, queries


def _found(c, queries) -> list[dict[str, float]]:
    return [{h.id: h.score for h in c.search(q, k=K, ef=EF, explain=False).hits} for q in queries]


@pytest.mark.parametrize("metric", ["l2", "cosine"])
def test_scores_are_exact_and_recall_stays_close(tmp_path, monkeypatch, metric):
    db, c, rows, queries = _collection(tmp_path, monkeypatch, metric, walk=True)
    flat = db.create_collection("flat", dim=DIM, metric=metric, index="flat")
    flat.upsert_many({"id": str(i), "vector": rows[i]} for i in range(N))
    exact = [{h.id: h.score for h in flat.search(q, k=N, explain=False).hits} for q in queries]
    found = _found(c, queries)
    for got, all_scores in zip(found, exact, strict=True):
        assert len(got) == K
        for id_, score in got.items():
            assert score == all_scores[id_]
    top = [set(list(e)[:K]) for e in exact]
    recall = np.mean([len(set(got) & want) / K for got, want in zip(found, top, strict=True)])
    db.close()
    db, plain, _, _ = _collection(tmp_path, monkeypatch, metric, walk=False)
    base = np.mean(
        [len(set(g) & want) / K for g, want in zip(_found(plain, queries), top, strict=True)]
    )
    db.close()
    assert recall >= base - 0.02, (recall, base)


def test_batch_and_single_queries_agree(tmp_path, monkeypatch):
    db, c, _, queries = _collection(tmp_path, monkeypatch, "l2", walk=True)
    batch = c.search_many(queries, k=K, ef=EF, threads=4)
    for ids, one in zip(batch.ids, _found(c, queries), strict=True):
        assert list(ids) == list(one)
    db.close()


def test_erased_and_overwritten_rows_under_the_code_walk(tmp_path, monkeypatch):
    db, c, rows, queries = _collection(tmp_path, monkeypatch, "l2", walk=True)
    first = c.search(rows[5], k=1, ef=EF).hits[0]
    assert (first.id, first.score) == ("5", 0.0)
    c.upsert("5", rows[5] + 40.0)  # far away: its old code must not keep it near its old place
    assert c.search(rows[5], k=1, ef=EF).hits[0].id != "5"
    moved = c.search(rows[5] + 40.0, k=1, ef=EF).hits[0]
    assert (moved.id, moved.score) == ("5", 0.0)
    victims = [h.id for h in c.search(queries[0], k=K, ef=EF).hits]
    c.erase_many(victims)
    assert not set(victims) & {h.id for h in c.search(queries[0], k=K, ef=EF).hits}
    db.close()


def _coarse(shape: str) -> tuple[np.ndarray, np.ndarray]:
    """Data whose rows span far more than what sets them apart, so one 8-bit step per row says almost nothing."""
    rng = np.random.default_rng(11)
    total = N + 60
    if shape == "one city":  # latitude and longitude: the row spans 115 degrees, the city 0.1
        data = np.array([48.85, 2.35]) + 0.2 * rng.random((total, 2))
    elif shape.startswith("far grid"):  # equal steps far from zero
        step = 1.0 if shape.endswith("wide") else 0.1
        data = np.floor(rng.normal(size=(total, DIM)) * 3) * step + 1000.0
    else:
        data = rng.normal(size=(total, DIM))
        data /= np.linalg.norm(data, axis=1, keepdims=True)
        if shape == "constant column":
            data[:, 0] = 1000.0
        else:  # only some rows are coarse: the others must not hide them
            data[:, 0] = np.where(rng.random(total) < 0.5, 1000.0, 0.0)
    data = data.astype(np.float32)
    return data[:N], data[N:]


@pytest.mark.parametrize(
    ("shape", "metric"),
    [
        ("one city", "l2"),
        ("constant column", "l2"),
        ("constant column", "cosine"),
        ("some rows", "l2"),
        ("some rows", "cosine"),
        ("far grid", "cosine"),  # the query's rounding lines up with the near rows' codes
        ("far grid wide", "cosine"),  # each row's code error leans the same way as the row
    ],
)
def test_codes_too_coarse_for_the_data_do_not_cost_recall(tmp_path, monkeypatch, shape, metric):
    rows, queries = _coarse(shape)
    recall = {}
    for walk in (True, False):
        monkeypatch.delenv("ANNEX_S5", raising=False)
        if walk:
            monkeypatch.setenv("ANNEX_WALK", "codes")
        else:
            monkeypatch.delenv("ANNEX_WALK", raising=False)
        db = annex.Database(str(tmp_path / str(walk)))
        c = db.create_collection("s", dim=rows.shape[1], metric=metric, index="hnsw")
        flat = db.create_collection("flat", dim=rows.shape[1], metric=metric, index="flat")
        for target in (c, flat):
            target.upsert_many({"id": str(i), "vector": rows[i]} for i in range(N))
        if walk and shape != "one city" and not c.stats()["index"].get("walk_codes"):
            db.close()
            pytest.skip("no native kernel with the s5 feature")
        hits = 0
        for q in queries:
            want = {h.id for h in flat.search(q, k=K, explain=False).hits}
            hits += len(want & {h.id for h in c.search(q, k=K, ef=EF, explain=False).hits})
        recall[walk] = hits / (K * len(queries))
        db.close()
    assert recall[True] >= recall[False] - 0.01, recall


@pytest.mark.parametrize(("dim", "metric"), [(2, "l2"), (8, "cosine"), (31, "l2"), (64, "dot")])
def test_where_codes_would_mislead_the_walk_stays_exact(tmp_path, monkeypatch, dim, metric):
    rng = np.random.default_rng(dim)
    rows = rng.normal(size=(2_000, dim)).astype(np.float32)
    rows[::7] *= (
        50.0  # rows of very different lengths, which is what makes codes mislead a dot product
    )
    found = {}
    for walk in (True, False):
        monkeypatch.delenv("ANNEX_S5", raising=False)
        if walk:
            monkeypatch.setenv("ANNEX_WALK", "codes")
        else:
            monkeypatch.delenv("ANNEX_WALK", raising=False)
        db = annex.Database(str(tmp_path / str(walk)))
        c = db.create_collection("s", dim=dim, metric=metric, index="hnsw")
        c.upsert_many({"id": str(i), "vector": rows[i]} for i in range(len(rows)))
        assert not c.stats()["index"].get("walk_codes")
        found[walk] = [[(h.id, h.score) for h in c.search(q, k=K, ef=EF).hits] for q in rows[:40]]
        db.close()
    assert found[True] == found[False]


def test_an_overwrite_never_shows_a_walk_the_old_code(monkeypatch):
    """With the new row written and the graph not yet told, a walk must answer as it would from codes made of the
    data as it is now: the row's old code describes a vector that is no longer there."""
    from annex.index.hnsw_native import NativeHNSWIndex
    from annex.index.space import ExactSpace
    from annex.types import Metric

    monkeypatch.setenv("ANNEX_WALK", "codes")
    rng = np.random.default_rng(5)
    rows = (
        rng.normal(size=(12, 48))[rng.integers(0, 12, 600)] + 0.3 * rng.normal(size=(600, 48))
    ).astype(np.float32)
    index = NativeHNSWIndex(ExactSpace(48, Metric("l2")))
    for key, row in enumerate(rows):
        index.add(key, row)
    if not index.stats().get("walk_codes"):
        pytest.skip("no native kernel with the s5 feature")
    real = index._graph
    same = []

    class InTheWindow:
        def __init__(self, query):
            self.query = query

        def __getattr__(self, name):
            return getattr(real, name)

        def add(self, data, key, level):
            index._graph = real
            kept = index.search(self.query, 10, ef=10)
            real.disable_codes()
            real.enable_codes(data)
            same.append(kept == index.search(self.query, 10, ef=10))
            return real.add(data, key, level)

    for key in range(0, 600, 20):
        ranked = np.argsort(((rows - rows[key]) ** 2).sum(axis=1))
        new = (rows[ranked[25]] + 0.01 * rng.normal(size=48)).astype(np.float32)
        index._graph = InTheWindow(new)
        index.add(key, new)
    assert len(same) == 30 and all(same), (
        f"{same.count(False)} of {len(same)} overwrites were visible wrongly"
    )
