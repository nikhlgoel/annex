"""``search_many`` builds its answer from flat arrays (``search_batch_flat``), not from a tuple per hit. Its ids, scores
and versions must stay those of ``search``, bit for bit, on every way into it."""

from __future__ import annotations

import numpy as np
import pytest

from annex import Database, kernel

DIM = 16
K = 8

native = pytest.mark.skipif(
    not kernel.HAS_FLAT_BATCH, reason="needs a kernel with the flat batch search"
)


def collection(tmp_path, metric):
    """A graph collection with what makes a version differ from its write: scoped serials, overwrites, deletions."""
    rng = np.random.default_rng(3)
    data = rng.normal(size=(2500, DIM)).astype(np.float32)
    db = Database(tmp_path / "db")
    c = db.create_collection("c", dim=DIM, metric=metric, index="hnsw")
    c.upsert_many(
        {"id": f"d{i}", "vector": data[i], "metadata": {"_scope": "a"} if i % 3 == 0 else {}}
        for i in range(len(data))
    )
    for i in range(0, 2500, 9):
        c.delete(f"d{i}")
    for i in range(1, 2500, 11):
        c.upsert(f"d{i}", data[(i + 1) % len(data)], metadata={"_scope": "b"} if i % 2 else {})
    return db, c, rng.normal(size=(80, DIM)).astype(np.float32)


def answers(c, queries, **kwargs):
    out = []
    for q in queries:
        hits = c.search(q, k=K, explain=False, **kwargs).hits
        out.append([(h.id, h.score.hex(), h.version) for h in hits])
    return out


def batched(batch):
    for row in zip(batch.ids, batch.scores, batch.versions, strict=True):
        assert all(type(x) is list for x in row)
        assert all(type(s) is float for s in row[1])
        assert all(type(v) is int for v in row[2])
    return [
        [(i, s.hex(), v) for i, s, v in zip(*row, strict=True)]
        for row in zip(batch.ids, batch.scores, batch.versions, strict=True)
    ]


@pytest.mark.parametrize("metric", ["l2", "cosine", "dot"])
@pytest.mark.parametrize("flat_kernel", [True, False])
def test_a_batch_is_the_single_searches_bit_for_bit(tmp_path, monkeypatch, metric, flat_kernel):
    db, c, queries = collection(tmp_path, metric)
    if not flat_kernel:
        monkeypatch.setattr(kernel, "HAS_FLAT_BATCH", False)  # as with an older kernel
    want = answers(c, queries)
    batch = c.search_many(queries, k=K)
    assert batch.plan["strategy"] == "ann_graph"
    assert batched(batch) == want
    born = [c._versions[c._current[i]].born for row in batch.ids for i in row]
    assert born != [v for row in batch.versions for v in row], "no scoped serial among the hits"
    db.close()


@native  # without the kernel a batch runs through ``index.search``, which this test fakes as well
def test_short_answers_are_completed_row_by_row_as_single_searches_are(tmp_path, monkeypatch):
    db, c, queries = collection(tmp_path, "l2")
    index = c._index
    search, search_batch_flat = index.search, index.search_batch_flat
    seen = []

    def lost(i):
        return (0, 3, K)[i % 3]  # nothing, a few hits, or the whole answer

    def short_single(q, k, **kwargs):
        found = search(q, k, **kwargs)
        seen.append(q)
        return found[: len(found) - lost(len(seen) - 1)]

    def short_batch(prepared, k, **kwargs):
        keys, dists, counts = search_batch_flat(prepared, k, **kwargs)
        ends = np.cumsum(counts).tolist()
        kept = [
            slice(end - int(n), end - lost(i))
            for i, (end, n) in enumerate(zip(ends, counts, strict=True))
        ]
        return (
            np.concatenate([keys[s] for s in kept]),
            np.concatenate([dists[s] for s in kept]),
            np.array([s.stop - s.start for s in kept], dtype=np.uint32),
        )

    monkeypatch.setattr(index, "search", short_single)
    monkeypatch.setattr(index, "search_batch_flat", short_batch)
    want = answers(c, queries)
    batch = c.search_many(queries, k=K)
    assert all(len(row) == K for row in batch.ids)
    assert batched(batch) == want
    db.close()


@native
def test_the_flat_kernel_call_is_the_list_call_bit_for_bit():
    rng = np.random.default_rng(5)
    data = rng.normal(size=(2000, DIM)).astype(np.float32)
    levels = np.floor(-np.log(np.maximum(rng.random(len(data)), 1e-12)) / np.log(8))
    g = kernel.HnswGraph(DIM, kernel.metric_tag("l2"), 8, 16, 60)
    g.add_batch(data, np.arange(len(data), dtype=np.uint32), levels.astype(np.uint64), 0)
    queries = rng.normal(size=(100, DIM)).astype(np.float32)
    few = np.zeros(len(data), dtype=bool)
    few[:3] = True  # rows shorter than k
    none = np.zeros(len(data), dtype=bool)
    masks = [(None, False), (rng.random(len(data)) < 0.3, False), (few, True), (none, False)]
    for mask, acorn in masks:
        for threads in (1, 3, 0):
            rows = g.search_batch(data, queries, 10, 48, mask, acorn, threads)
            keys, dists, counts = g.search_batch_flat(data, queries, 10, 48, mask, acorn, threads)
            assert (keys.dtype, dists.dtype, counts.dtype) == (np.uint32, np.float64, np.uint32)
            assert counts.tolist() == [len(row) for row in rows]
            assert keys.tolist() == [key for row in rows for key, _ in row]
            assert dists.tobytes() == np.array([d for row in rows for _, d in row]).tobytes()
    keys, dists, counts = g.search_batch_flat(data, np.empty((0, DIM), np.float32), 5, 20)
    assert (len(keys), len(dists), len(counts)) == (0, 0, 0)
    with pytest.raises(ValueError, match="query matrix"):
        g.search_batch_flat(data, np.zeros((3, DIM + 1), np.float32), 5, 20)
    with pytest.raises(IndexError, match="outside the matrix"):
        g.search_batch_flat(data[:100], queries, 5, 20)


def test_the_python_graph_answers_a_batch_the_same_way(tmp_path, monkeypatch):
    monkeypatch.setattr(kernel, "HAS_NATIVE_GRAPH", False)
    db, c, queries = collection(tmp_path, "cosine")
    assert type(c._index).__name__ == "HNSWIndex"
    want = answers(c, queries)
    assert batched(c.search_many(queries, k=K)) == want
    db.close()
