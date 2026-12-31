"""The kernel's batch search and the reader/writer lock of the native graph (L30, S2; remarks L34, L35).

``HnswGraph.search_batch`` runs many searches in one call: row ``i`` must be ``search`` of row ``i`` bit for bit, and
``Collection.search_many`` must use it (one kernel call for the whole batch) when no callable filter is involved.
"""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from annex import Database, kernel

pytestmark = pytest.mark.skipif(
    not kernel.HAS_NATIVE_GRAPH, reason="needs the native graph of the Rust kernel"
)

DIM = 16


def graph_with_holes(n=2000, seed=4):
    rng = np.random.default_rng(seed)
    data = rng.normal(size=(n, DIM)).astype(np.float32)
    levels = np.floor(-np.log(np.maximum(rng.random(n), 1e-12)) / np.log(8)).astype(np.uint64)
    g = kernel.HnswGraph(DIM, kernel.metric_tag("l2"), 8, 16, 60)
    g.add_batch(data, np.arange(n, dtype=np.uint32), levels, 0)
    for key in rng.choice(n, size=60, replace=False):
        g.remove(int(key))
    for key in rng.choice(n, size=10, replace=False):
        if g.contains(int(key)):
            g.purge(data, int(key))
    return g, data, rng


def bits(rows):
    return [[(int(k), float(d).hex()) for k, d in row] for row in rows]


def test_a_kernel_batch_is_the_single_searches_bit_for_bit_with_a_mask_and_acorn():
    g, data, rng = graph_with_holes()
    queries = rng.normal(size=(150, DIM)).astype(np.float32)
    mask = rng.random(len(data)) < 0.4
    for m, acorn in [(None, False), (mask, False), (mask, True)]:
        want = bits([g.search(data, q, 10, 48, None, m, acorn) for q in queries])
        for threads in (1, 2, 5, 0):
            calls = g.distance_calls
            got = bits(g.search_batch(data, queries, 10, 48, m, acorn, threads))
            assert got == want, (m is not None, acorn, threads)
            assert g.distance_calls > calls


def test_a_kernel_batch_counts_the_distances_of_its_searches():
    g, data, rng = graph_with_holes()
    queries = rng.normal(size=(40, DIM)).astype(np.float32)
    before = g.distance_calls
    for q in queries:
        g.search(data, q, 5, 32)
    one_by_one = g.distance_calls - before
    before = g.distance_calls
    g.search_batch(data, queries, 5, 32, None, False, 4)
    assert g.distance_calls - before == one_by_one


def test_a_kernel_batch_checks_its_arguments_before_it_searches():
    g, data, _ = graph_with_holes(n=300)
    assert g.search_batch(data, np.empty((0, DIM), np.float32), 5, 20) == []
    with pytest.raises(ValueError, match="query matrix"):
        g.search_batch(data, np.zeros((3, DIM + 1), np.float32), 5, 20)
    with pytest.raises(ValueError, match="matrix"):
        g.search_batch(data[:, :8].copy(), np.zeros((3, DIM), np.float32), 5, 20)
    with pytest.raises(IndexError, match="outside the matrix"):
        g.search_batch(data[:100], np.zeros((3, DIM), np.float32), 5, 20)
    with pytest.raises(ValueError, match="C-contiguous"):
        g.search_batch(data, np.zeros((DIM, 6), np.float32).T, 5, 20)
    with pytest.raises(TypeError):
        g.search_batch(data, np.zeros(DIM, np.float32), 5, 20)


class CountingGraph:
    """Forwards to the native graph and counts the searches that cross into it."""

    def __init__(self, graph):
        self._graph = graph
        self.calls = {"search": 0, "search_batch": 0, "search_batch_flat": 0}

    def __getattr__(self, name):
        attr = getattr(self._graph, name)
        if name in self.calls:

            def counted(*args, **kwargs):
                self.calls[name] += 1
                return attr(*args, **kwargs)

            return counted
        return attr


def test_search_many_is_one_kernel_call_and_equals_the_single_searches_on_a_graph_with_deletions(
    tmp_path,
):
    rng = np.random.default_rng(9)
    data = rng.normal(size=(3000, DIM)).astype(np.float32)
    db = Database(tmp_path / "db")
    c = db.create_collection("c", dim=DIM, metric="l2", index="hnsw")
    c.upsert_many({"id": f"d{i}", "vector": data[i]} for i in range(len(data)))
    deleted = {f"d{i}" for i in range(0, 3000, 7)}
    for doc_id in deleted:  # deletions: the visibility mask hides them
        c.delete(doc_id)
    c.upsert("d5", data[11])  # and an overwrite: an old version the mask hides too
    queries = rng.normal(size=(64, DIM)).astype(np.float32)
    singles = [c.search(q, k=8, explain=False) for q in queries]
    spy = CountingGraph(c._index._graph)
    c._index._graph = spy
    for threads in (1, 3, 0):
        batch = c.search_many(queries, k=8, threads=threads)
        assert batch.plan["strategy"] == "ann_graph"
        for i, res in enumerate(singles):
            assert batch.ids[i] == [h.id for h in res.hits]
            assert batch.scores[i] == [h.score for h in res.hits]  # the same floats, not close ones
            assert batch.versions[i] == [h.version for h in res.hits]
        assert not deleted.intersection(i for row in batch.ids for i in row)
    assert spy.calls == {"search": 0, "search_batch": 0, "search_batch_flat": 3}
    db.close()


def test_search_many_refuses_a_bad_thread_count(tmp_path):
    from annex.errors import QueryError

    db = Database(tmp_path / "db")
    c = db.create_collection("c", dim=DIM, metric="l2", index="hnsw")
    c.upsert("a", np.ones(DIM, np.float32))
    for bad in (-1, 1.5, True):
        with pytest.raises(QueryError, match="threads"):
            c.search_many(np.ones((1, DIM), np.float32), k=1, threads=bad)
    db.close()


def test_readers_behind_a_queued_writer_wait_without_burning_the_cpu():
    """L35: a search that holds the graph (a slow callable filter) keeps a writer queued, and readers arriving after it
    wait behind it. They must sleep, not spin: the old lock had them loop on ``yield_now`` around the GIL."""
    g, data, rng = graph_with_holes(n=1500)
    extra = rng.normal(size=(1, DIM)).astype(np.float32)
    data = np.ascontiguousarray(np.vstack([data, extra]))
    started = threading.Event()

    def slow_allow(key):
        if not started.is_set():
            started.set()
            time.sleep(1.5)  # holds the shared lock; the GIL is free while it sleeps
        return True

    q = rng.normal(size=DIM).astype(np.float32)
    holder = threading.Thread(target=lambda: g.search(data, q, 5, 32, slow_allow))
    holder.start()
    assert started.wait(10)
    writer = threading.Thread(target=lambda: g.add(data, len(data) - 1, 0))
    writer.start()
    time.sleep(0.2)  # the writer is queued now

    def reader(i):
        if i % 2:
            g.search(data, q, 5, 32)
        else:
            _ = g.size

    readers = [threading.Thread(target=reader, args=(i,)) for i in range(4)]
    for r in readers:
        r.start()
    time.sleep(0.1)
    cpu, wall = time.process_time(), time.perf_counter()
    time.sleep(0.6)
    cpu, wall = time.process_time() - cpu, time.perf_counter() - wall
    for t in [holder, writer, *readers]:
        t.join(30)
        assert not t.is_alive()
    assert g.contains(len(data) - 1)
    # four waiting readers that spin cost about a core or more; parked, the process is close to idle
    assert cpu < 0.25 * wall, f"{cpu:.2f} s of CPU in {wall:.2f} s while every thread was waiting"


def test_a_fortran_ordered_matrix_is_refused_not_read_as_rows():
    """The kernel took any contiguous array, and read a Fortran-ordered one column by column as if it were rows."""
    import annex_kernel

    rng = np.random.default_rng(0)
    data = np.asfortranarray(rng.normal(size=(5, 3)).astype(np.float32))
    q = rng.normal(size=3).astype(np.float32)
    keys = np.arange(5, dtype=np.uint32)
    for fn in (annex_kernel.canon_gather, annex_kernel.fast_gather):
        with pytest.raises(ValueError, match="C-contiguous"):
            fn(data, keys, q, 0)
    with pytest.raises(ValueError, match="C-contiguous"):
        annex_kernel.fast_scan(data, q, 0)
    with pytest.raises(ValueError, match="C-contiguous"):
        annex_kernel.row_norms(data)
    g = kernel.HnswGraph(3, kernel.metric_tag("l2"), 2, 4, 4)
    with pytest.raises(ValueError, match="C-contiguous"):
        g.add(data, 0, 0)
