"""The hnswlib and FAISS facades answer a batch with ``search_many`` and evaluate a filter once (S2, R56).

Before: ``knn_query`` ran an unfiltered search for every query even when a filter was given, then evaluated the
predicate on every live label again for every query (queries x labels calls).
"""

from __future__ import annotations

import numpy as np
import pytest

from annex.compat import faiss, hnswlib

DIM, N = 12, 400


@pytest.fixture
def data():
    rng = np.random.default_rng(9)
    return rng.normal(size=(N, DIM)).astype(np.float32), rng.normal(size=(7, DIM)).astype(
        np.float32
    )


def hnsw_index(tmp_path, data):
    index = hnswlib.Index(space="l2", dim=DIM)
    index.init_index(max_elements=N, ef_construction=100, M=16)
    index.add_items(data, np.arange(N))
    index.set_ef(64)
    return index


def test_the_filter_is_evaluated_once_per_label_not_once_per_query(tmp_path, data):
    vectors, queries = data
    index = hnsw_index(tmp_path, vectors)
    calls = []

    def even(label: int) -> bool:
        calls.append(label)
        return label % 2 == 0

    labels, _ = index.knn_query(queries, k=5, filter=even)
    assert len(calls) == N  # not 7 * N
    assert (labels % 2 == 0).all()


def test_a_batch_equals_the_queries_asked_one_at_a_time(tmp_path, data):
    vectors, queries = data
    index = hnsw_index(tmp_path, vectors)
    labels, dists = index.knn_query(queries, k=5)
    for i, q in enumerate(queries):
        one_labels, one_dists = index.knn_query(q, k=5)
        assert (labels[i] == one_labels[0]).all()
        assert (dists[i] == one_dists[0]).all()
    flt = lambda label: label % 3 == 0  # noqa: E731
    labels, dists = index.knn_query(queries, k=5, filter=flt)
    for i, q in enumerate(queries):
        one_labels, one_dists = index.knn_query(q, k=5, filter=flt)
        assert (labels[i] == one_labels[0]).all() and (dists[i] == one_dists[0]).all()


def test_a_filter_that_allows_nothing_still_raises_and_an_empty_query_returns_empty(tmp_path, data):
    vectors, queries = data
    index = hnsw_index(tmp_path, vectors)
    with pytest.raises(RuntimeError):
        index.knn_query(queries, k=3, filter=lambda label: False)
    labels, dists = index.knn_query(
        np.zeros((0, DIM), dtype=np.float32), k=3, filter=lambda label: False
    )
    assert labels.shape == (0, 3) and dists.shape == (0, 3)


@pytest.mark.parametrize(
    "make", [lambda: faiss.IndexHNSWFlat(DIM, 16), lambda: faiss.IndexFlatL2(DIM)]
)
def test_faiss_search_of_a_batch_equals_one_at_a_time(data, make):
    vectors, queries = data
    index = make()
    index.add(vectors)
    D, I = index.search(queries, 5)  # noqa: E741
    for i, q in enumerate(queries):
        d1, i1 = index.search(q[None, :], 5)
        assert (I[i] == i1[0]).all() and (D[i] == d1[0]).all()
    empty = make()
    D0, I0 = empty.search(queries, 3)
    assert (I0 == -1).all()
