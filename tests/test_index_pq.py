import numpy as np
import pytest

from annex.config import HNSWConfig, PQConfig
from annex.errors import IndexError_
from annex.index.hnsw import HNSWIndex
from annex.index.pq import ProductQuantizer, kmeans
from annex.index.space import PQSpace
from annex.types import Metric
from annex.util.math import l2_normalize


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(2)
    centers = l2_normalize(rng.normal(size=(20, 32)).astype("float32"))
    idx = rng.integers(0, 20, size=2000)
    return l2_normalize(centers[idx] + rng.normal(scale=0.05, size=(2000, 32)).astype("float32"))


def test_kmeans_converges_to_separated_clusters():
    rng = np.random.default_rng(0)
    a = rng.normal(loc=-5, size=(100, 2))
    b = rng.normal(loc=+5, size=(100, 2))
    centers = kmeans(np.vstack([a, b]).astype("float32"), 2, seed=1)
    assert centers.shape == (2, 2)
    assert abs(centers[:, 0].max() - centers[:, 0].min()) > 5


def test_kmeans_handles_fewer_points_than_k():
    centers = kmeans(np.zeros((2, 3), "float32"), 8)
    assert centers.shape == (8, 3)


def test_encode_decode_roundtrip_is_close(data):
    pq = ProductQuantizer(32, PQConfig(subvectors=8, bits=8, train_iters=15)).train(data)
    codes = pq.encode(data[:50])
    assert codes.shape == (50, 8)
    err = np.linalg.norm(pq.decode(codes) - data[:50], axis=1).mean()
    assert err < 0.25


def test_adc_approximates_true_distance(data):
    pq = ProductQuantizer(32, PQConfig(subvectors=8, train_iters=15), Metric.COSINE).train(data)
    codes = pq.encode(data)
    q = data[0]
    table, const = pq.distance_table(q)
    approx = pq.adc(table, const, codes)
    exact = 1.0 - data @ q
    assert np.corrcoef(approx, exact)[0, 1] > 0.95


def test_untrained_quantizer_raises(data):
    pq = ProductQuantizer(32, PQConfig())
    with pytest.raises(IndexError_):
        pq.encode(data[:1])


def test_pq_space_defers_encoding_until_trained(data):
    space = PQSpace(32, Metric.COSINE, PQConfig(subvectors=8, train_iters=5))
    for i, v in enumerate(data[:100]):
        space.set(i, v)
    assert not space.is_trained
    space.train(data[:500])
    assert space.is_trained
    keys = np.arange(10)
    assert space.distances(data[0], keys).shape == (10,)
    assert space.exact_distances(data[0], keys).shape == (10,)


def test_symmetric_distance_is_non_negative_for_l2(data):
    pq = ProductQuantizer(32, PQConfig(subvectors=8, train_iters=5), Metric.L2).train(data)
    codes = pq.encode(data[:5])
    assert pq.sdc(codes[0], codes[1]) >= 0.0
    assert pq.sdc(codes[0], codes[0]) == pytest.approx(0.0, abs=1e-5)


def in_order(entries, const) -> float:
    """One score as the scalar code added it: float32, sub-space by sub-space."""
    total = np.float32(0.0)
    for x in entries:
        total = total + x
    return float(total + np.float32(const))


@pytest.mark.parametrize("metric", list(Metric))
def test_batched_scores_are_bit_for_bit_the_sums_made_one_sub_space_at_a_time(data, metric):
    """16 sub-spaces: from 8 terms on, a pairwise sum gives other last bits than a running one."""
    pq = ProductQuantizer(32, PQConfig(subvectors=16, train_iters=5), metric).train(data[:600])
    codes = pq.encode(data[:40])
    table, const = pq.distance_table(data[100])
    want = [in_order([table[s, c[s]] for s in range(16)], const) for c in codes]
    assert pq.adc(table, const, codes).tolist() == want
    assert pq.adc(table, const, codes[3]).tolist() == want[3:4]
    tables = pq.symmetric_tables()
    const = 1.0 if metric is Metric.COSINE else 0.0
    for one in codes[:5]:
        for a, b in ((codes, one), (one, codes)):
            want = [
                in_order([tables[s, x[s], y[s]] for s in range(16)], const)
                for x, y in zip(*np.broadcast_arrays(a, b), strict=True)
            ]
            assert pq.sdc_many(a, b).tolist() == want


@pytest.mark.parametrize("subvectors", [1, 4, 16, 32])
@pytest.mark.parametrize("metric", list(Metric))
def test_codes_and_tables_made_for_all_sub_spaces_at_once_are_those_made_one_by_one(
    data, metric, subvectors
):
    pq = ProductQuantizer(32, PQConfig(subvectors=subvectors, train_iters=3), metric)
    pq.train(data[:600])
    width = 32 // subvectors
    rows = data[700:800]  # more than one block
    for s, book in enumerate(pq.codebooks):
        sub = rows[:, s * width : (s + 1) * width]
        d2 = (
            np.einsum("ij,ij->i", sub, sub)[:, None]
            - 2.0 * sub @ book.T
            + np.einsum("ij,ij->i", book, book)[None, :]
        )
        assert np.array_equal(pq.encode(rows)[:, s], np.argmin(d2, axis=1))
        for row, part in zip(rows[:9], sub, strict=False):
            diff = book - part
            want = np.einsum("ij,ij->i", diff, diff) if metric is Metric.L2 else -(book @ part)
            assert pq.distance_table(row)[0][s].tobytes() == want.tobytes()


def quantised_index(data, metric, keep, rows=600):
    space = PQSpace(32, metric, PQConfig(subvectors=8, train_iters=5), keep_originals=keep)
    space.train(data[:500])
    index = HNSWIndex(space, HNSWConfig(m=6, ef_construction=40))
    for i, v in enumerate(data[:rows]):
        index.add(i, v)
    return index


def one_candidate_at_a_time(index, space, pool, m):
    selected, discarded = [], []
    for dist, cand in pool:
        if len(selected) >= m:
            break
        if not selected or all(d >= dist for d, _ in index._dists_from(cand, selected)):
            selected.append(cand)
        else:
            discarded.append(cand)
    return selected, discarded


@pytest.mark.parametrize("keep", [True, False])
@pytest.mark.parametrize("metric", [Metric.L2, Metric.COSINE])
def test_the_quantised_neighbour_heuristic_builds_the_graph_of_the_one_by_one_loop(
    data, monkeypatch, metric, keep
):
    def build():
        index = quantised_index(data, metric, keep)
        for key in range(0, 60, 3):  # erasure repairs lists with the same heuristic
            index.purge(key)
        return index._links, index._parent, [index.search(q, 10) for q in data[1000:1020]]

    built = build()
    monkeypatch.setattr(HNSWIndex, "_diversify_quantised", one_candidate_at_a_time)
    assert build() == built


@pytest.mark.parametrize("keep", [True, False])
def test_choosing_neighbours_asks_a_quantised_space_at_most_once_per_neighbour(
    data, monkeypatch, keep
):
    index = quantised_index(data, Metric.L2, keep)
    space, calls = index.space, []
    for name in ("distances_among", "distance_between"):
        real = getattr(space, name)
        monkeypatch.setattr(space, name, lambda a, b, real=real: calls.append(a) or real(a, b))
    pool = [(float(d), k) for k, d in enumerate(space.distances(data[700], np.arange(200)))]
    assert len(index._select_neighbors(-1, pool, 6)) == 6
    assert len(calls) <= 6


def test_pq_space_reports_compression(data):
    from annex.config import PQConfig as _PQ

    space = PQSpace(32, Metric.COSINE, _PQ(subvectors=8, train_iters=5), keep_originals=False)
    space.train(data[:500])
    for i, v in enumerate(data[:100]):
        space.set(i, v)
    assert space.compression_ratio() == 16.0
    assert space.code_bytes() < 32 * 4 * 100
    assert space.memory_bytes() == space.code_bytes()


def test_pq_rerank_improves_recall(tmp_path):
    from annex import Database
    from annex.bench.datasets import clustered_dataset, query_set
    from annex.bench.suite import exact_ground_truth, recall_at_k
    from annex.config import PQConfig as _PQ

    data = clustered_dataset(1500, 32, clusters=12, seed=4)
    queries = query_set(data, 25, seed=5)
    truth = exact_ground_truth(data, queries, 10, Metric.COSINE)

    def recall(rerank: int) -> float:
        db = Database(tmp_path / f"pq{rerank}")
        coll = db.create_collection(
            "c", dim=32, index="hnsw_pq", pq=_PQ(subvectors=8, rerank_factor=rerank)
        )
        coll.planner.small_collection_threshold = 0
        coll.planner.scan_speedup = 0.001
        for i, v in enumerate(data):
            coll.upsert(f"d{i}", v)
        found = [[int(h.id[1:]) for h in coll.search(q, k=10, ef=128)] for q in queries]
        return recall_at_k(found, truth, 10)

    assert recall(8) >= recall(1)


@pytest.mark.parametrize("metric", ["l2", "cosine", "dot"])
def test_a_fresh_codes_only_collection_takes_writes_and_answers_before_and_after_training(
    tmp_path, metric
):
    """Before the quantiser has trained, the only copy of a row is the pending one; reads used to ignore it (T121)."""
    from annex import Database
    from annex.config import PQConfig

    rows = np.random.default_rng(0).normal(size=(1100, 8)).astype(np.float32)
    with Database(tmp_path / "db") as db:
        c = db.create_collection(
            "c", 8, index="hnsw_pq", metric=metric, pq=PQConfig(subvectors=4, keep_originals=False)
        )
        for i in range(40):
            c.upsert(f"d{i}", rows[i])
        assert not c._index.space.is_trained and len(c) == 40
        assert (
            c.search(rows[7], k=1).ids() == ["d7"]
            if metric != "dot"
            else len(c.search(rows[7], k=3).ids()) == 3
        )
        c.erase("d7")
        assert "d7" not in c.search(rows[7], k=5).ids()
        c.upsert_many({"id": f"d{i}", "vector": rows[i]} for i in range(40, len(rows)))
        assert c._index.space.is_trained and not c._index.space._pending
        assert len(c.search(rows[900], k=5).ids()) == 5


def test_a_search_that_training_lands_in_the_middle_of_runs_again(tmp_path, monkeypatch):
    """Training moves rows from the pending copies to codes; a lock-free search over that moment must not keep what it
    read (T121). The write is made from inside the search, so the overlap is certain."""
    from annex import Database
    from annex.config import PQConfig

    rows = np.random.default_rng(1).normal(size=(300, 8)).astype(np.float32)
    with Database(tmp_path / "db") as db:
        c = db.create_collection(
            "c",
            8,
            index="hnsw_pq",
            metric="l2",
            pq=PQConfig(subvectors=4, train_sample=300, keep_originals=False),
        )
        c.upsert_many({"id": f"d{i}", "vector": rows[i]} for i in range(299))
        space = c._index.space
        assert not space.is_trained
        real, calls = space.exact_distances, []

        def overlapped(query, keys):
            calls.append(len(keys))
            if len(calls) == 1:
                c.upsert("d299", rows[299])  # crosses the training threshold
            return real(query, keys)

        monkeypatch.setattr(space, "exact_distances", overlapped)
        found = c.search(rows[7], k=1).ids()
        assert space.is_trained and c._epoch % 2 == 0
        assert len(calls) == 2 and len(found) == 1
