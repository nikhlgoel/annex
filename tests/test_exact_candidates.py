"""The exact search's candidate step in one kernel call: the rows, threshold, answers and certificates of the old path.

``kernel._candidates`` (NumPy over the fast values) is the definition; ``exact_candidates`` of the extension has to keep
the same rows from the same fast values.
"""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest

from annex import Database, kernel
from annex.query.filter import compile_filter
from annex.types import Metric

pytestmark = pytest.mark.skipif(
    not (kernel.HAS_NATIVE and kernel.HAS_CANDIDATES),
    reason="the installed annex-kernel has no exact_candidates",
)

METRICS = list(Metric)


def awkward(seed: int, n: int, dim: int, *, wild: bool) -> np.ndarray:
    """Small integers (ties), zero rows, duplicate rows and, when ``wild``, values that overflow and underflow f32."""
    rng = np.random.default_rng(seed)
    data = rng.integers(-2, 3, size=(n, dim)).astype(np.float32)
    data[n // 7 :: 11] = 0.0
    data[n // 3 : n // 3 + 40] = data[1]
    if wild:
        picks = rng.integers(0, 60, size=(n, dim))
        for value, pick in ((3e38, 0), (-3e38, 1), (1e-42, 2), (1e19, 3)):
            data[picks == pick] = value
    return np.ascontiguousarray(data)


def key_sets(n: int) -> list[np.ndarray | None]:
    every = np.arange(n, dtype=np.int64)
    return [None, every[1::3], every[::-7], np.repeat(every[5:60], 3)]


def rows_of(data: np.ndarray, keys: np.ndarray | None) -> int:
    return len(data) if keys is None else keys.size


def fast_of(data, keys, query, metric) -> np.ndarray:
    if keys is None:
        return kernel.fast_scan(data, query, metric)
    return kernel.fast_gather(data, keys, query, metric)


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("dim", [1, 7, 33, 128])
@pytest.mark.parametrize("wild", [False, True])
def test_the_kernel_keeps_the_rows_and_threshold_of_the_definition(metric, dim, wild):
    n = 900
    data = awkward(dim, n, dim, wild=wild)
    norms = kernel.row_norms(data)
    norms[[2, 500]] = np.inf  # a row whose norm is unknown is always a candidate
    pruned = 0
    for query in (data[1].copy(), data[3] * 0.5, np.zeros(dim, dtype=np.float32), data[9]):
        query = np.ascontiguousarray(query, dtype=np.float32)
        qnorm = float(kernel.row_norms(query.reshape(1, -1))[0])
        for keys in key_sets(n):
            size = rows_of(data, keys)
            fast = fast_of(data, keys, query, metric)
            sel = None if metric is Metric.L2 else norms if keys is None else norms[keys]
            for k in (1, 10, 100, size - 1):
                want_info: dict = {}
                got_info: dict = {}
                want = kernel._candidates(fast, sel, qnorm, metric, k, dim, want_info)
                got = kernel._candidates_native(
                    data, norms, query, qnorm, metric, k, keys, got_info
                )
                assert (want is None) == (got is None), (k, size)
                if want is not None:
                    assert got.dtype == np.int64
                    np.testing.assert_array_equal(got, want)
                    pruned += got.size < size
                assert got_info == want_info
    # the cases are not all "keep everything" (huge values can make them so)
    assert pruned or wild


def answer(data, norms, query, metric, k, keys, proof=None):
    ranked, dists = kernel.exact_topk(data, norms, query, metric, k, keys, proof=proof)
    return ranked.tolist(), [float(d).hex() for d in dists]


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("wild", [False, True])
def test_the_answers_are_those_of_the_old_path_and_of_numpy(metric, wild, monkeypatch):
    n, dim = 1200, 24
    data = awkward(5, n, dim, wild=wild)
    norms = kernel.row_norms(data)
    cases = [
        (query, keys, k)
        for query in (data[1], data[4], np.zeros(dim, dtype=np.float32))
        for keys in key_sets(n)
        for k in (1, 10, 41, n + 5)
    ]

    def run(with_proof: bool):
        out = []
        for query, keys, k in cases:
            proof: dict | None = {} if with_proof else None
            out.append((answer(data, norms, query, metric, k, keys, proof), proof))
        return out

    new = run(True)
    monkeypatch.setattr(kernel, "HAS_CANDIDATES", False)
    old = run(True)
    assert new == old  # the same kernel estimates: also the same candidate count and threshold
    monkeypatch.setattr(kernel, "HAS_NATIVE", False)
    assert [a for a, _ in run(False)] == [a for a, _ in new]


BACKENDS = """
import sys
import numpy as np
from annex import kernel
from annex.types import Metric

if sys.argv[1] == "numpy":
    kernel.HAS_NATIVE = False
rng = np.random.default_rng(11)
data = np.ascontiguousarray(rng.integers(0, 4, size=(3000, 96)).astype(np.float32))
data[700:760] = data[2]
norms = kernel.row_norms(data)
for metric in Metric:
    for keys in (None, np.arange(1, 3000, 4)):
        for query in (data[2], data[8]):
            proof = {}
            ranked, dists = kernel.exact_topk(data, norms, query, metric, 10, keys, proof=proof)
            print(metric.value, ranked.tolist(), [float(d).hex() for d in dists], sorted(proof.items()))
"""


def test_every_backend_gives_the_same_answers_and_candidates():
    """Small integers: every f32 estimate is exact, so the candidate sets have to agree as well as the answers."""

    def run(backend: str) -> str:
        env = dict(os.environ)
        env.pop("ANNEX_KERNEL_ISA", None)
        if backend == "scalar":
            env["ANNEX_KERNEL_ISA"] = "scalar"
        done = subprocess.run(
            [sys.executable, "-c", BACKENDS, backend], env=env, capture_output=True, text=True
        )
        assert done.returncode == 0, done.stderr
        return done.stdout

    native = run("native")
    assert native.count("\n") == 12
    assert run("scalar") == native
    assert run("numpy") == native


@pytest.mark.parametrize("metric", ["l2", "cosine", "dot"])
def test_certificates_and_filtered_searches_do_not_change(tmp_path, metric, monkeypatch):
    rng = np.random.default_rng(3)
    vectors = rng.standard_normal((2500, 32)).astype(np.float32)
    vectors[100:130] = vectors[7]
    with Database(tmp_path / "db") as db:
        c = db.create_collection("c", dim=32, metric=metric, index="flat")
        c.upsert_many(
            [{"id": f"d{i}", "vector": v, "metadata": {"g": i % 10}} for i, v in enumerate(vectors)]
        )
        queries = [vectors[7], rng.standard_normal(32).astype(np.float32)]

        def run():
            out = []
            for q in queries:
                for flt in (None, {"g": 3}, {"g": {"$in": [1, 2]}}):
                    res = c.search(q, k=10, filter=flt, certify=True)
                    assert c.verify(res.certificate, q)["ok"]
                    plain = c.search(q, k=10, filter=flt)
                    hits = [(h.id, h.score.hex()) for h in plain.hits]
                    out.append((res.certificate, [(h.id, h.score.hex()) for h in res.hits], hits))
            return out

        new = run()
        monkeypatch.setattr(kernel, "HAS_CANDIDATES", False)
        assert run() == new


def test_filtered_keys_are_the_same_whether_sorted_or_masked(tmp_path):
    """``_live_keys`` orders a large candidate set through a mask and a small one by sorting: the keys a walk gives."""
    with Database(tmp_path / "db") as db:
        c = db.create_collection("c", dim=4, metric="l2", index="flat")
        rows = [
            {"id": f"d{i}", "vector": [i, 0, 0, 0], "metadata": {"g": i % 3}} for i in range(6400)
        ]
        c.upsert_many(rows)
        before = c.snapshot()
        for i in range(0, 6400, 7):
            c.delete(f"d{i}")
        c.upsert_many(rows[:500])
        for snap in (before.seq, c.current_seq):
            visible = [k for k, v in c._versions.items() if v.visible_at(snap)]
            # a hundred is the largest candidate set that is still sorted (6,900 versions >> 6 is 107)
            for size in (0, 1, 100, 200, 5000, len(c._versions)):
                candidates = set(list(c._versions)[-size:]) if size else set()
                filt = compile_filter({"g": {"$gte": 0}})
                got = c._live_keys(snap, None, candidates, filt=filt, exact=True)
                assert got.dtype == np.int64
                assert got.tolist() == [k for k in visible if k in candidates]
