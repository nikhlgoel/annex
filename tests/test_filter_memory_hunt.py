"""Regressions from the filtering and agent-memory bug hunt."""

from __future__ import annotations

import json
import os
import sys
import threading

import numpy as np
import pytest

from annex import Database
from annex import activation as activation_module
from annex.authority import Principal, ScopedCollection
from annex.errors import QueryError
from annex.query.planner import QueryPlanner
from annex.recall import recall_report, verify_recall_report

ALICE = Principal("alice", write=("user:alice",), read=("user:alice",))


def _plain(tmp_path, dim=2, **kw):
    return Database(tmp_path / "db").create_collection("m", dim=dim, metric="l2", **kw)


def _put(view, doc_id, vector, **doc):
    view.upsert_many([{"id": doc_id, "vector": vector, **doc}])


def _scoped(tmp_path):
    col = _plain(tmp_path, dim=4, index="flat", scoped=True)
    return col, ScopedCollection(col, ALICE)


def test_a_range_mask_built_across_a_rebuild_is_not_reused(tmp_path):
    col = _plain(tmp_path)
    rows = 1200
    vectors = np.random.default_rng(1).normal(size=(rows, 2)).astype(np.float32)
    docs = [{"id": f"d{i}", "vector": vectors[i], "metadata": {"n": i}} for i in range(rows)]
    col.upsert_many(docs)
    col.upsert_many(docs[: rows // 2])  # dead versions, so a rebuild renumbers the keys
    wanted = {"n": {"$gte": 0}}
    real = col._lock
    waiting, release, held = threading.Event(), threading.Event(), [None]

    class Gate:
        """The lock, except that one reader is left waiting for it inside ``_broad_range_mask``."""

        def __enter__(self):
            if (
                threading.current_thread() is held[0]
                and sys._getframe(1).f_code.co_name == "_broad_range_mask"
            ):
                waiting.set()
                release.wait(30)
            return real.__enter__()

        def __exit__(self, *exc):
            return real.__exit__(*exc)

        def acquire(self, *args, **kwargs):
            return real.acquire(*args, **kwargs)

        def release(self):
            return real.release()

    for _ in range(3):
        col.search(vectors[0], filter=wanted, k=10)
    col.upsert("d0", vectors[0], {"n": 0})
    col._lock = Gate()
    reader = threading.Thread(target=lambda: col.search(vectors[0], filter=wanted, k=10))
    held[0] = reader
    reader.start()
    assert waiting.wait(30)
    col.rebuild_index()
    for _ in range(3):
        col.search(vectors[0], filter={"n": {"$gte": 1}}, k=10)
    release.set()
    reader.join(30)
    col._lock = real

    col.planner = QueryPlanner(
        small_collection_threshold=0, scan_speedup=1e-6, exact_preference=1e-9
    )
    found = 0
    queries = vectors[::12]
    for query in queries:
        got = col.search(query, filter=wanted, k=10, ef=300)
        found += len(
            set(got.ids()) & set(col.search(query, filter=wanted, k=10, certify=True).ids())
        )
    assert found / (10 * len(queries)) > 0.95


@pytest.mark.parametrize(
    "extra", [{"as_of": "2100-01-01T00:00:00Z"}, {"time_from": "2000-01-01T00:00:00Z"}]
)
def test_strict_diagnoses_only_the_callers_filter(tmp_path, extra):
    _, view = _scoped(tmp_path)
    _put(view, "1", np.ones(4, dtype=np.float32), metadata={"tag": "x"})
    result = view.search(np.ones(4, dtype=np.float32), strict=True, **extra)
    assert "diagnostics" not in result.plan
    with pytest.raises(QueryError, match="unknown field"):
        view.search(np.ones(4, dtype=np.float32), filter={"nope": 1}, strict=True, **extra)


def test_a_use_whose_write_failed_is_not_counted(tmp_path, monkeypatch):
    col, view = _scoped(tmp_path)
    _put(view, "1", np.ones(4, dtype=np.float32))
    real = os.fsync

    def full(fd):
        monkeypatch.setattr(activation_module.os, "fsync", real)
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(activation_module.os, "fsync", full)
    with pytest.raises(OSError):
        view.mark_used(["1"], session="s1")
    assert view.mark_used(["1"], session="s1") == 1
    assert view.mark_used(["1"], session="s1") == 0
    # the failed write may have left its line behind: it must still count once after a reopen
    reread = activation_module.ActivationLog(col._activation_log().path.parent)
    engine_id = next(iter(reread.ids()))
    assert len(reread.uses_of("alice", engine_id)) == 1


def test_history_follows_only_links_that_point_back(tmp_path):
    _, view = _scoped(tmp_path)
    vector = np.ones(4, dtype=np.float32)
    _put(view, "1", vector)
    view.supersede("1", {"id": "1b", "vector": vector})
    view.delete("1b")
    _put(view, "1b", vector, text="unrelated")
    assert [h.id for h in view.history("1")] == ["1"]
    _put(view, "2", vector)
    view.supersede("2", {"id": "2b", "vector": vector})
    _put(view, "2", vector, text="rewritten")
    assert [h.id for h in view.history("2b")] == ["2b"]
    assert [h.id for h in view.history("2")] == ["2"]


@pytest.mark.parametrize("operand", [np.float32(0.1), np.float16(0.1)])
def test_the_payload_index_only_narrows_for_numpy_operands(tmp_path, operand):
    col = _plain(tmp_path, index="flat")
    for i, p in enumerate([0.1, 0.5, 0.9]):
        col.upsert(f"d{i}", np.array([i, 0], dtype=np.float32), {"p": p})
    for spec in ({"p": operand}, {"p": {"$in": [operand]}}, {"$or": [{"p": operand}, {"p": 0.9}]}):
        indexed = set(col.search(np.zeros(2, dtype=np.float32), filter=spec, k=5).ids())
        scanned = set(
            col.search(np.zeros(2, dtype=np.float32), filter={"$not": {"$not": spec}}, k=5).ids()
        )
        assert indexed == scanned, spec


def _report(tmp_path):
    col = _plain(tmp_path, dim=4)
    for i in range(30):
        col.upsert(f"d{i}", np.random.default_rng(i).normal(size=4).astype(np.float32))
    queries = np.random.default_rng(99).normal(size=(5, 4)).astype(np.float32)
    return recall_report(col, queries, k=3)


@pytest.mark.parametrize("member", ["k", "seed"])
def test_a_hostile_recall_report_fails_the_check_without_raising(tmp_path, member):
    report = json.loads(json.dumps(_report(tmp_path)))
    assert verify_recall_report(report)["ok"]
    node = report if member == "k" else report["recall"]["interval"]
    node[member] = float("inf")
    assert not verify_recall_report(report)["ok"]


@pytest.mark.parametrize("member", ["found", "count", "k", "resamples"])
def test_a_recall_report_is_not_read_by_truncating_its_numbers(tmp_path, member):
    report = json.loads(json.dumps(_report(tmp_path)))
    node, key = {
        "found": (report["per_query"]["found"], 0),
        "count": (report["queries"], "count"),
        "k": (report, "k"),
        "resamples": (report["recall"]["interval"], "resamples"),
    }[member]
    node[key] += 0.5
    assert not verify_recall_report(report)["ok"]


@pytest.mark.parametrize("bad", ["closed", "foreign", 3])
def test_an_unusable_snapshot_is_refused(tmp_path, bad):
    db = Database(tmp_path / "db")
    col = db.create_collection("a", dim=2, index="flat", metric="l2")
    other = db.create_collection("b", dim=2, index="flat", metric="l2")
    vector = np.zeros(2, dtype=np.float32)
    col.upsert("1", vector)
    if bad == "closed":
        snapshot = col.snapshot()
        snapshot.close()
    elif bad == "foreign":
        snapshot = other.snapshot()
    else:
        snapshot = 3
    with pytest.raises(QueryError, match="snapshot"):
        col.search(vector, snapshot=snapshot)
    with pytest.raises(QueryError, match="snapshot"):
        col.search_many(vector[None], snapshot=snapshot)


def test_a_dotted_metadata_key_is_explained(tmp_path):
    col = _plain(tmp_path, index="flat")
    col.upsert("1", np.zeros(2, dtype=np.float32), {"a.b": 1})
    with pytest.raises(QueryError, match="dot"):
        col.search(np.zeros(2, dtype=np.float32), filter={"a.b": 1}, strict=True)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"oversample": float("inf")},
        {"oversample": float("nan")},
        {"oversample": "2"},
        {"ef": "2"},
        {"rrf_k": 10**400},
        {"weights": (10**400, 1)},
        {"filter": []},
        {"filter": 0},
        {"filter": ""},
        {"filter": {"a": {1: 2}}},
    ],
)
def test_malformed_search_arguments_raise_query_errors(tmp_path, kwargs):
    col = _plain(tmp_path, index="flat")
    col.upsert("1", np.zeros(2, dtype=np.float32), {"a": 1}, text="word")
    with pytest.raises(QueryError):
        col.search(np.zeros(2, dtype=np.float32), text="word", **kwargs)


def test_nin_with_a_set_keeps_list_valued_fields(tmp_path):
    col = _plain(tmp_path, index="flat")
    col.upsert("1", np.zeros(2, dtype=np.float32), {"t": ["q"]})
    col.upsert("2", np.zeros(2, dtype=np.float32), {"t": "z"})
    zero = np.zeros(2, dtype=np.float32)
    as_list = col.search(zero, filter={"t": {"$nin": ["z"]}}).ids()
    assert col.search(zero, filter={"t": {"$nin": {"z"}}}).ids() == as_list == ["1"]


def test_strict_accepts_filters_that_match(tmp_path):
    col = _plain(tmp_path, index="flat")
    zero = np.zeros(2, dtype=np.float32)
    col.upsert("1", zero, {"f": True, "p": 0})
    for spec in (
        {"f": 1},
        {"p": {"$lt": np.int64(1)}},
        {"p": np.float32(0.0)},
        {"f": np.bool_(True)},
    ):
        assert col.search(zero, filter=spec, strict=True).ids() == ["1"], spec


@pytest.mark.parametrize("n,resamples", [(1, 100), (7, 3000), (1000, 2500), (3, 400_000)])
def test_resampling_in_blocks_draws_what_one_call_drew(n, resamples):
    from annex.recall import _interval

    truth = np.full(n, 10, dtype=np.int64)
    found = np.random.RandomState(5).randint(0, 11, size=n).astype(np.int64)
    idx = np.random.RandomState(3).randint(0, n, size=(resamples, n))
    ratio = np.sort(found[idx].sum(axis=1) / truth[idx].sum(axis=1), kind="stable")
    low, high = _interval(found, truth, 0.95, resamples, 3)
    assert low == ratio[int(np.floor(0.025000000000000022 * resamples))]
    assert (
        high == ratio[min(resamples - 1, int(np.ceil((1 - 0.025000000000000022) * resamples)) - 1)]
    )
