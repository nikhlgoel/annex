"""Readers take no lock; a search must never fail, nor answer from a state that never existed, because of a writer.

Three ways it used to (stress probe, one thread writing, others searching the same collection):

* a delete and a vacuum between the moment a search picked its snapshot and the moment it read a version back: the
  vacuum did not know the search, dropped versions the search could still see, and the search raised ``KeyError``;
* an erasure in the same window: ``KeyError`` from the hits, the dense certificate or the hybrid certificate;
* a write during a lexical search: the scan iterated postings, or the version table, while they grew
  (``RuntimeError: dictionary changed size during iteration``); and BM25 statistics read in the middle of a write
  belonged to no snapshot, so scores (and the certificate of a text query) depended on a write in flight.

The first tests put the writer at the exact point in the search where it did damage, so they fail the same way on
every run; the last one is the bounded stress loop the probe ran (seeded, about a second per case).
"""

from __future__ import annotations

import random
import sys
import threading
import time

import numpy as np
import pytest

from annex import Database
from annex.config import HNSWConfig

DIM = 8
WORDS = ["alpha", "beta", "gamma", "delta", "vector", "graph", "index", "query"]
N = 300  # above the planner's sample size, so no reader takes the collection lock to estimate selectivity
FILTERS = [None, {"g": 3}, {"p": {"$lt": 150}}, {"$or": [{"g": 1}, {"p": {"$lt": 20}}]}]


def build(tmp_path, kind: str = "flat", scoped: bool = False):
    db = Database(tmp_path / "db")
    kw = {"hnsw": HNSWConfig(m=6, ef_construction=16, ef_search=32)} if kind == "hnsw" else {}
    coll = db.create_collection("c", dim=DIM, metric="l2", index=kind, **kw)
    rng = np.random.default_rng(7)
    words = random.Random(7)
    records = []
    for i in range(N):
        meta: dict = {"g": i % 10, "p": float(i)}
        if scoped:
            meta["_scope"] = f"s{i % 3}"
        text = " ".join(words.choice(WORDS) for _ in range(6))
        records.append(
            {
                "id": f"d{i}",
                "vector": rng.normal(size=DIM).astype(np.float32),
                "metadata": meta,
                "text": text,
            }
        )
    coll.upsert_many(records)
    return db, coll


def vec(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=DIM).astype(np.float32)


def ranked(result) -> list[tuple[str, float]]:
    return [(h.id, h.score) for h in result.hits]


def once(fn):
    """``fn`` wrapped to run its side effect the first time only."""
    fired: list = []

    def wrapper(*args, **kwargs):
        if not fired:
            fired.append(fn())
        return fired

    return wrapper


# ---------------------------------------------------------------------------------------------- deterministic interleavings
@pytest.mark.parametrize("kind", ["flat", "hnsw"])
@pytest.mark.parametrize("spec", FILTERS)
def test_a_vacuum_during_a_search_keeps_every_version_the_search_can_see(tmp_path, kind, spec):
    db, coll = build(tmp_path, kind)
    q = vec(1)
    want = coll.search(q, k=10, filter=spec)
    ids = [h.id for h in want.hits]
    assert ids

    def delete_and_vacuum():
        for d in ids:  # every hit dies after the search chose its snapshot ...
            coll.delete(d)
        return coll.vacuum()  # ... and is vacuumed while the search still holds it

    merge, hook = coll._merge, once(delete_and_vacuum)

    def merge_then_write(*args, **kwargs):
        out = merge(*args, **kwargs)
        hook()
        return out

    coll._merge = merge_then_write
    try:
        got = coll.search(q, k=10, filter=spec)
    finally:
        del coll._merge
    assert ranked(got) == ranked(want)  # the answer of the snapshot the search started at
    assert coll.vacuum() == len(ids)  # and once it is over, its versions are reclaimed
    db.close()


@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize("text", [None, "alpha graph"])
@pytest.mark.parametrize("certify", [False, True])
def test_an_erasure_during_a_search_is_not_an_error(tmp_path, pinned, text, certify):
    db, coll = build(tmp_path)
    q = vec(2)
    snap = coll.snapshot() if pinned else None
    top = coll.search(q, k=10, text=text, snapshot=snap).hits[0].id
    hook = once(lambda: coll.erase(top))
    stage = (
        "_merge" if not certify or text else "_exact_search"
    )  # after the dense certificate's rows are chosen
    real = getattr(coll, stage)

    def run_then_erase(*args, **kwargs):
        out = real(*args, **kwargs)
        hook()
        return out

    setattr(coll, stage, run_then_erase)
    try:
        got = coll.search(q, k=10, text=text, snapshot=snap, certify=certify)
    finally:
        delattr(coll, stage)
    assert top not in [h.id for h in got.hits]
    again = coll.search(q, k=10, text=text, snapshot=snap, certify=certify)
    assert ranked(got) == ranked(
        again
    )  # the answer once the erasure is complete, never one from half of it
    if certify:
        assert coll.verify(got.certificate, q)["ok"]
    if pinned:
        assert got.plan["redactions_since_snapshot"] == 1
        snap.close()
    db.close()


@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize("certify", [False, True])
def test_a_write_during_the_lexical_scan_is_not_an_error(tmp_path, pinned, certify):
    db, coll = build(tmp_path)
    snap = coll.snapshot() if pinned else None
    want = coll.search(None, text="alpha beta", k=10, snapshot=snap)

    def write():  # new documents with the query's words: their postings grow while the scan walks them
        for j in range(5):
            coll.upsert(f"new{j}", vec(100 + j), {"g": 0}, text="alpha beta alpha beta")

    visibility, hook = coll._visibility, once(write)

    def visibility_with_a_writer(*args, **kwargs):
        allow = visibility(*args, **kwargs)

        def allow_after_a_write(key):
            hook()
            return allow(key)

        return allow_after_a_write

    coll._visibility = visibility_with_a_writer
    try:
        got = coll.search(None, text="alpha beta", k=10, snapshot=snap, certify=certify)
    finally:
        del coll._visibility
    assert ranked(got) == ranked(want)
    if certify:
        assert coll.verify(got.certificate, None)["ok"]
    if pinned:
        snap.close()
    db.close()


@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize("scoped", [False, True])
@pytest.mark.parametrize("certify", [False, True])
def test_lexical_scores_never_come_from_half_a_write(tmp_path, pinned, scoped, certify):
    """The writer stops after taking the old version of ``d0`` out of the BM25 statistics and before adding the new one;
    a search in that window must still score with the statistics of a snapshot."""
    db, coll = build(tmp_path, scoped=scoped)
    groups = (lambda s: s != "s2") if scoped else None
    snap = coll.snapshot() if pinned else None
    want = coll.search(None, text="alpha beta", k=10, snapshot=snap, scope_visible=groups)
    bm25 = coll._bm25
    real_add = bm25.add
    mid, go = threading.Event(), threading.Event()

    def paused_add(*args, **kwargs):
        mid.set()
        go.wait(10)
        return real_add(*args, **kwargs)

    bm25.add = paused_add
    meta = {"g": 0, "p": 0.0, **({"_scope": "s0"} if scoped else {})}
    writer = threading.Thread(
        target=coll.upsert, args=("d0", vec(5), meta), kwargs={"text": "alpha alpha alpha"}
    )
    writer.start()
    try:
        assert mid.wait(10)
        got = coll.search(
            None, text="alpha beta", k=10, snapshot=snap, scope_visible=groups, certify=certify
        )
    finally:
        go.set()
        writer.join(10)
        del bm25.add
    assert ranked(got) == ranked(want)
    if (
        certify and not scoped
    ):  # (a scoped certificate needs the scoped layer's corpus filter to verify)
        assert coll.verify(got.certificate, None)["ok"]
    if pinned:
        snap.close()
    db.close()


class _SlowItems(dict):
    """A version table whose ``items()`` calls ``hook`` after the first item (a writer gets in mid-walk)."""

    hook = None

    def items(self):  # type: ignore[override]
        for i, kv in enumerate(list(super().items())):
            if i == 1 and self.hook is not None:
                self.hook()
            yield kv


def test_a_payload_list_built_beside_a_writer_misses_nothing(tmp_path):
    """The first ``{"g": ...}`` query builds the field's lists by walking the version table. A write that lands during
    the walk used to be missed, for good: the list was then kept current only from the next write on."""
    db, coll = build(tmp_path)
    table = _SlowItems(coll._versions)
    coll._versions = table
    writer = threading.Thread(target=coll.upsert, args=("late", vec(9), {"g": 3, "p": 1.0}))

    def write_now():
        table.hook = None
        writer.start()
        writer.join(
            0.3
        )  # the old code let it through at once; now it waits until the lists are built

    table.hook = write_now
    coll.search(vec(1), k=5, filter={"g": 3})
    writer.join(10)
    assert "late" in coll.ids_where("g", 3)
    assert "late" in [h.id for h in coll.search(vec(9), k=1, filter={"g": 3}).hits]
    db.close()


def test_a_range_slice_is_not_torn_by_an_insert(tmp_path):
    """``range_keys`` bisects the sorted list, then slices it: an insertion in between shifted the list, and the slice
    dropped the last matching key (an exact candidate set: no predicate ran to notice)."""
    db, coll = build(tmp_path)
    payload = coll._payload
    span = payload._span
    calls = [0]

    def span_then_insert(*args, **kwargs):
        out = span(*args, **kwargs)
        calls[0] += 1
        if calls[0] == 2:  # 1: range_count, 2: range_keys (between its bisections and its slice)
            coll.upsert("early", vec(9), {"g": 0, "p": -1.0})  # sorts first: shifts every pair
        return out

    payload._span = span_then_insert
    try:
        got = coll.search(vec(1), k=50, filter={"p": {"$lt": 20}})
    finally:
        del payload._span
    assert calls[0] >= 2
    assert sorted(h.id for h in got.hits) == sorted(f"d{i}" for i in range(20))
    db.close()


def test_a_search_leaves_no_snapshot_pinned_even_when_it_fails(tmp_path):
    db, coll = build(tmp_path, scoped=True)

    def refuse(scope):
        raise ValueError("no")

    coll.search(vec(1), text="alpha", k=5)
    with pytest.raises(ValueError):
        coll.search(None, text="alpha", k=5, scope_visible=refuse)
    assert len(coll._snapshots) == 0
    coll.delete("d0")
    assert coll.vacuum() == 1
    db.close()


# ---------------------------------------------------------------------------------------------- bounded stress
@pytest.mark.parametrize("kind", ["flat", "hnsw"])
@pytest.mark.parametrize("scenario", ["delete_vacuum", "erase", "text_snapshot"])
def test_readers_and_a_writer_that_deletes_vacuums_erases_or_rewrites_text(
    tmp_path, kind, scenario
):
    db, coll = build(tmp_path, kind)
    stop = threading.Event()
    errors: list[str] = []
    done = [0]

    def writer():
        rng = np.random.default_rng(11)
        words = random.Random(11)
        n = 0
        try:
            while not stop.is_set():
                n += 1
                doc = f"d{int(rng.integers(N))}"
                text = " ".join(words.choice(WORDS) for _ in range(5))
                if scenario == "delete_vacuum":
                    coll.upsert(
                        doc,
                        rng.normal(size=DIM).astype(np.float32),
                        {"g": n % 10, "p": float(n % N)},
                        text=text,
                    )
                    coll.delete(f"d{int(rng.integers(N))}")
                    if n % 3 == 0:
                        coll.vacuum()
                elif scenario == "erase":
                    coll.upsert(
                        f"e{n}",
                        rng.normal(size=DIM).astype(np.float32),
                        {"g": n % 10, "p": float(n % N)},
                        text=text,
                    )
                    coll.erase(f"e{n - 1}" if n % 2 else doc)
                else:
                    coll.upsert(
                        doc,
                        rng.normal(size=DIM).astype(np.float32),
                        {"g": n % 10, "p": float(n % N)},
                        text=text,
                    )
                    coll.upsert(
                        f"t{n}",
                        rng.normal(size=DIM).astype(np.float32),
                        {"g": n % 10, "p": 1.0},
                        text=text,
                    )
        except BaseException as exc:  # noqa: BLE001 - reported by the main thread
            errors.append(f"writer: {type(exc).__name__}: {exc}")

    def reader(seed: int):
        rng = np.random.default_rng(seed)
        snap = coll.snapshot()
        q = vec(seed)
        # what this reader's snapshot answers: it must answer the same while the writer runs (no erasure scenario)
        base_text = ranked(coll.search(None, text="alpha beta", k=10, snapshot=snap))
        base_dense = ranked(coll.search(q, k=10, snapshot=snap))
        ops = [
            "search",
            "search_eq",
            "search_or",
            "search_range",
            "text",
            "text@snap",
            "certify",
            "certify_text",
        ]
        try:
            while not stop.is_set():
                op = ops[int(rng.integers(len(ops)))]
                try:
                    if op.startswith("search"):
                        spec = FILTERS[ops.index(op)]
                        coll.search(rng.normal(size=DIM).astype(np.float32), k=10, filter=spec)
                    elif op == "text":
                        res = coll.search(
                            None, text="alpha beta", k=10, certify=scenario == "text_snapshot"
                        )
                        if (
                            res.certificate is not None
                        ):  # nothing is vacuumed here: the certificate must check
                            assert coll.verify(res.certificate, None)["ok"], "text certificate"
                    elif op == "text@snap":
                        got = ranked(coll.search(None, text="alpha beta", k=10, snapshot=snap))
                        assert scenario == "erase" or got == base_text, (
                            "text at a pinned snapshot changed"
                        )
                        if kind == "flat":
                            got = ranked(coll.search(q, k=10, snapshot=snap))
                            assert scenario == "erase" or got == base_dense, (
                                "dense at a pinned snapshot changed"
                            )
                    else:
                        res = coll.search(
                            q,
                            k=10,
                            text="graph" if op == "certify_text" else None,
                            snapshot=snap,
                            certify=True,
                        )
                        if (
                            scenario != "erase"
                        ):  # the rows are pinned by the snapshot: the certificate must check
                            assert coll.verify(res.certificate, q)["ok"], op
                    done[0] += 1
                except BaseException as exc:  # noqa: BLE001
                    errors.append(f"{op}: {type(exc).__name__}: {exc}")
                    if len(errors) > 20:
                        return
        finally:
            snap.close()

    old = sys.getswitchinterval()
    sys.setswitchinterval(
        1e-5
    )  # switch threads often, so the windows the writer needs come up within a second
    try:
        threads = [threading.Thread(target=reader, args=(s,)) for s in range(3)]
        threads.append(threading.Thread(target=writer))
        for t in threads:
            t.start()
        time.sleep(1.0)
        stop.set()
        for t in threads:
            t.join(timeout=60)
    finally:
        sys.setswitchinterval(old)
    assert not errors, errors[:5]
    assert done[0] > 10
    coll._check_visibility_arrays()
    db.close()
