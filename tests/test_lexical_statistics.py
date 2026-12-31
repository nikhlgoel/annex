"""The BM25 statistics of a snapshot are taken off the running counters, not counted over its documents (L24).

Every answer is compared with the counting they replace (``statistics(universe=keys the snapshot sees)``), beside a
writer in the middle of a write, at old snapshots, for scopes, and across vacuum, erasure, rebuild and reopen."""

from __future__ import annotations

import random
import threading

import numpy as np
import pytest

from annex import Database
from annex.errors import CorruptionError
from annex.text import bm25 as bm25_module

WORDS = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]
TERMS = [*WORDS, "absent", "alpha"]
SCOPES = ["s0", "s1", "s2"]
GROUPS = [None, lambda s: s != "s2", lambda s: s == "s1", lambda s: False]


def vec(i: int) -> np.ndarray:
    return np.random.default_rng(i % 7).standard_normal(4).astype(np.float32)


def doc(rng: random.Random, i: int) -> dict:
    text = " ".join(rng.choices(WORDS, k=rng.randint(0, 5)))  # (0 words: a record with no text)
    scope = rng.choice([*SCOPES, None])
    meta = {} if scope is None else {"_scope": scope}
    return {"id": f"d{i}", "vector": vec(i), "text": text, "metadata": meta}


def counted(coll, seq, groups):
    """What the statistics were computed from before: the keys ``seq`` sees."""
    return coll._bm25.statistics(TERMS, groups, universe=coll._live_view(seq).keys.tolist())


def check(coll, *snapshots):
    with coll.snapshot() as now:
        for snap in (*snapshots, now):
            for groups in GROUPS:
                assert coll._lexical_stats(snap.seq, TERMS, groups) == counted(
                    coll, snap.seq, groups
                )


def churn(coll, rng: random.Random, steps: int) -> None:
    for _ in range(steps):
        roll = rng.random()
        if roll < 0.55:
            coll.upsert(**doc_args(doc(rng, rng.randrange(20))))
        elif roll < 0.75:
            coll.delete(f"d{rng.randrange(20)}")
        elif roll < 0.9:  # one write of several documents, one of them twice
            batch = [doc(rng, rng.randrange(20)) for _ in range(4)]
            coll.upsert_many([*batch, batch[0]])
        else:
            coll.vacuum()


def doc_args(d: dict) -> dict:
    return {"doc_id": d["id"], "vector": d["vector"], "metadata": d["metadata"], "text": d["text"]}


@pytest.fixture
def made(tmp_path):
    db = Database(tmp_path / "d")
    yield db.create_collection("c", 4, index="flat", metric="l2")
    db.close()


def reachable(coll, snap) -> bool:
    return coll._bm25.statistics_at(TERMS, snap.seq) is not None


@pytest.mark.parametrize("seed", range(6))
def test_statistics_of_every_open_snapshot_equal_counting_its_documents(made, seed):
    rng = random.Random(seed)
    open_snaps = []
    for _ in range(40):
        churn(made, rng, rng.randint(1, 8))
        if rng.random() < 0.5:
            open_snaps.append(made.snapshot())
        if open_snaps and rng.random() < 0.3:
            open_snaps.pop(rng.randrange(len(open_snaps))).close()
        check(made, *open_snaps)
        assert all(reachable(made, s) for s in open_snaps)  # none of them counts its documents
    for snap in open_snaps:
        snap.close()


def test_the_history_holds_a_delta_per_open_snapshot_however_many_writes(made):
    rng = random.Random(1)
    churn(made, rng, 50)
    snaps = []
    for _ in range(3):
        snaps.append(made.snapshot())
        churn(made, rng, 200)
    assert len(made._bm25._history) <= len(snaps) + 2
    check(made, *snaps)
    for snap in snaps:
        snap.close()
    churn(made, rng, 50)
    assert len(made._bm25._history) <= 2


def test_a_search_beside_a_writer_in_the_middle_of_a_write(made):
    rng = random.Random(2)
    churn(made, rng, 80)
    before = made.snapshot()
    want = {g: counted(made, before.seq, g) for g in GROUPS}
    real_add = made._bm25.add
    mid, go = threading.Event(), threading.Event()
    calls = []

    def paused_add(*args, **kwargs):
        calls.append(None)
        if len(calls) == 4:  # part of the batch is counted, its old versions are not
            mid.set()
            go.wait(10)
        real_add(*args, **kwargs)

    made._bm25.add = paused_add
    batch = [
        {"id": f"d{i}", "vector": vec(i), "text": "alpha alpha new", "metadata": {"_scope": "s1"}}
        for i in range(8)
    ]
    writer = threading.Thread(target=made.upsert_many, args=(batch,))
    writer.start()
    try:
        assert mid.wait(10)
        for groups, expected in want.items():
            assert made._bm25.statistics_at(TERMS, before.seq, groups) == expected
    finally:
        go.set()
        writer.join(10)
        del made._bm25.add
    check(made, before)
    before.close()


def test_searches_under_a_running_writer_score_as_their_snapshot_does(made):
    rng = random.Random(3)
    churn(made, rng, 60)
    stop = threading.Event()
    failed: list[BaseException] = []

    def write() -> None:
        mine = random.Random(4)
        try:
            while not stop.is_set():
                churn(made, mine, 5)
        except BaseException as exc:  # noqa: BLE001 - reported by the test
            failed.append(exc)

    writer = threading.Thread(target=write)
    writer.start()
    try:
        for i in range(150):
            with made.snapshot() as snap:
                groups = GROUPS[i % len(GROUPS)]
                got = made._lexical_stats(snap.seq, TERMS, groups)
                assert got == counted(made, snap.seq, groups)
    finally:
        stop.set()
        writer.join(10)
    assert not failed


class _Counting(dict):
    """The document lengths, counting how many are looked up."""

    looked = 0

    def __contains__(self, key):
        self.looked += 1
        return super().__contains__(key)

    def __getitem__(self, key):
        self.looked += 1
        return super().__getitem__(key)

    def get(self, key, default=None):
        self.looked += 1
        return super().get(key, default)


@pytest.mark.parametrize("pinned", [False, True])
def test_a_text_search_that_cannot_use_the_counters_does_not_walk_the_documents(made, pinned):
    n = 500
    made.upsert_many(
        {"id": f"d{i}", "vector": vec(i), "text": "rare" if i < 3 else "common"} for i in range(n)
    )
    snap = made.snapshot() if pinned else None
    made.upsert("late", vec(1), {}, text="common")  # ``snap`` is now behind
    bm25 = made._bm25
    bm25._doc_len = lengths = _Counting(bm25._doc_len)
    held, release = threading.Event(), threading.Event()

    def hold() -> None:
        with made._lock:
            held.set()
            release.wait(30)

    holder = threading.Thread(target=hold)
    holder.start()
    try:
        assert held.wait(10)
        hits = made.search(None, text="rare", k=10, snapshot=snap).hits
    finally:
        release.set()
        holder.join(10)
    assert len(hits) == 3
    assert lengths.looked <= 10, lengths.looked  # the three scored, not the 500 counted
    if snap is not None:
        snap.close()


def test_erasure_takes_the_text_out_of_every_snapshot_and_out_of_the_history(made):
    made.upsert("keep", vec(0), {}, text="alpha beta")
    made.upsert("gone", vec(1), {}, text="alpha secretword secretword")
    old = made.snapshot()
    made.upsert("gone", vec(2), {}, text="gamma secretword")
    mid = made.snapshot()
    made.delete("gone")
    made.upsert("other", vec(3), {}, text="delta")
    made.erase("gone")
    assert "secretword" not in repr((made._bm25._history, made._bm25._open))
    check(made, old, mid)
    for snap in (old, mid):
        n, _, dfs = made._lexical_stats(snap.seq, ["secretword", "alpha"], None)
        assert (n, dfs["secretword"], dfs["alpha"]) == (1, 0, 1)
    made.upsert("new", vec(4), {}, text="alpha")
    check(made, old, mid)
    old.close()
    mid.close()


def test_an_erased_versions_terms_leave_the_history_even_after_a_vacuum(made):
    made.upsert("a", vec(0), {}, text="alpha")
    pin = made.snapshot()
    made.upsert("gone", vec(1), {}, text="secretword")
    made.delete("gone")
    made.upsert("b", vec(2), {}, text="beta")
    made.vacuum()  # removes what ``pin`` cannot see: nothing of "gone" is left in the index
    made.erase("gone")
    assert "secretword" not in repr((made._bm25._history, made._bm25._open))
    check(made, pin)
    pin.close()


def test_a_rebuild_and_a_reopen_start_from_the_documents(tmp_path):
    db = Database(tmp_path / "d")
    coll = db.create_collection("c", 4, index="flat", metric="l2")
    rng = random.Random(5)
    churn(coll, rng, 60)
    snap = coll.snapshot()
    churn(coll, rng, 20)
    coll.rebuild_index()
    check(coll, snap)
    churn(coll, rng, 20)
    check(coll, snap)
    snap.close()
    db.close()
    db = Database(tmp_path / "d")
    try:
        coll = db["c"]
        with coll.snapshot() as now:
            assert reachable(coll, now)
        check(coll)
        with coll.snapshot() as snap:
            churn(coll, rng, 20)
            assert reachable(coll, snap)
            check(coll, snap)
    finally:
        db.close()


def test_an_interrupted_commit_falls_back_to_counting(made, monkeypatch):
    made.upsert("a", vec(0), {}, text="alpha")
    snap = made.snapshot()
    made.upsert("b", vec(1), {}, text="alpha")

    def interrupt(*args):
        raise KeyboardInterrupt

    with made.snapshot():
        made.upsert("c", vec(2), {}, text="alpha")
        monkeypatch.setattr("annex.text.bm25.bisect_left", interrupt)
        with pytest.raises(KeyboardInterrupt):
            made.upsert("d", vec(3), {}, text="alpha")
    assert not reachable(made, snap)
    check(made, snap)
    snap.close()


def test_a_text_search_for_few_keys_beside_writes_builds_no_mask_over_every_version(
    made, monkeypatch
):
    made.upsert_many({"id": f"r{i}", "vector": vec(i), "text": "rare beta"} for i in range(4))
    made.upsert_many({"id": f"f{i}", "vector": vec(i), "text": "filler"} for i in range(200))
    old = made.snapshot()
    made.upsert_many({"id": f"r{i}", "vector": vec(i), "text": "rare rare"} for i in range(2))
    built = []
    real = made._live_view
    monkeypatch.setattr(made, "_live_view", lambda seq: built.append(seq) or real(seq))

    def search(q: str, k: int = 50):
        return [(h.id, h.score) for h in made.search(None, text=q, k=k, snapshot=old).hits]

    got = []
    for i, q in enumerate(["rare", "rare absent", "beta rare"]):
        made.upsert("w", vec(i), {}, text="noise")  # the arrays change, as beside a writer
        got.append(search(q))
    assert not built
    assert [len(hits) for hits in got] == [4, 4, 4]
    # nothing written since: the mask will serve again, so it is made, and answers the same
    assert search("beta rare") == got[2]
    assert built
    for q, hits in zip(["rare", "rare absent"], got[:2], strict=True):
        assert search(q) == hits
    built.clear()
    made.upsert("w", vec(0), {}, text="noise")
    search("filler", k=5)  # most keys: the mask is the cheaper way
    assert built
    old.close()


def test_a_rebuild_after_a_half_applied_write_is_refused(made, monkeypatch):
    made.upsert_many({"id": f"d{i}", "vector": vec(i), "text": "alpha"} for i in range(4))
    real = made._payload.add
    calls: list[None] = []

    def fail_third(*args):
        calls.append(None)
        if len(calls) == 3:
            raise MemoryError
        real(*args)

    monkeypatch.setattr(made._payload, "add", fail_third)
    batch = [{"id": f"d{i}", "vector": vec(i), "text": "alpha beta gamma"} for i in range(4)]
    with pytest.raises(MemoryError):
        made.upsert_many(batch)
    monkeypatch.undo()
    with pytest.raises(CorruptionError):  # it would count the rows nobody can see
        made.rebuild_index()
    check(made)


def test_a_commit_interrupted_after_a_merge_does_not_merge_twice(made, monkeypatch):
    wrote = []

    def write() -> None:
        wrote.append(None)
        made.upsert(f"d{len(wrote)}", vec(len(wrote)), {}, text="alpha beta")

    for _ in range(5):
        write()
    first = made.snapshot()
    for _ in range(3):
        write()
    second = made.snapshot()
    write()
    write()  # from here each commit adds to the delta of the one before
    real = bm25_module._merge

    def interrupted(into, delta):
        real(into, delta)
        raise KeyboardInterrupt

    monkeypatch.setattr(bm25_module, "_merge", interrupted)
    with pytest.raises(KeyboardInterrupt):
        write()
    monkeypatch.undo()
    check(made, first, second)
    first.close()
    write()
    write()
    check(made, second)
    with made.snapshot() as later:  # the history serves again from here on
        write()
        assert reachable(made, later)
        check(made, second, later)
    second.close()
