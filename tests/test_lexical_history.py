"""Lexical statistics follow the live documents, not the write history (R44): a document's BM25 score, and a hybrid
result, are the same whether the collection was built fresh, grew through updates and deletes, was vacuumed, or was
reopened; a reader at an older snapshot gets the statistics of exactly what it can see."""

from __future__ import annotations

import math
import random
from collections import Counter

import numpy as np
import pytest

from annex import Database
from annex.authority import Principal, ScopedCollection
from annex.text import BM25Index, Tokenizer

QUERIES = ["alpha beta", "alpha", "gamma delta", "filler", "beta gamma alpha", "nothing here"]


def vec(i: int) -> np.ndarray:
    # distinct, untied distances: dense order must not depend on internal key numbers
    return np.random.default_rng(100 + i % 6).standard_normal(6).astype(np.float32)


FINAL = {"d0": "alpha beta", "d1": "alpha gamma delta", "d2": "gamma", "d3": "beta beta alpha"}


def write_final(c) -> None:
    for i, (doc, text) in enumerate(FINAL.items()):
        c.upsert(doc, vec(i), {}, text=text)


def with_history(c) -> None:
    """Old versions, deleted documents and a document that came and went, before the final state."""
    for i in range(6):
        c.upsert(f"d{i % 4}", vec(i), {}, text=f"alpha old{i} filler filler gamma")
    for d in ("d0", "d1", "d2", "d3"):
        c.delete(d)
    c.upsert("gone", vec(0), {}, text="alpha alpha alpha beta")
    c.delete("gone")
    write_final(c)
    c.upsert("d2", vec(2), {}, text="zzz")  # superseded by the next line
    c.upsert("d2", vec(2), {}, text=FINAL["d2"])


def lexical(c, q):
    return [(h.id, h.score) for h in c.search(None, text=q, k=10).hits]


def hybrid(c, q):
    return [(h.id, h.score) for h in c.search(vec(0), text=q, k=10).hits]


@pytest.fixture
def pair(tmp_path):
    fresh_db = Database(tmp_path / "fresh")
    fresh = fresh_db.create_collection("c", 6, index="flat", metric="l2")
    write_final(fresh)
    hist_db = Database(tmp_path / "hist")
    hist = hist_db.create_collection("c", 6, index="flat", metric="l2")
    with_history(hist)
    yield fresh, hist, tmp_path
    fresh_db.close()
    hist_db.close()


def test_scores_do_not_depend_on_the_write_history(pair):
    fresh, hist, _ = pair
    for q in QUERIES:
        assert lexical(hist, q) == lexical(fresh, q), q
        assert hybrid(hist, q) == hybrid(fresh, q), q


def test_scores_do_not_change_when_dead_versions_are_vacuumed(pair):
    fresh, hist, _ = pair
    before = {q: lexical(hist, q) for q in QUERIES}
    assert hist.vacuum() > 0
    for q in QUERIES:
        assert lexical(hist, q) == before[q] == lexical(fresh, q)


def test_scores_do_not_change_when_the_database_is_reopened(tmp_path):
    db = Database(tmp_path / "d")
    c = db.create_collection("c", 6, index="flat", metric="l2")
    with_history(c)
    before = {q: lexical(c, q) for q in QUERIES}
    db.close()
    db = Database(tmp_path / "d")
    try:
        c = db.open_collection("c")
        for q in QUERIES:
            assert lexical(c, q) == before[q], q
    finally:
        db.close()


def test_a_reader_at_an_older_snapshot_gets_the_statistics_of_what_it_can_see(tmp_path):
    db = Database(tmp_path / "d")
    c = db.create_collection("c", 6, index="flat", metric="l2")
    with_history(c)
    snap = c.snapshot()
    visible = {h.id: h.text for h in c.search(vec(0), k=50, snapshot=snap).hits}
    assert visible
    # then the collection moves on: deletes, updates, new documents
    c.delete("d0")
    c.upsert("d1", vec(1), {}, text="alpha alpha alpha alpha")
    for i in range(5):
        c.upsert(f"n{i}", vec(i), {}, text="alpha beta new new")
    ref_db = Database(tmp_path / "ref")
    ref = ref_db.create_collection("c", 6, index="flat", metric="l2")
    for i, (doc, text) in enumerate(visible.items()):
        ref.upsert(doc, vec(i), {}, text=text)
    try:
        for q in QUERIES:
            got = [(h.id, h.score) for h in c.search(None, text=q, k=10, snapshot=snap).hits]
            assert got == lexical(ref, q), q
    finally:
        snap.close()
        ref_db.close()
        db.close()


def test_scoped_statistics_do_not_depend_on_history_either(tmp_path):
    db = Database(tmp_path / "d")
    coll = db.create_collection("m", 6, index="flat", metric="l2", scoped=True)
    me = ScopedCollection(coll, Principal("me", write=("user:me",), read=("user:me",)))
    other = ScopedCollection(coll, Principal("o", write=("user:o",), read=("user:o",)))
    ref_db = Database(tmp_path / "ref")
    rcoll = ref_db.create_collection("m", 6, index="flat", metric="l2", scoped=True)
    rme = ScopedCollection(rcoll, Principal("me", write=("user:me",), read=("user:me",)))
    try:
        for i in range(8):  # history in my own scope and in somebody else's
            me.upsert_many([{"id": f"x{i % 3}", "vector": vec(i), "text": f"alpha old{i} filler"}])
            other.upsert_many([{"id": f"y{i}", "vector": vec(i), "text": "alpha alpha beta"}])
        for i in range(3):
            me.delete(f"x{i}")
        for i, (doc, text) in enumerate(FINAL.items()):
            me.upsert_many([{"id": doc, "vector": vec(i), "text": text}])
            rme.upsert_many([{"id": doc, "vector": vec(i), "text": text}])
        for q in QUERIES:
            a = [(h.id, h.score) for h in me.search(None, text=q, k=10).hits]
            b = [(h.id, h.score) for h in rme.search(None, text=q, k=10).hits]
            assert a == b, q
    finally:
        ref_db.close()
        db.close()


# ---- the index itself ---------------------------------------------------------------------------


def naive(index: BM25Index, docs: dict[int, str], counted: set[int], query: str, universe=None):
    tok = Tokenizer()
    stat = counted if universe is None else set(universe)
    toks = {k: tok.tokenize(docs[k]) for k in docs}
    n = len(stat)
    if n == 0:
        return {}
    avgdl = (sum(len(toks[k]) for k in stat) / n) or 1.0
    df = Counter()
    for k in stat:
        df.update(set(toks[k]))
    out: dict[int, float] = {}
    for term in tok.tokenize(query):
        if df[term] == 0:
            continue
        idf = math.log(1.0 + (n - df[term] + 0.5) / (df[term] + 0.5))
        for k in docs if universe is None else stat:
            tf = toks[k].count(term)
            if tf:
                dl = len(toks[k])
                out[k] = out.get(k, 0.0) + idf * (tf * (index.k1 + 1.0)) / (
                    tf + index.k1 * (1.0 - index.b + index.b * dl / avgdl)
                )
    return out


WORDS = ["a", "alpha", "beta", "gamma", "run", "Running", "x1", "ß", "日本語", "foo_bar", "the"]


@pytest.mark.parametrize("seed", range(40))
def test_uncount_matches_a_recomputation_over_the_counted_documents(seed):
    rng = random.Random(seed)
    idx = BM25Index(k1=rng.choice([1.2, 0.5, 2.0]), b=rng.choice([0.75, 0.0, 1.0]))
    docs: dict[int, str] = {}
    counted: set[int] = set()
    for _ in range(rng.randint(5, 90)):
        key = rng.randrange(20)
        op = rng.random()
        if op < 0.5:
            docs[key] = " ".join(rng.choice(WORDS) for _ in range(rng.randint(0, 9)))
            idx.add(key, docs[key])
            counted.add(key)
        elif op < 0.75 and key in docs:
            idx.uncount(key)
            counted.discard(key)
        elif key in docs:
            idx.remove(key)
            docs.pop(key)
            counted.discard(key)
    assert idx.num_docs == len(counted)
    for _ in range(6):
        q = " ".join(rng.choice(WORDS) for _ in range(rng.randint(1, 3)))
        want = naive(idx, docs, counted, q)
        got = dict(idx.search(q, 1000))
        assert set(got) == set(want), (seed, q)
        assert all(abs(got[k] - want[k]) <= 1e-9 * (1 + abs(want[k])) for k in got), (seed, q)
        # a universe gives the statistics of exactly that set
        uni = {k for k in docs if rng.random() < 0.6}
        want_u = naive(idx, docs, counted, q, universe=uni)
        got_u = dict(idx.search(q, 1000, universe=uni))
        assert set(got_u) == set(want_u), (seed, q, "universe")
        assert all(abs(got_u[k] - want_u[k]) <= 1e-9 * (1 + abs(want_u[k])) for k in got_u), (
            seed,
            q,
        )
        # with nothing uncounted the two paths are the same arithmetic
        if counted == set(docs):
            assert idx.search(q, 1000) == idx.search(q, 1000, universe=set(docs))
