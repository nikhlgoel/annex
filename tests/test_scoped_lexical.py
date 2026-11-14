"""Lexical statistics are per-scope: a caller's BM25 scores depend only on what it may read."""

from __future__ import annotations

import math
import random
from collections import Counter

import numpy as np

from annex import Database
from annex.authority import Principal, ScopedCollection
from annex.text.bm25 import BM25Index

PROBE = "merger layoffs acme berlin bankruptcy zzznonce"


def _make(tmp_path, name="db"):
    return Database(tmp_path / name).create_collection(
        "m", dim=4, index="flat", metric="l2", scoped=True
    )


def _vec(rng):
    return rng.standard_normal(4).astype(np.float32)


def _up(scoped, doc_id, vector, text):
    scoped.upsert_many([{"id": doc_id, "vector": vector, "text": text}])


def _victim_writes(victim, rng):
    ids = []
    for i in range(7):
        ids.append(f"m{i}")
        _up(victim, f"m{i}", _vec(rng), "merger with acme confirmed for q3")
    for i in range(3):
        ids.append(f"l{i}")
        _up(victim, f"l{i}", _vec(rng), "layoffs planned in the berlin office")
    for i in range(40):
        ids.append(f"q{i}")
        _up(victim, f"q{i}", _vec(rng), "quarterly report draft")
    return ids


def _setup(tmp_path):
    coll = _make(tmp_path)
    victim = ScopedCollection(
        coll, Principal("victim", write=("corp:legal",), read=("corp:legal",))
    )
    attacker = ScopedCollection(
        coll, Principal("mallory", write=("user:mallory",), read=("user:mallory",))
    )
    return coll, victim, attacker


def test_probe_scores_do_not_reveal_other_scopes(tmp_path):
    _, victim, attacker = _setup(tmp_path)
    rng = np.random.default_rng(0)
    pv = _vec(rng)
    _up(attacker, "probe", pv, PROBE)
    words = PROBE.split()
    before = {w: attacker.search(None, text=w, k=1).hits[0].score for w in words}
    hybrid_before = [(h.id, h.score) for h in attacker.search(pv, text="merger acme", k=5).hits]

    ids = _victim_writes(victim, rng)
    after = {w: attacker.search(None, text=w, k=1).hits[0].score for w in words}
    assert after == before
    hybrid = [(h.id, h.score) for h in attacker.search(pv, text="merger acme", k=5).hits]
    assert hybrid == hybrid_before

    for doc_id in ids[:5] + ids[10:15]:
        victim.delete(doc_id)
    for doc_id in ids[20:25]:
        victim.erase([doc_id])
    after = {w: attacker.search(None, text=w, k=1).hits[0].score for w in words}
    assert after == before
    hybrid = [(h.id, h.score) for h in attacker.search(pv, text="merger acme", k=5).hits]
    assert hybrid == hybrid_before


VOCAB = [f"w{i}" for i in range(60)]


def _text(rng):
    return " ".join(rng.choice(VOCAB) for _ in range(rng.randint(3, 12)))


def _lexical(scoped, q):
    return [(h.id, h.score) for h in scoped.search(None, text=q, k=10).hits]


def test_equivalent_to_index_holding_only_readable_docs(tmp_path):
    rng = random.Random(7)
    nprng = np.random.default_rng(1)
    alice_docs = [(f"a{i}", _text(rng)) for i in range(30)]
    a = _make(tmp_path, "A")
    b = _make(tmp_path, "B")
    for coll in (a, b):
        writer = ScopedCollection(
            coll, Principal("alice", write=("user:alice",), read=("user:alice",))
        )
        for doc_id, text in alice_docs:
            _up(writer, doc_id, _vec(nprng), text)
    other = ScopedCollection(
        b, Principal("bob", write=("user:bob", "user:carol"), read=("user:bob", "user:carol"))
    )
    for i in range(200):
        scope = "user:bob" if i % 2 else "user:carol"
        other.upsert_many(
            [{"id": f"o{i}", "vector": _vec(nprng), "text": _text(rng), "scope": scope}]
        )
    reader = Principal("alice", write=("user:alice",), read=("user:alice",))
    sa, sb = ScopedCollection(a, reader), ScopedCollection(b, reader)
    for _ in range(20):
        q = " ".join(rng.choice(VOCAB) for _ in range(rng.randint(2, 5)))
        got = _lexical(sb, q)
        assert got == _lexical(sa, q)
        assert got  # the comparison is not vacuous


def test_multi_scope_reader_uses_exactly_its_scopes(tmp_path):
    rng = random.Random(3)
    nprng = np.random.default_rng(2)
    docs = {s: [(f"{s}{i}", _text(rng)) for i in range(15)] for s in ("alice", "shared", "bob")}
    full, ref = _make(tmp_path, "full"), _make(tmp_path, "ref")
    for scope, items in docs.items():
        for coll in (full, ref):
            if coll is ref and scope == "bob":
                continue
            w = ScopedCollection(coll, Principal("w", write=(f"user:{scope}",)))
            for doc_id, text in items:
                _up(w, doc_id, _vec(nprng), text)
    reader = Principal("alice", read=("user:alice", "user:shared"))
    sf, sr = ScopedCollection(full, reader), ScopedCollection(ref, reader)
    for _ in range(15):
        q = " ".join(rng.choice(VOCAB) for _ in range(3))
        got = _lexical(sf, q)
        assert got == _lexical(sr, q)
        assert got


def _reference_bm25(docs, query, tokenizer, k1=1.2, b=0.75):
    toks = {key: tokenizer.tokenize(t) for key, t in docs.items()}
    n = len(toks)
    avgdl = (sum(len(t) for t in toks.values()) / n) or 1.0
    df = Counter(term for t in toks.values() for term in set(t))
    scores: dict[int, float] = {}
    for term in tokenizer.tokenize(query):
        if not df[term]:
            continue
        idf = math.log(1.0 + (n - df[term] + 0.5) / (df[term] + 0.5))
        for key, t in toks.items():
            tf = t.count(term)
            if tf:
                denom = tf + k1 * (1.0 - b + b * len(t) / avgdl)
                scores[key] = scores.get(key, 0.0) + idf * (tf * (k1 + 1.0)) / denom
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


def test_global_statistics_unchanged_without_groups(tmp_path):
    rng = random.Random(5)
    idx = BM25Index()
    docs = {}
    for key in range(80):
        docs[key] = _text(rng)
        idx.add(key, docs[key], group=rng.choice(["s1", "s2", None]))
    for _ in range(10):
        q = " ".join(rng.choice(VOCAB) for _ in range(3))
        assert idx.search(q, 10, groups=None) == _reference_bm25(docs, q, idx.tokenizer)[:10]

    # admin and the plain Collection.search keep collection-wide statistics
    coll = _make(tmp_path)
    nprng = np.random.default_rng(4)
    a = ScopedCollection(coll, Principal("a", write=("user:a",)))
    b = ScopedCollection(coll, Principal("b", write=("user:b",)))
    texts = {}
    for i in range(20):
        w = a if i % 2 else b
        texts[f"d{i}"] = _text(rng)
        _up(w, f"d{i}", _vec(nprng), texts[f"d{i}"])
    admin = ScopedCollection(coll, Principal("root", admin=True))
    q = "w1 w2 w3"
    plain = [(h.id, h.score) for h in coll.search(None, text=q, k=10).hits]
    assert [s for _, s in plain] == [s for _, s in _lexical(admin, q)]
    ref = _reference_bm25(texts, q, coll._bm25.tokenizer)[:10]
    assert [s for _, s in plain] == [s for _, s in ref]


def _state(idx):
    return (
        dict(idx._group_docs),
        dict(idx._group_len),
        {g: dict(c) for g, c in idx._group_df.items()},
    )


def test_statistics_do_not_drift():
    rng = random.Random(11)
    idx = BM25Index()
    live: dict[int, tuple[str, str | None]] = {}
    for _ in range(500):
        key = rng.randrange(40)
        if rng.random() < 0.3:
            idx.remove(key)
            live.pop(key, None)
        else:
            text, group = _text(rng), rng.choice(["a", "b", "c", None])
            idx.add(key, text, group=group)
            live[key] = (text, group)
    fresh = BM25Index()
    for key, (text, group) in live.items():
        fresh.add(key, text, group=group)
    assert _state(idx) == _state(fresh)
    assert idx.search("w1 w2 w3", 50, groups=lambda g: g in ("a", "b")) == fresh.search(
        "w1 w2 w3", 50, groups=lambda g: g in ("a", "b")
    )
    assert all(n > 0 for n in idx._group_docs.values())
    assert all(c for c in idx._group_df.values())
    assert all(v > 0 for c in idx._group_df.values() for v in c.values())
    for key in list(live):
        idx.remove(key)
    assert _state(idx) == ({}, {}, {})


def test_ungrouped_documents_are_never_returned_or_counted():
    idx = BM25Index()
    idx.add(1, "alpha beta", group="g")
    idx.add(2, "alpha beta", group=None)
    idx.add(3, "alpha gamma gamma gamma", group=None)
    only = BM25Index()
    only.add(1, "alpha beta", group="g")
    got = idx.search("alpha", 10, allow=lambda key: True, groups=lambda g: True)
    assert got == only.search("alpha", 10, groups=lambda g: True)
    assert [k for k, _ in got] == [1]
    assert idx.search("alpha", 10, groups=lambda g: False) == []
    assert idx.idf("alpha", groups=lambda g: True) == only.idf("alpha")
