"""Certifying a scope again does not read it again (limit L6), and what is remembered can never be wrong: the digests are
those of the definition after any history, and nothing of an erased row stays."""

from __future__ import annotations

import hashlib
import math
import random
import types

import numpy as np
import pytest

from annex import Database
from annex import certify as certify_module
from annex import certify_hybrid as hybrid_module
from annex.authority import Principal, ScopedCollection
from annex.certify import CertifiedRows, scope_digest, vectors_digest
from annex.certify_hybrid import bm25_scores, texts_digest
from annex.text import Tokenizer

DIM = 16
WORDS = [
    "alpha",
    "Betas",
    "running",
    "naïve",
    "straße",
    "indexes",
    "the",
    "graph's",
    "a1",
    "飛行機",
]


# ---- the definitions, written out plainly ---------------------------------------------------------------------------


def plain_scope(rows) -> str:
    pairs = sorted((r[0], r[1]) for r in rows)
    return hashlib.sha256(
        b"annex-scope-digest/2\n"
        + b"".join(
            len(d.encode()).to_bytes(8, "little") + d.encode() + b.to_bytes(8, "little")
            for d, b in pairs
        )
    ).hexdigest()


def plain_vectors(rows) -> str:
    rows = sorted(rows, key=lambda r: (r[0], r[1]))
    return hashlib.sha256(b"".join(r[2].astype("<f4").tobytes() for r in rows)).hexdigest()


def plain_texts(rows) -> str:
    rows = sorted(rows, key=lambda r: (r[0], r[1]))
    raws = [r[3].encode("utf-8") for r in rows]
    return hashlib.sha256(b"".join(len(x).to_bytes(8, "little") + x for x in raws)).hexdigest()


def plain_bm25(corpus, candidates, query):
    tok = Tokenizer()
    terms, toks = tok.tokenize(query), {d: tok.tokenize(t) for d, _, t in corpus}
    n = len(toks)
    if not terms or not n:
        return {}
    avgdl = (sum(map(len, toks.values())) / n) or 1.0
    out = {}
    for term in terms:
        df = sum(term in t for t in toks.values())
        if not df:
            continue
        idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
        for doc in candidates:
            tf = toks[doc].count(term)
            if tf:
                out[doc] = out.get(doc, 0.0) + idf * (tf * (1.2 + 1.0)) / (
                    tf + 1.2 * (1.0 - 0.75 + 0.75 * len(toks[doc]) / avgdl)
                )
    return out


def make_text(rng) -> str:
    return " ".join(rng.choice(WORDS) for _ in range(rng.randint(0, 9)))


@pytest.mark.parametrize("n", [0, 1, 7, 4096, 4097, 9000])
def test_the_digests_are_the_ones_defined(n):
    rng = random.Random(n)
    ids = [
        rng.choice(["d", "ü", "'", '"', "\\", "\n", "飛", "%s", "\x1f"]) + str(i) for i in range(n)
    ]
    vectors = np.random.default_rng(n).standard_normal((n, 3)).astype(np.float32)
    rows = [(d, rng.randrange(10**9), vectors[i], make_text(rng)) for i, d in enumerate(ids)]
    assert scope_digest([(r[0], r[1]) for r in rows]) == plain_scope(rows)
    order = sorted(range(n), key=lambda i: (rows[i][0], rows[i][1]))
    assert vectors_digest(vectors[order]) == plain_vectors(rows)
    assert vectors_digest(vectors, np.array(order, dtype=np.int64)) == plain_vectors(rows)
    assert texts_digest([(r[0], r[1], r[3]) for r in rows]) == plain_texts(rows)


@pytest.mark.parametrize("seed", range(8))
def test_the_verifiers_bm25_scores_are_the_definition_bit_for_bit(seed):
    rng = random.Random(seed)
    corpus = [(f"d{i}", i, make_text(rng)) for i in range(rng.randint(0, 80))]
    candidates = {d for d, _, _ in corpus if rng.random() < 0.7}
    for _ in range(10):
        query = make_text(rng)  # with repeated words, which count again
        got, alike = bm25_scores(corpus, candidates, query)
        assert got == plain_bm25(corpus, candidates, query)
        assert alike.keys() == got.keys()


# ---- the digests of a certificate, after any history ---------------------------------------------------------------


def reference(col, snap, flt=lambda meta: True):
    rows = []
    for key, ver in col._versions.items():
        if ver.born <= snap < ver.dead and flt(ver.metadata):
            rows.append((ver.doc_id, ver.born, np.array(col._index.space.get(key)), ver.text or ""))
    return rows


def assert_exact(col, q, snapshot=None):
    snap = col.current_seq if snapshot is None else snapshot.seq
    for flt, passes in ((None, lambda m: True), ({"g": 1}, lambda m: m["g"] == 1)):
        for _ in range(2):  # the second time from what the first one remembered
            cert = col.search(
                q, text="alpha", k=3, filter=flt, certify=True, snapshot=snapshot
            ).certificate
            scope = reference(col, snap, passes)
            corpus = [r for r in reference(col, snap) if r[3]]
            assert cert["dense"]["scope"] == {
                "rows": len(scope),
                "digest": plain_scope(scope),
                "vectors_sha256": plain_vectors(scope),
            }
            assert cert["lexical"]["corpus"] == {
                "rows": len(corpus),
                "digest": plain_scope(corpus),
                "texts_sha256": plain_texts(corpus),
            }
            cands = [r for r in scope if r[3]]
            assert cert["lexical"]["candidates"] == {
                "rows": len(cands),
                "digest": plain_scope(cands),
            }
            assert col.verify(cert, q)["ok"]


@pytest.mark.parametrize("index", ["flat", "hnsw"])
@pytest.mark.parametrize("seed", range(3))
def test_a_certificate_never_carries_a_digest_of_an_earlier_state(tmp_path, seed, index):
    rng, nrng = random.Random(seed), np.random.default_rng(seed)
    db = Database(tmp_path / "db")
    col = db.create_collection("c", DIM, metric="cosine", index=index)

    def vec():
        return nrng.standard_normal(DIM).astype(np.float32)

    def write():
        col.upsert(f"d{rng.randrange(30)}", vec(), {"g": rng.randrange(3)}, text=make_text(rng))

    for _ in range(25):
        write()
    held = None
    for _ in range(30):
        action = rng.choice(
            ["write", "write", "delete", "vacuum", "erase", "rebuild", "reopen", "pin"]
        )
        if action == "write":
            write()
        elif action == "delete":
            col.delete(f"d{rng.randrange(30)}")
        elif action == "vacuum":
            col.vacuum()
        elif action == "erase":
            col.erase(f"d{rng.randrange(30)}")
        elif action == "rebuild":
            col.rebuild_index()
        elif action == "pin":
            if held is not None:
                held.close()
            held = col.snapshot()
        else:
            if held is not None:
                held.close()
                held = None
            db.close()
            db = Database(tmp_path / "db")
            col = db.open_collection("c")
        assert_exact(col, vec())
        if held is not None:
            assert_exact(col, vec(), held)
    if held is not None:
        held.close()
    db.close()


# ---- the cost ------------------------------------------------------------------------------------------------------


class Meter:
    """Counts the bytes the certificate modules hash."""

    def __init__(self, monkeypatch):
        self.bytes = 0
        meter = self

        class Sha256:
            def __init__(self, data=b""):
                self._h = hashlib.sha256()
                self.update(data)

            def update(self, data):
                meter.bytes += len(data)
                self._h.update(data)

            def digest(self):
                return self._h.digest()

            def hexdigest(self):
                return self._h.hexdigest()

        shim = types.SimpleNamespace(sha256=Sha256)
        monkeypatch.setattr(certify_module, "hashlib", shim)
        monkeypatch.setattr(hybrid_module, "hashlib", shim)

    def cost(self, fn) -> int:
        before = self.bytes
        fn()
        return self.bytes - before


@pytest.fixture
def col(tmp_path):
    db = Database(tmp_path / "db")
    c = db.create_collection("c", DIM, metric="l2", index="flat")
    rng, nrng = random.Random(1), np.random.default_rng(1)
    for i in range(400):
        c.upsert(
            f"d{i}",
            nrng.standard_normal(DIM).astype(np.float32),
            {"g": i % 4},
            text=make_text(rng) + " alpha",
        )
    yield c
    db.close()


@pytest.mark.parametrize("kwargs", [{}, {"text": "alpha"}, {"text": "alpha", "filter": {"g": 1}}])
def test_a_scope_already_certified_is_not_hashed_again(col, monkeypatch, kwargs):
    meter = Meter(monkeypatch)
    q = np.zeros(DIM, np.float32)
    first = meter.cost(lambda: col.search(q, k=3, certify=True, **kwargs))
    rows = 100 if "filter" in kwargs else 400
    assert first > rows * DIM * 4
    # another query over the same rows: only the row keys that name each scope are hashed
    again = meter.cost(lambda: col.search(q + 1, k=5, certify=True, **kwargs))
    assert again <= 5 * 8 * 400 + 1000 and again < first / 2


def test_a_text_and_a_vector_scope_of_the_same_rows_are_hashed_once(col, monkeypatch):
    meter = Meter(monkeypatch)
    q = np.zeros(DIM, np.float32)
    lines = sum(len(v.doc_id.encode()) + 16 for v in col._versions.values())
    texts = sum(len(v.text.encode()) + 8 for v in col._versions.values())
    cost = meter.cost(lambda: col.search(q, text="alpha", k=3, certify=True))
    # dense scope, corpus and candidates are the same 400 rows
    assert cost <= lines + texts + 400 * DIM * 4 + 5 * 8 * 400 + 1000


# ---- what is remembered --------------------------------------------------------------------------------------------


def test_an_erasure_and_a_rebuild_empty_the_memory(col):
    q = np.zeros(DIM, np.float32)
    for change in (lambda: col.erase("d3"), col.rebuild_index):
        col.search(q, text="alpha", k=3, certify=True)
        assert len(col._scope_digests) > 0 and col._scope_digests._order is not None
        change()
        assert len(col._scope_digests) == 0 and col._scope_digests._order is None


def test_the_memory_is_bounded_and_holds_no_data(col):
    q = np.zeros(DIM, np.float32)
    for i in range(100):
        col.search(q, k=3, filter={"g": {"$ne": i % 4}}, certify=True)
        col.upsert(f"n{i}", q, {"g": 0}, text="secret words")
        col.search(q, text="secret", k=3, certify=True)
    memory = col._scope_digests
    assert len(memory) == memory.LIMIT
    for (kind, name), (_, digest) in memory._entries.items():
        assert kind in ("scope", "vectors", "texts") and len(name) == 32 and len(digest) == 64


@pytest.mark.parametrize("change", ["erase", "rebuild_index"])
def test_a_digest_computed_while_rows_were_erased_or_renumbered_is_not_kept(col, change):
    memory = col._scope_digests
    keys = np.arange(5)

    def compute():
        col.erase("d1") if change == "erase" else col.rebuild_index()
        return "of the old rows"

    assert memory.get(col, col._epoch, "scope", keys, compute) == "of the old rows"
    assert len(memory) == 0
    assert (
        memory.get(col, col._epoch, "scope", keys, lambda: "of the new rows") == "of the new rows"
    )
    # and inside the change itself nothing is kept either
    with col._lock, col._rewriting():
        memory.get(col, col._epoch, "scope", keys, lambda: "half way")
        memory.order(col, col._epoch, np.array(sorted(col._versions)[:5]))
        assert len(memory) == 0 and memory._order is None


@pytest.mark.parametrize("change", ["erase", "rebuild_index"])
def test_a_digest_finished_as_an_erasure_or_a_rebuild_begins_is_not_kept(col, change, monkeypatch):
    """The epoch moves first and the memory is emptied second: a reader that finishes between the two, or right after
    them, finds that the epoch has moved."""
    memory, before = col._scope_digests, col._epoch
    keys = np.arange(5)
    empty = memory.clear

    def finish():
        memory.get(col, before, "scope", keys, lambda: "of the old rows")
        memory.order(col, before, keys)

    def clear():
        finish()
        empty()
        finish()

    monkeypatch.setattr(memory, "clear", clear)
    col.erase("d1") if change == "erase" else col.rebuild_index()
    assert col._epoch > before
    assert len(memory) == 0 and memory._order is None


def test_what_was_remembered_at_another_epoch_is_not_used(col):
    """Emptying the memory already covers this; the epoch it carries is the second line."""
    memory, epoch, keys = col._scope_digests, col._epoch, np.arange(5)
    memory.get(col, epoch, "scope", keys, lambda: "old")
    good = memory.order(col, epoch, keys).tolist()
    memory._order = (epoch, np.array(good[::-1]))
    col._epoch += 2
    assert memory.get(col, col._epoch, "scope", keys, lambda: "new") == "new"
    assert memory.order(col, col._epoch, keys).tolist() == good


def test_an_order_from_before_a_rebuild_is_not_remembered_for_the_rows_after_it(col):
    """One certificate asks for several digests and keeps the order of its rows between them."""
    for i in range(0, 200, 3):
        col.delete(f"d{i}")
    rows = CertifiedRows(col, np.arange(100))
    rows.scope()
    col.vacuum()
    col.rebuild_index()  # other rows are at those keys now
    rows.vectors()
    rows.texts()
    assert len(col._scope_digests) == 0 and col._scope_digests._order is None


def test_the_kept_order_is_the_order_of_a_sort(col):
    """Through writes of every size, over the whole collection and over parts of it, in any turn."""
    rng = random.Random(3)
    memory = col._scope_digests
    q = np.zeros(DIM, np.float32)
    kept = 0
    for step in range(60):
        for _ in range(rng.choice([0, 1, 3, 90])):
            doc = f"d{rng.randrange(500)}"
            if rng.random() < 0.2:
                col.delete(doc)
            else:
                col.upsert(doc, q, {"g": rng.randrange(4)}, text="alpha")
        if step % 7 == 6:
            col.vacuum()
        live = col._live_view(col.current_seq).keys
        part = rng.choice([live, live[::3], live[:20], live[:0], live])
        got = memory.order(col, col._epoch, part).tolist()
        assert got == sorted(
            part.tolist(), key=lambda k: (col._versions[k].doc_id, col._versions[k].born)
        )
        kept += memory._order is not None
    assert kept > 30


def test_a_verifier_reads_the_rows_and_not_the_memory(col):
    q = np.zeros(DIM, np.float32)
    cert = col.search(q, text="alpha", k=3, certify=True).certificate
    assert col.verify(cert, q)["ok"]
    good = float(col._index.space._data[7, 0])
    col._index.space._data[7, 0] += 1.0  # a row rots in memory
    assert not col.verify(cert, q)["ok"]
    col._index.space._data[7, 0] = good
    assert col.verify(cert, q)["ok"]
    for name, (epoch, _) in list(col._scope_digests._entries.items()):
        col._scope_digests._entries[name] = (epoch, "0" * 64)  # and a memory gone wrong is caught
    wrong = col.search(q, text="alpha", k=3, certify=True).certificate
    assert not col.verify(wrong, q)["ok"]


def test_a_row_with_no_scope_is_in_no_callers_corpus(tmp_path):
    db = Database(tmp_path / "db")
    inner = db.create_collection("m", dim=DIM, index="flat", metric="l2", scoped=True)
    alice = ScopedCollection(inner, Principal("alice", write=("user:a",), read=("user:a",)))
    q = np.zeros(DIM, np.float32)
    for i in range(3):
        alice.upsert_many([{"id": f"{i}", "vector": q, "text": "alpha", "scope": "user:a"}])
        inner.upsert(f"stray{i}", q, {}, text="alpha beta")  # written past the scoped caller
    for vec in (None, q):
        cert = alice.search(vec, text="alpha", k=9, certify=True).certificate
        assert cert["lexical"]["corpus"]["rows"] == cert["lexical"]["candidates"]["rows"] == 3
        assert len(cert["hits"]) == 3 and "stray" not in str(cert["hits"])
        assert alice.verify(cert, vec)["ok"]
    db.close()


def test_two_callers_with_different_scopes_get_their_own_digests(tmp_path):
    db = Database(tmp_path / "db")
    inner = db.create_collection("m", dim=DIM, index="flat", metric="l2", scoped=True)
    nrng = np.random.default_rng(2)
    who = {
        n: ScopedCollection(inner, Principal(n, write=(f"user:{n}",), read=(f"user:{n}",)))
        for n in ("alice", "mallory")
    }
    for n, sc in who.items():
        sc.upsert_many(
            [
                {
                    "id": f"{i}",
                    "vector": nrng.standard_normal(DIM).astype(np.float32),
                    "text": f"alpha {n}",
                    "scope": f"user:{n}",
                }
                for i in range(20)
            ]
        )
    q = np.zeros(DIM, np.float32)
    certs = {}
    for _ in range(2):
        for n, sc in who.items():
            certs[n] = sc.search(q, text="alpha", k=3, certify=True).certificate
            assert sc.verify(certs[n], q)["ok"]
            assert certs[n]["lexical"]["corpus"]["rows"] == 20
    a, m = certs["alice"], certs["mallory"]
    assert a["dense"]["scope"] != m["dense"]["scope"]
    assert a["lexical"]["corpus"] != m["lexical"]["corpus"]
    assert not who["mallory"].verify(a, q)["ok"]
    db.close()
