"""Reopening a database must not change a single stored bit (found by the L17 research run, 2026-12-11).

Vectors of a cosine collection are normalised once, when written, and stored normalised. Reopening used to normalise
them again; float32 normalisation is not idempotent, so some rows changed in their last bits, and with them the scores
and the certificates made before the restart.
"""

from __future__ import annotations

import numpy as np
import pytest

from annex import Database


def _rows(n: int, dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((n, dim)) * rng.uniform(0.01, 50.0, (n, 1))).astype(np.float32)


@pytest.mark.parametrize("index", ["flat", "hnsw"])
@pytest.mark.parametrize("metric", ["cosine", "l2", "dot"])
def test_reopening_changes_no_stored_bit_and_no_score(tmp_path, index, metric):
    n, dim = 800, 24
    data = _rows(n, dim, 3)
    db = Database(tmp_path / "db")
    c = db.create_collection("c", dim, metric=metric, index=index)
    c.upsert_many([{"id": f"d{i}", "vector": data[i]} for i in range(n // 2)])  # the bulk path
    for i in range(n // 2, n):  # and the single path
        c.upsert(f"d{i}", data[i])
    before = {f"d{i}": c.get(f"d{i}", include_vector=True).vector.tobytes() for i in range(n)}
    queries = _rows(30, dim, 4)
    scores = [
        [(h.id, float(h.score).hex()) for h in c.search(q, k=10, certify=True).hits]
        for q in queries
    ]
    cert = c.search(queries[0], k=10, certify=True).certificate
    db.close()

    db = Database(tmp_path / "db")
    try:
        c = db.open_collection("c")
        changed = [
            d for d, b in before.items() if c.get(d, include_vector=True).vector.tobytes() != b
        ]
        assert not changed, (
            f"{len(changed)} of {n} stored rows changed bits on reopen, first {changed[:3]}"
        )
        again = [
            [(h.id, float(h.score).hex()) for h in c.search(q, k=10, certify=True).hits]
            for q in queries
        ]
        assert again == scores
        assert c.verify(cert, queries[0])[
            "ok"
        ]  # a certificate made before the restart still verifies
    finally:
        db.close()


def test_a_legacy_row_stored_without_normalisation_is_still_normalised_on_reopen(
    tmp_path, monkeypatch
):
    """A cosine row that reached the store unnormalised (no engine path writes one today) is normalised when read back."""
    from annex import db as db_module

    dim = 8
    db = Database(tmp_path / "db")
    c = db.create_collection("c", dim, metric="cosine", index="flat")
    raw = np.arange(1, dim + 1, dtype=np.float32)
    monkeypatch.setattr(
        db_module.Collection, "_prepare", lambda self, v: np.asarray(v, dtype=np.float32)
    )
    c.upsert("raw", raw)
    monkeypatch.undo()
    db.close()
    db = Database(tmp_path / "db")
    try:
        c = db.open_collection("c")
        hit = c.search(raw, k=1).hits[0]
        assert hit.id == "raw" and abs(hit.score - 1.0) < 1e-6
    finally:
        db.close()


@pytest.mark.parametrize("dim", [2, 3, 8, 24, 128, 384, 768, 1000, 4096])
def test_a_vector_read_back_from_a_cosine_collection_is_written_again_bit_for_bit(tmp_path, dim):
    """An export followed by an import must give the same collection: ``_prepare`` is idempotent. On the old code about a
    third of the rows changed in their last bits (938 of 3,000 in the importer hunt, 2026-12-15)."""
    from annex.db import UNIT_TOLERANCE

    n = 600
    data = _rows(n, dim, 11)
    db = Database(tmp_path / "db")
    try:
        c = db.create_collection("c", dim, metric="cosine", index="flat")
        c.upsert_many([{"id": f"a{i}", "vector": data[i]} for i in range(n)])
        first = {i: c.get(f"a{i}", include_vector=True).vector for i in range(n)}
        c.upsert_many([{"id": f"b{i}", "vector": first[i]} for i in range(n)])
        for i in range(n):
            again = c.get(f"b{i}", include_vector=True).vector
            assert np.array_equal(first[i], again), (dim, i)
            v = first[i].astype(np.float64)
            assert abs(float(np.sqrt(v @ v)) - 1.0) <= UNIT_TOLERANCE, (dim, i)
    finally:
        db.close()


def test_a_vector_far_from_unit_length_is_still_normalised(tmp_path):
    db = Database(tmp_path / "db")
    try:
        c = db.create_collection("c", 4, metric="cosine", index="flat")
        c.upsert("a", np.array([3, 0, 0, 4], dtype=np.float32))
        v = c.get("a", include_vector=True).vector
        assert np.allclose(v, [0.6, 0, 0, 0.8], atol=1e-7)
    finally:
        db.close()
