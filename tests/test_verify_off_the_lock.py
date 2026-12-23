"""L31: verifying a certificate or exporting a proof bundle must not hold the collection lock while it evaluates the
certificate's own filter over every version and reads every vector (lock audit 2026-12-16, ``docs/CONCURRENCY.md``).

A caller allowed to verify could otherwise stall every writer of the collection for as long as the scan runs: the
certificate names the filter, and a regex or a long ``$in`` list makes each predicate call as slow as the caller likes
(within the engine's own work budget), over every version of the collection.
"""

from __future__ import annotations

import threading

import numpy as np
import pytest

from annex import Database
from annex import certify as certify_module
from annex import certify_hybrid as hybrid_module

DIM = 8
WRITER_PATIENCE_S = 5.0


def vec(i: float) -> np.ndarray:
    return (np.arange(DIM, dtype=np.float32) * 0.37 + i).astype(np.float32)


@pytest.fixture
def col(tmp_path):
    db = Database(tmp_path / "db")
    c = db.create_collection("c", dim=DIM, metric="l2", index="flat")
    for i in range(40):
        c.upsert(f"d{i}", vec(i), {"g": i % 4})
    yield c
    db.close()


@pytest.fixture
def hybrid_col(tmp_path):
    db = Database(tmp_path / "hdb")
    c = db.create_collection("c", dim=DIM, metric="l2", index="flat")
    words = ["alpha", "beta", "gamma", "delta", "index", "graph"]
    for i in range(40):
        c.upsert(f"d{i}", vec(i), {"g": i % 4}, text=f"{words[i % 6]} {words[(i * 5) % 6]} doc{i}")
    yield c
    db.close()


class Stall:
    """Wraps ``compile_filter`` so the first predicate call parks until released: a filter that takes as long as the
    caller likes."""

    def __init__(self, module, monkeypatch):
        self.entered = threading.Event()
        self.release = threading.Event()
        real = module.compile_filter
        stall = self

        class Slow:
            def __init__(self, inner):
                self._inner = inner
                self.is_trivial = inner.is_trivial

            def predicate(self, meta):
                stall.entered.set()
                assert stall.release.wait(30), "the test never released the stalled filter"
                return self._inner.predicate(meta)

        monkeypatch.setattr(module, "compile_filter", lambda spec: Slow(real(spec)))


def run_in_thread(fn):
    box: dict = {}

    def target():
        try:
            box["value"] = fn()
        except BaseException as exc:  # noqa: BLE001 - handed back to the test
            box["error"] = exc

    t = threading.Thread(target=target, daemon=True)
    t.start()
    return t, box


def writer_is_not_blocked(col, stall) -> bool:
    """Start a writer while the verifier is parked inside its filter; True if the write completes."""
    assert stall.entered.wait(10), "the verifier never reached its filter"
    done = threading.Event()

    def write():
        col.upsert("late", vec(99), {"g": 1})
        done.set()

    threading.Thread(target=write, daemon=True).start()
    return done.wait(WRITER_PATIENCE_S)


def test_verify_does_not_hold_the_collection_lock_while_it_evaluates_the_filter(col, monkeypatch):
    q = vec(3.2)
    cert = col.search(q, k=5, filter={"g": 1}, certify=True).certificate
    stall = Stall(certify_module, monkeypatch)
    t, box = run_in_thread(lambda: col.verify(cert, q))
    try:
        assert writer_is_not_blocked(col, stall), "a write waited for a verify's filter scan"
    finally:
        stall.release.set()
    t.join(30)
    assert "error" not in box, box.get("error")
    assert box["value"]["ok"], box["value"][
        "checks"
    ]  # the late write is after the certified snapshot


def test_export_proof_bundle_does_not_hold_the_collection_lock(col, monkeypatch):
    q = vec(3.2)
    cert = col.search(q, k=5, filter={"g": 1}, certify=True).certificate
    stall = Stall(certify_module, monkeypatch)
    t, box = run_in_thread(lambda: col.export_proof_bundle(cert, q))
    try:
        assert writer_is_not_blocked(col, stall), "a write waited for a bundle export"
    finally:
        stall.release.set()
    t.join(30)
    assert "error" not in box, box.get("error")
    assert len(box["value"]["rows"]) == cert["scope"]["rows"]


def test_hybrid_verify_and_export_do_not_hold_the_collection_lock(hybrid_col, monkeypatch):
    col = hybrid_col
    q = vec(2.0)
    res = col.search(q, text="alpha graph", k=5, filter={"g": {"$lt": 3}}, certify=True)
    cert = res.certificate
    assert cert is not None and cert["claim"] == "exact_hybrid"
    for call in (lambda: col.verify(cert, q), lambda: col.export_proof_bundle(cert, q)):
        stall = Stall(hybrid_module, monkeypatch)
        t, box = run_in_thread(call)
        try:
            assert writer_is_not_blocked(col, stall), "a write waited for a hybrid scope scan"
        finally:
            stall.release.set()
        t.join(30)
        assert "error" not in box, box.get("error")
        monkeypatch.undo()  # the next call stalls afresh


def test_an_erasure_during_the_scan_is_noticed_and_the_scan_runs_again(col, monkeypatch):
    """Lock-free means an erasure can remove a row between the copy and the vector read. The scan then runs again under
    the lock, so the report is the one a verify after the erasure gives (the certified scope has lost a row)."""
    q = vec(3.2)
    cert = col.search(q, k=5, filter={"g": 1}, certify=True).certificate
    stall = Stall(certify_module, monkeypatch)
    t, box = run_in_thread(lambda: col.verify(cert, q))
    assert stall.entered.wait(10)
    col.erase("d5")  # g == 1: inside the certified scope; must not wait for the verify
    stall.release.set()
    t.join(30)
    assert "error" not in box, box.get("error")
    monkeypatch.undo()
    after = col.verify(cert, q)
    assert not after["ok"] and not box["value"]["ok"]

    # the same checks pass and fail (the detail text names the live sequence number, which the erasure moved)
    def verdicts(report):
        return [(name, ok) for name, ok, _ in report["checks"]]

    assert verdicts(box["value"]) == verdicts(after)


def test_a_vacuum_during_the_scan_cannot_drop_a_version_the_certificate_covers(col, monkeypatch):
    q = vec(3.2)
    cert = col.search(q, k=5, filter={"g": 1}, certify=True).certificate
    col.delete("d9")  # g == 1; dead after the certified snapshot, still visible at it
    stall = Stall(certify_module, monkeypatch)
    t, box = run_in_thread(lambda: col.verify(cert, q))
    assert stall.entered.wait(10)
    reclaimed: list[int] = []
    v = threading.Thread(target=lambda: reclaimed.append(col.vacuum()), daemon=True)
    v.start()
    v.join(WRITER_PATIENCE_S)
    assert not v.is_alive(), "vacuum waited for a verify"
    stall.release.set()
    t.join(30)
    assert "error" not in box, box.get("error")
    assert box["value"]["ok"], box["value"]["checks"]
    assert reclaimed == [0], "vacuum dropped a version the verifier had pinned"
