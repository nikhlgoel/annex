"""L32: requests queued on one collection's lock (a long erasure, rebuild or verify) must not occupy every worker thread
of the server, so that other collections and ``/health`` keep answering.

The handlers are synchronous and run in a thread pool of fixed size. A held collection lock parks every handler that
touches that collection; without a limit, enough requests for one collection take every worker, and the rest of the
server waits behind them, ``/health`` included.
"""

from __future__ import annotations

import threading
import time

import pytest

pytest.importorskip("fastapi")
import anyio.to_thread  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from annex import Database  # noqa: E402
from annex.server.app import create_app  # noqa: E402

LOCAL = {"base_url": "http://localhost", "client": ("127.0.0.1", 50000)}
DOC = {"documents": [{"id": "x", "vector": [1.0, 0.0, 0.0, 0.0]}]}


def shrink_pool(client: TestClient, workers: int) -> None:
    def run() -> None:
        anyio.to_thread.current_default_thread_limiter().total_tokens = workers

    client.portal.call(run)  # the limiter belongs to the server's own event loop


class Herd:
    """Client threads, each making one request. Leaving the block joins every one, so that a failing assertion cannot
    leave the test client shutting down under requests still in flight."""

    def __init__(self) -> None:
        self.threads: list[threading.Thread] = []

    def send(self, fn) -> list:
        out: list = []
        t = threading.Thread(target=lambda: out.append(fn()), daemon=True)
        t.start()
        self.threads.append(t)
        return out

    def join(self, timeout: float) -> bool:
        for t in self.threads:
            t.join(timeout)
        return not any(t.is_alive() for t in self.threads)


def wait_for(predicate, timeout: float = 10.0) -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("condition never held")


@pytest.fixture
def server(tmp_path):
    db = Database(tmp_path / "srv")
    yield db
    db.close()


def answered(herd: Herd, out: list, timeout: float = 5.0) -> bool:
    """True if the request that filled ``out`` finished within ``timeout``."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if out:
            return True
        time.sleep(0.01)
    return False


def test_a_collection_over_its_share_is_refused_while_others_and_health_answer(server):
    app = create_app(server, max_inflight_per_collection=2)
    herd = Herd()
    with TestClient(app, **LOCAL) as c:
        for name in ("a", "b"):
            c.post("/v1/collections", json={"name": name, "dim": 4})
        shrink_pool(c, 4)
        lock = server["a"]._lock
        lock.acquire()  # stands for a long erasure, rebuild or verify
        try:
            parked = [
                herd.send(lambda: c.post("/v1/collections/a/documents", json=DOC)) for _ in range(2)
            ]
            wait_for(lambda: app.state.admission.in_flight("a") == 2)

            refused = herd.send(lambda: c.post("/v1/collections/a/documents", json=DOC))
            assert answered(herd, refused), (
                "a third request for the held collection waited for its lock"
            )
            assert refused[0].status_code == 503
            assert int(refused[0].headers["retry-after"]) >= 1
            assert "'a'" in refused[0].json()["detail"]

            other = herd.send(lambda: c.get("/v1/collections/b"))
            assert (
                answered(herd, other) and other[0].status_code == 200
            )  # another collection is untouched
            health = herd.send(lambda: c.get("/health"))
            assert answered(herd, health) and health[0].status_code == 200
        finally:
            lock.release()
            assert herd.join(15)
        assert [r[0].status_code for r in parked] == [200, 200]
        assert app.state.admission.in_flight("a") == 0


def test_health_answers_when_every_worker_is_parked_on_a_lock(server):
    app = create_app(server, max_inflight_per_collection=2)
    herd = Herd()
    with TestClient(app, **LOCAL) as c:
        for name in ("a", "b"):
            c.post("/v1/collections", json={"name": name, "dim": 4})
        shrink_pool(c, 4)
        locks = [server["a"]._lock, server["b"]._lock]
        for lock in locks:
            lock.acquire()
        try:
            parked = [
                herd.send(lambda n=name: c.post(f"/v1/collections/{n}/documents", json=DOC))
                for name in ("a", "a", "b", "b")
            ]
            wait_for(
                lambda: (
                    app.state.admission.in_flight("a") == 2
                    and app.state.admission.in_flight("b") == 2
                )
            )
            # the pool of four is now full of parked handlers
            health = herd.send(lambda: c.get("/health"))
            assert answered(herd, health), "/health waited for a worker thread"
            assert health[0].status_code == 200
        finally:
            for lock in locks:
                lock.release()
            assert herd.join(15)
        assert [r[0].status_code for r in parked] == [200] * 4


def test_the_default_share_leaves_workers_for_everything_else(server):
    app = create_app(server)
    with TestClient(app, **LOCAL) as c:
        shrink_pool(c, 8)
        assert c.portal.call(app.state.admission.cap) == 6  # three quarters of the pool
        shrink_pool(c, 1)
        assert c.portal.call(app.state.admission.cap) == 1  # never zero


def test_the_share_can_be_set_by_environment(server, monkeypatch):
    monkeypatch.setenv("ANNEX_MAX_INFLIGHT_PER_COLLECTION", "7")
    app = create_app(server)
    with TestClient(app, **LOCAL):
        assert app.state.admission.cap() == 7
    monkeypatch.setenv("ANNEX_MAX_INFLIGHT_PER_COLLECTION", "0")
    with pytest.raises(Exception, match="ANNEX_MAX_INFLIGHT_PER_COLLECTION"):
        create_app(server)
