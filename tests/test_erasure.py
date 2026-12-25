"""Erasure end to end (rule R19): memory, indexes, log, segments, snapshots, crashes, backups, replicas."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from annex import Database
from annex.cluster import (
    CollectionStateMachine,
    InProcessTransport,
    RaftNode,
    RaftService,
)
from annex.config import StorageConfig
from annex.errors import ConflictError
from annex.types import IndexKind, Metric

LOCAL = {"base_url": "http://localhost", "client": ("127.0.0.1", 50000)}  # a real local client

DIM = 16
VICTIM = "victim-00000001@example.org"
TEXT = "victim note: discharge summary 7f3a9c, do not keep"
SMALL = StorageConfig(memtable_max_records=8, compaction_trigger=2)


def victim_vector(seed: int = 99) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(DIM).astype(np.float32)


def fill(c, n, start=0, seed=1):
    rng = np.random.default_rng(seed)
    for i in range(start, start + n):
        c.upsert(
            f"doc-{i:05d}", rng.standard_normal(DIM), {"i": i}, text=f"ordinary note number {i}"
        )


def traces(root, vec=None) -> list[str]:
    """Files under ``root`` holding the victim's id, text or vector bytes."""
    needles = [VICTIM.encode(), TEXT.encode()]
    if vec is not None:
        needles.append(np.asarray(vec, dtype=np.float32).tobytes())
    return sorted(
        str(f.relative_to(root))
        for f in root.rglob("*")
        if f.is_file() and f.name != "annex.lock" and any(n in f.read_bytes() for n in needles)
    )


@pytest.fixture
def coll(tmp_path):
    db = Database(tmp_path / "db")
    c = db.create_collection("mem", dim=DIM, metric=Metric.L2, storage=SMALL)
    yield db, c
    db.close()


@pytest.mark.parametrize("before", [5, 40])  # victim only in the WAL / victim flushed and compacted
def test_erase_removes_every_copy_from_every_file(coll, tmp_path, before):
    db, c = coll
    v = victim_vector()
    fill(c, before)
    c.upsert(VICTIM, v, {"note": "first"}, text=TEXT)
    fill(c, 30, start=before)
    c.upsert(VICTIM, v * 2, {"note": "second"}, text=TEXT)  # two versions
    fill(c, 5, start=before + 30)
    assert traces(tmp_path / "db", v)
    receipt = c.erase(VICTIM)
    assert receipt.stage == "purged" and receipt.verified and receipt.documents == 1
    assert receipt.residual_files == ()
    assert c.get(VICTIM) is None and VICTIM not in c
    assert all(h.id != VICTIM for h in c.search(v, k=10).hits)
    assert c.get("doc-00003") is not None and len(c) == before + 35
    assert traces(tmp_path / "db", v) == [] and traces(tmp_path / "db", v * 2) == []
    db.close()
    c2 = Database(tmp_path / "db").open_collection("mem")
    assert c2.get(VICTIM) is None and len(c2) == before + 35


def test_erase_reaches_versions_retired_by_vacuum(coll):
    _, c = coll
    v = victim_vector()
    c.upsert(VICTIM, v, text=TEXT)
    key_old = c._current[VICTIM]
    c.upsert(VICTIM, v + 1, text=TEXT)
    key_new = c._current[VICTIM]
    assert c.vacuum() == 1  # the old version leaves the version table but stays in the graph
    c.erase(VICTIM)
    space = c._index.space
    assert not space.get(key_old).any() and not space.get(key_new).any()


def test_erasure_outranks_open_snapshots_and_tells_them(coll):
    _, c = coll
    v = victim_vector()
    fill(c, 10)
    c.upsert(VICTIM, v, text=TEXT)
    with c.snapshot() as snap:
        assert c.search(v, k=1, snapshot=snap).hits[0].id == VICTIM
        receipt = c.erase(VICTIM)
        res = c.search(v, k=3, snapshot=snap)
        assert all(h.id != VICTIM for h in res.hits)
        assert res.plan["redactions_since_snapshot"] == 1
    assert receipt.redacted_snapshots == 1


def test_erase_after_delete_purges_what_delete_left(tmp_path):
    db = Database(tmp_path / "db")
    no_compaction = StorageConfig(memtable_max_records=8, compaction_trigger=100)
    c = db.create_collection("mem", dim=DIM, metric=Metric.L2, storage=no_compaction)
    v = victim_vector()
    c.upsert(VICTIM, v, text=TEXT)
    fill(c, 20)
    c.delete(VICTIM)
    c.vacuum()
    c.flush()
    assert traces(tmp_path / "db", v)  # delete is not erasure
    receipt = c.erase(VICTIM)
    assert receipt.verified and receipt.documents == 1
    assert traces(tmp_path / "db", v) == []


def test_a_re_add_after_erasure_is_kept_across_restarts(coll, tmp_path):
    db, c = coll
    v = victim_vector()
    c.upsert(VICTIM, v, {"v": 1}, text=TEXT)
    c.erase(VICTIM)
    c.upsert(VICTIM, v + 5, {"v": 2})
    db.close()
    c2 = Database(tmp_path / "db").open_collection("mem")
    assert c2.get(VICTIM).metadata == {"v": 2}
    erased_version = v.tobytes()  # the id and text legitimately belong to the re-added version too
    assert not any(
        erased_version in f.read_bytes()
        for f in (tmp_path / "db").rglob("*")
        if f.is_file() and f.name != "annex.lock"  # locked against readers on Windows while open
    )


def test_a_transaction_that_touched_an_erased_document_conflicts(coll):
    _, c = coll
    c.upsert(VICTIM, victim_vector())
    t = c.transaction()
    t.upsert(VICTIM, victim_vector(1))
    c.erase(VICTIM)
    with pytest.raises(ConflictError):
        t.commit()
    assert c.get(VICTIM) is None


def test_erasing_unknown_ids_is_harmless(coll):
    _, c = coll
    fill(c, 5)
    receipt = c.erase_many(["never-existed-1", "never-existed-2"])
    assert receipt.documents == 0 and receipt.verified and len(c) == 5


def test_the_graph_stays_navigable_after_erasing_a_tenth(tmp_path):
    db = Database(tmp_path / "g")
    c = db.create_collection("g", dim=DIM, metric=Metric.L2)
    c.planner.small_collection_threshold = 0
    c.planner.scan_speedup = 0.001
    rng = np.random.default_rng(3)
    data = rng.standard_normal((1500, DIM)).astype(np.float32)
    for i, v in enumerate(data):
        c.upsert(f"d{i}", v)
    gone = {f"d{i}" for i in range(0, 1500, 10)}
    c.erase_many(sorted(gone))
    keep = np.array([i for i in range(1500) if f"d{i}" not in gone])
    queries = rng.standard_normal((40, DIM)).astype(np.float32)
    hit = 0
    for q in queries:
        truth = {f"d{i}" for i in keep[np.argsort(((data[keep] - q) ** 2).sum(1))[:10]]}
        found = {h.id for h in c.search(q, k=10, ef=64).hits}
        assert not found & gone
        hit += len(found & truth)
    assert hit / (40 * 10) >= 0.95
    db.close()


@pytest.mark.parametrize("refit", [True, False])
def test_models_trained_on_erased_data_are_refit_or_reported(tmp_path, refit):
    db = Database(tmp_path / "pq")
    c = db.create_collection("pq", dim=32, index=IndexKind.HNSW_PQ)
    rng = np.random.default_rng(5)
    for i in range(1100):
        c.upsert(f"d{i}", rng.standard_normal(32))
    assert c._index.space.is_trained
    receipt = c.erase("d7", refit_models=refit)
    assert receipt.derived["pq_codebook"].startswith("refit" if refit else "stale")
    db.close()


def test_a_backup_restored_later_replays_the_erasures(coll, tmp_path):
    db, c = coll
    v = victim_vector()
    fill(c, 20)
    c.upsert(VICTIM, v, text=TEXT)
    c.flush()
    shutil.copytree(
        tmp_path / "db", tmp_path / "backup", ignore=shutil.ignore_patterns("annex.lock")
    )  # naive file-level backup
    c.erase(VICTIM)
    journal = c.erasure_journal()
    assert journal and all(VICTIM not in k for k in journal)  # digests, never ids
    assert VICTIM.encode() not in (tmp_path / "db" / "mem" / "data" / "erasures.log").read_bytes()
    assert traces(tmp_path / "backup", v)
    restored = Database(tmp_path / "backup").open_collection("mem", erasures=journal)
    assert restored.get(VICTIM) is None and len(restored) == 20
    assert traces(tmp_path / "backup", v) == []


def test_a_backup_taken_after_a_re_add_keeps_the_re_added_version(coll, tmp_path):
    db, c = coll
    v = victim_vector()
    c.upsert(VICTIM, v, {"v": 1})
    c.erase(VICTIM)
    c.upsert(VICTIM, v + 3, {"v": 2})
    c.flush()
    shutil.copytree(
        tmp_path / "db", tmp_path / "backup", ignore=shutil.ignore_patterns("annex.lock")
    )
    restored = Database(tmp_path / "backup").open_collection("mem", erasures=c.erasure_journal())
    assert restored.get(VICTIM).metadata == {"v": 2}


def test_a_stray_copy_fails_verification_loudly(coll, tmp_path):
    _, c = coll
    v = victim_vector()
    c.upsert(VICTIM, v, text=TEXT)
    stray = tmp_path / "db" / "mem" / "data" / "notes.bin"
    stray.write_bytes(b"xx" + v.tobytes())
    receipt = c.erase(VICTIM)
    assert receipt.stage == "applied" and not receipt.verified
    assert receipt.residual_files == ("notes.bin",)


# --------------------------------------------------------------- crashes
CHILD = textwrap.dedent(
    """
    import os, sys, numpy as np
    from annex import Database
    from annex.config import StorageConfig
    import annex.storage.lsm as lsm
    point = sys.argv[2]
    db = Database(sys.argv[1])
    c = db.create_collection("mem", dim=16, metric="l2",
                             storage=StorageConfig(memtable_max_records=8, compaction_trigger=2))
    rng = np.random.default_rng(1)
    for i in range(30):
        c.upsert(f"doc-{i:05d}", rng.standard_normal(16), {"i": i})
    victim = np.random.default_rng(99).standard_normal(16).astype(np.float32)
    c.upsert("VICTIM_ID", victim, text="TEXT")
    for i in range(30, 45):
        c.upsert(f"doc-{i:05d}", rng.standard_normal(16), {"i": i})
    die = lambda *a, **k: os._exit(9)
    if point == "before_purge":
        lsm.LSMStore._purge = die
    elif point == "before_wal_shred":
        real = lsm.WriteAheadLog.rotate
        lsm.WriteAheadLog.rotate = lambda self, shred=False, **kw: die() if shred else real(self, shred=shred, **kw)
    elif point == "before_old_segments_shredded":
        lsm.free = die
    c.erase("VICTIM_ID")
    os._exit(0)
    """
)


@pytest.mark.parametrize(
    "point", ["before_purge", "before_wal_shred", "before_old_segments_shredded"]
)
def test_a_crash_during_erasure_is_finished_by_recovery(tmp_path, point):
    script = CHILD.replace("VICTIM_ID", VICTIM).replace('"TEXT"', json.dumps(TEXT))
    proc = subprocess.run([sys.executable, "-c", script, str(tmp_path / "db"), point], check=False)
    assert proc.returncode == 9  # killed mid-erasure
    v = victim_vector()
    assert traces(tmp_path / "db", v)  # the crash left copies behind
    c = Database(tmp_path / "db").open_collection("mem")
    assert c.get(VICTIM) is None and len(c) == 45
    assert traces(tmp_path / "db", v) == []
    assert c._store.stats()["pending_erasures"] == 0


# --------------------------------------------------------------- replicas
def cluster(tmp_path):
    ids = ["n1", "n2", "n3"]
    transport = InProcessTransport()
    services, machines = {}, {}
    for i, node_id in enumerate(ids):
        c = Database(tmp_path / node_id).create_collection("c", dim=DIM, metric="l2", storage=SMALL)
        m = CollectionStateMachine(c)
        node = RaftNode(
            node_id, ids, seed=i * 19 + 3, apply_fn=m, snapshot_fn=m.snapshot, restore_fn=m.restore
        )
        s = RaftService(node, transport)
        transport.register(node_id, s)
        services[node_id], machines[node_id] = s, m
    return transport, services, machines


def drive(services, ms, clock):
    for _ in range(ms // 10):
        clock += 10
        for s in services.values():
            s.tick(clock)
    return clock


def test_erasure_replicates_and_leaves_no_payload_in_any_replica_or_log(tmp_path):
    from annex.cluster.state_machine import encode_command

    transport, services, machines = cluster(tmp_path)
    clock = drive(services, 2000, 0)
    leader = next(s for s in services.values() if s.is_leader)
    v = victim_vector()
    lagging = next(n for n in services if n != leader.id)
    for i in range(10):
        leader.propose(
            encode_command(
                "upsert", id=f"doc-{i:05d}", vector=np.ones(DIM) * i, metadata={}, text=None
            )
        )
    leader.propose(encode_command("upsert", id=VICTIM, vector=v, metadata={}, text=TEXT))
    clock = drive(services, 300, clock)
    assert all(m.collection.get(VICTIM) is not None for m in machines.values())
    transport.isolate(lagging)  # one replica misses the erasure and catches up by snapshot
    leader.propose(encode_command("erase", ids=[VICTIM]))
    clock = drive(services, 300, clock)
    assert machines[lagging].collection.get(VICTIM) is not None  # it really missed the erasure
    transport.heal()
    clock = drive(services, 2000, clock)
    lag = services[lagging].node
    assert (
        lag.snapshot_index >= leader.node.snapshot_index > 0
    )  # it caught up by snapshot, not by log
    assert machines[lagging].erased  # and learned the erasure from the snapshot
    for node_id, m in machines.items():
        assert m.collection.get(VICTIM) is None, node_id
        assert len(m.collection) == 10, node_id
        assert traces(tmp_path / node_id, v) == [], node_id
        node = services[node_id].node
        dumped = json.dumps([e.command for e in node.log] + node.applied_commands, default=str)
        assert VICTIM not in dumped and TEXT not in dumped, node_id
        assert VICTIM not in json.dumps(node.snapshot_data, default=str), node_id


# --------------------------------------------------------------- HTTP
def test_http_erase_returns_the_receipt(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from annex.server.app import create_app

    with TestClient(create_app(Database(tmp_path / "srv")), **LOCAL) as client:
        client.post("/v1/collections", json={"name": "c", "dim": 4})
        client.post(
            "/v1/collections/c/documents",
            json={"documents": [{"id": "a/b..c", "vector": [1, 2, 3, 4]}]},
        )
        r = client.post("/v1/collections/c/erase", json={"ids": ["a/b..c"]})
        assert r.status_code == 200 and r.json()["stage"] == "purged" and r.json()["documents"] == 1
        assert client.get("/v1/collections/c/documents/a%2Fb..c").status_code == 404


def test_receipt_states_what_the_engine_cannot_reach(coll):
    _, c = coll
    c.upsert(VICTIM, victim_vector())
    residual = " ".join(c.erase(VICTIM).residual)
    assert "backups" in residual and "process memory" in residual and "copy-on-write" in residual
    assert os.path.exists(c._store.dir / "erasures.log")
