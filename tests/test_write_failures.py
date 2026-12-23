"""A write that fails leaves no trace and does not stop later writes it had no part in.

Found by the bug hunt of 2026-12: a lone surrogate in a document's text failed the write half-way
and refused every later write of the collection ("reopen the collection to recover"); a write that
raised on a full disk was found after a restart; a crash while the log was being shredded left a
log that recovery refused to open.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

import annex
from annex import Database
from annex.config import StorageConfig
from annex.errors import CorruptionError, SchemaError
from annex.storage import LSMStore
from annex.storage import shred as shred_module
from annex.storage import wal as wal_module

DIM = 4
V = np.ones(DIM, dtype=np.float32)
LONE = "\ud800"

BAD_RECORDS = {
    "id": (f"doc{LONE}", {}, None),
    "text": ("doc", {}, f"alpha {LONE} beta"),
    "metadata value": ("doc", {"note": f"x{LONE}"}, None),
    "metadata key": ("doc", {f"k{LONE}": 1}, None),
    "nested metadata value": ("doc", {"a": [{"b": LONE}]}, None),
    "scope": ("doc", {"_scope": f"tenant{LONE}"}, None),
}


@pytest.fixture
def coll(tmp_path):
    db = Database(tmp_path / "db")
    c = db.create_collection("c", DIM, metric="l2", index="flat")
    c.upsert("ok", V, {"n": 1}, text="alpha beta")
    yield db, c
    db.close()


def _upsert(c, doc_id, meta, text):
    c.upsert(doc_id, V, meta, text)


def _upsert_many(c, doc_id, meta, text):
    c.upsert_many(
        [{"id": "fine", "vector": V}, {"id": doc_id, "vector": V, "metadata": meta, "text": text}]
    )


def _transaction(c, doc_id, meta, text):
    with c.transaction() as t:
        t.upsert("fine", V)
        t.upsert(doc_id, V, meta, text)


@pytest.mark.parametrize("path", [_upsert, _upsert_many, _transaction])
@pytest.mark.parametrize("field", sorted(BAD_RECORDS))
def test_a_string_the_log_cannot_store_is_refused_before_anything_is_written(
    tmp_path, coll, path, field
):
    db, c = coll
    seq, text_stats = c.current_seq, c._bm25.stats()
    with pytest.raises(SchemaError):
        path(c, *BAD_RECORDS[field])
    assert c.current_seq == seq and c.get("fine") is None
    assert c._bm25.stats() == text_stats
    c.upsert("after", V, text="gamma")  # the collection still takes writes
    assert c.get("after") is not None and c.get("ok") is not None
    db.close()
    c2 = Database(tmp_path / "db").open_collection("c")
    assert c2.get("fine") is None and c2.get("after") is not None
    for hit in c2.search(V, k=10).hits:  # every stored record reads back
        json.dumps(hit.metadata, ensure_ascii=False).encode("utf-8")


def test_unusable_inputs_are_schema_errors_and_do_not_stop_writes(coll):
    _, c = coll
    with pytest.raises(SchemaError):
        c.upsert_many([{"id": "s", "vector": "not a vector"}])
    with pytest.raises(SchemaError):
        c.upsert_many([{"vector": V}])
    with pytest.raises(SchemaError):
        c.upsert_many([{"id": "v", "vector": V, "if_version": "seven"}])
    with pytest.raises(SchemaError):
        c.upsert("s", [[1, 2], [3]])
    with pytest.raises(SchemaError), c.transaction() as t:
        t.upsert("fine", V)
        t.delete(["not", "an", "id"])
    with pytest.raises(SchemaError):
        c.delete(["not", "an", "id"])
    assert c.get("fine") is None
    c.upsert("after", V)
    assert c.delete("after") and c.get("after") is None


def test_http_lone_surrogate_is_400_and_the_collection_keeps_working(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from annex.server.app import create_app

    app = create_app(Database(tmp_path / "srv"))
    with TestClient(app, base_url="http://localhost", client=("127.0.0.1", 50000)) as client:
        assert client.post("/v1/collections", json={"name": "d", "dim": 3}).status_code < 300
        for doc in (
            '{"id":"a","vector":[1,0,0],"text":"x \\ud800 y"}',
            '{"id":"a","vector":[1,0,0],"metadata":{"k":"\\udfff"}}',
            '{"id":"a\\ud800","vector":[1,0,0]}',
        ):
            r = client.post(
                "/v1/collections/d/documents",
                content='{"documents":[' + doc + "]}",
                headers={"content-type": "application/json"},
            )
            assert r.status_code in (400, 422), r.text  # the request model refuses a bad id (422)
        r = client.post(
            "/v1/collections/d/documents",
            json={"documents": [{"id": "b", "vector": [0, 1, 0], "text": "fine"}]},
        )
        assert r.status_code == 200, r.text
        assert client.get("/v1/collections/d/documents/b").status_code == 200
        # erasure names its ids in the log by a keyed digest of their UTF-8: a lone surrogate
        # raised UnicodeEncodeError there, a 500 (review of 5fe2fbb)
        r = client.post(
            "/v1/collections/d/erase",
            content='{"ids":["b","x\\ud800"]}',
            headers={"content-type": "application/json"},
        )
        assert r.status_code in (400, 422), r.text
        assert client.get("/v1/collections/d/documents/b").status_code == 200


def test_erasing_an_id_that_is_not_valid_unicode_is_a_schema_error(coll):
    _, c = coll
    seq = c.current_seq
    with pytest.raises(SchemaError):
        c.erase_many(["ok", f"x{LONE}"])
    assert c.current_seq == seq and c.get("ok") is not None  # nothing was erased or logged
    c.upsert("after", V)  # and the collection still takes writes


# ----------------------------------------------------------------------
# I/O failures: a file-size limit makes the log's next write fail part-way
# ----------------------------------------------------------------------
_CHILD = textwrap.dedent(
    """
    import json, os, resource, sys
    import numpy as np
    from annex import Database
    root, mode = sys.argv[1], sys.argv[2]
    v = np.ones(4, dtype=np.float32)
    db = Database(root)
    c = db.create_collection("c", 4, metric="l2", index="flat")
    c.upsert("before", v, text="alpha beta")
    c.upsert("victim", v, text="gamma")
    wal = os.path.join(root, "c", "data", "wal.log")
    out = {"text_before": c._bm25.stats(), "seq_before": c.current_seq}
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    # room for the first frame of a batch but not for the whole write; less than a delete frame
    room = 10 if mode in ("delete", "erase") else 300
    resource.setrlimit(resource.RLIMIT_FSIZE, (os.path.getsize(wal) + room, hard))
    result = None
    try:
        if mode == "upsert":
            c.upsert("failed", v, {"pad": "p" * 2000}, text="delta")
        elif mode == "batch":
            c.upsert_many([{"id": "failed", "vector": v, "text": "delta"},
                           {"id": "failed2", "vector": v, "metadata": {"pad": "p" * 2000}}])
        elif mode == "delete":
            c.delete("victim")
        elif mode == "erase":
            result = c.erase("victim")
        out["raised"] = None
    except OSError as exc:
        out["raised"] = type(exc).__name__
    out["returned"] = result is not None
    resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
    out["in_process"] = {k: c.get(k) is not None for k in ("failed", "failed2", "victim", "before")}
    out["text_after"] = c._bm25.stats()
    out["seq_after"] = c.current_seq
    try:
        c.upsert("next", v)
        out["next"] = "ok"
    except Exception as exc:
        out["next"] = type(exc).__name__
    db.close()
    c2 = Database(root).open_collection("c")
    out["after_reopen"] = {k: c2.get(k) is not None for k in ("failed", "failed2", "victim", "before")}
    c2.upsert("after_reopen", v)
    out["writable_after_reopen"] = c2.get("after_reopen") is not None
    print(json.dumps(out))
    """
)


def _child(tmp_path: Path, mode: str) -> dict:
    src = str(Path(annex.__file__).resolve().parent.parent)
    env = {**os.environ, "PYTHONPATH": src, "PYTHONDONTWRITEBYTECODE": "1"}
    proc = subprocess.run(
        [sys.executable, "-c", _CHILD, str(tmp_path / "db"), mode],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


needs_rlimit = pytest.mark.skipif(
    sys.platform == "win32", reason="RLIMIT_FSIZE is a POSIX file-size limit"
)


@needs_rlimit
@pytest.mark.parametrize("mode", ["upsert", "batch"])
def test_a_write_that_failed_on_io_is_absent_in_process_and_after_reopen(tmp_path, mode):
    out = _child(tmp_path, mode)
    assert out["raised"] == "OSError"
    assert out["in_process"] == {"failed": False, "failed2": False, "victim": True, "before": True}
    assert out["after_reopen"] == out["in_process"]
    assert out["text_after"] == out["text_before"]  # the text index kept nothing of it
    assert out["seq_after"] == out["seq_before"]
    # an I/O error refuses writes until reopen, which replays what the disk really holds
    assert out["next"] == "CorruptionError"
    assert out["writable_after_reopen"]


@needs_rlimit
def test_a_delete_that_failed_on_io_leaves_the_document_in_process_and_on_disk(tmp_path):
    out = _child(tmp_path, "delete")
    assert out["raised"] == "OSError"
    assert out["in_process"]["victim"] and out["after_reopen"]["victim"]
    assert out["text_after"] == out["text_before"]


def test_a_failure_after_the_write_was_logged_withdraws_it(coll, tmp_path, monkeypatch):
    db, c = coll
    real = c._index.add

    def broken_add(*a, **k):
        raise MemoryError("injected")

    monkeypatch.setattr(c._index, "add", broken_add)
    with pytest.raises(MemoryError):
        c.upsert("x", V, text="never")
    monkeypatch.setattr(c._index, "add", real)
    with pytest.raises(CorruptionError):  # memory may hold part of it: refuse until reopen
        c.upsert("y", V)
    db.close()
    c2 = Database(tmp_path / "db").open_collection("c")
    assert c2.get("x") is None and c2.get("ok") is not None
    c2.upsert("y", V)


# ----------------------------------------------------------------------
# a crash while the log is being shredded
# ----------------------------------------------------------------------
class _Killed(BaseException):
    """Stands for the process dying: nothing after it runs, no cleanup, no close."""


def test_a_crash_while_shredding_the_log_leaves_a_store_that_opens(tmp_path, monkeypatch):
    cfg = StorageConfig(memtable_max_records=10**6, shred_freed=True)
    store = LSMStore(tmp_path / "s", 256, cfg)
    rng = np.random.default_rng(0)
    for i in range(1500):  # a log over one shredding chunk (1 MiB)
        store.put(f"r{i}", rng.normal(size=256).astype(np.float32), {"i": i})
    assert store.wal.size_bytes > 1 << 20
    real = shred_module.zero_fill

    def die_after_first_chunk(fh, size):
        real(fh, min(size, 1 << 20))  # the first chunk reaches the file, then the process dies
        raise _Killed

    monkeypatch.setattr(shred_module, "zero_fill", die_after_first_chunk)
    if hasattr(wal_module, "zero_fill"):
        monkeypatch.setattr(wal_module, "zero_fill", die_after_first_chunk)
    with pytest.raises(_Killed):
        store.flush()
    monkeypatch.setattr(shred_module, "zero_fill", real)
    reopened = LSMStore(tmp_path / "s", 256, cfg)
    assert len(reopened) == 1500
    assert reopened.get("r1499") is not None
    leftovers = [f.name for f in (tmp_path / "s").iterdir() if f.name.endswith(".tmp")]
    assert leftovers == []  # the moved-aside log was shredded as an orphan


# ----------------------------------------------------------------------
# erasure follows the same rule: log first, then memory
# ----------------------------------------------------------------------
@needs_rlimit
def test_an_erasure_that_failed_on_io_leaves_the_document_in_process_and_on_disk(tmp_path):
    out = _child(tmp_path, "erase")
    assert out["raised"] == "OSError" and not out["returned"]  # no receipt for a failed erasure
    assert out["in_process"]["victim"] and out["after_reopen"]["victim"]
    assert out["text_after"] == out["text_before"]
    assert out["seq_after"] == out["seq_before"]
    assert out["next"] == "CorruptionError"
    assert out["writable_after_reopen"]


def test_an_erasure_that_failed_before_logging_changes_nothing(coll, tmp_path, monkeypatch):
    db, c = coll
    c.upsert("victim", V, {"who": "x"}, text="secret words here")
    text_stats = c._bm25.stats()

    def full_disk(*a, **k):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(c._store.wal, "append_many", full_disk, raising=False)
    monkeypatch.setattr(c._store.wal, "append", full_disk)
    with pytest.raises(OSError):
        c.erase("victim")
    assert c.get("victim") is not None and c._bm25.stats() == text_stats
    assert c.search(V, k=5).hits  # the index still holds it
    monkeypatch.undo()
    with pytest.raises(CorruptionError):
        c.upsert("after", V)
    db.close()
    c2 = Database(tmp_path / "db").open_collection("c")
    assert c2.get("victim") is not None


def test_an_erasure_committed_but_not_finished_is_gone_here_and_after_reopen(
    coll, tmp_path, monkeypatch
):
    db, c = coll
    c.upsert("victim", V, {"who": "x"}, text="secret words here")

    def purge_fails(ids):
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(c._store, "_purge", purge_fails)
    with pytest.raises(OSError):  # reported, with no receipt
        c.erase("victim")
    assert c.get("victim") is None  # the ERASE frame is in the log: reopen finishes it
    with pytest.raises(CorruptionError):
        c.upsert("after", V)
    db.close()
    c2 = Database(tmp_path / "db").open_collection("c")
    assert c2.get("victim") is None and c2.get("ok") is not None
    assert c2.erase("victim").documents == 0


# ----------------------------------------------------------------------
# cosine: every stored row is unit length
# ----------------------------------------------------------------------
@pytest.mark.parametrize("scale", [1e-30, 1e-13, 1e25])
def test_a_cosine_vector_that_cannot_be_scaled_to_unit_length_is_refused(tmp_path, scale):
    db = Database(tmp_path / "db")
    c = db.create_collection("c", DIM, metric="cosine", index="flat")
    vec = np.full(DIM, scale, dtype=np.float32)
    assert vec.any() and np.isfinite(vec).all()  # not a zero vector, not NaN or Inf
    with pytest.raises(SchemaError):
        c.upsert("x", vec)
    with pytest.raises(SchemaError):
        c.upsert_many([{"id": "x", "vector": vec}])
    assert c.get("x") is None
    db.close()


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e15])
def test_a_cosine_vector_within_range_is_stored_at_unit_length(tmp_path, scale):
    db = Database(tmp_path / "db")
    c = db.create_collection("c", DIM, metric="cosine", index="flat")
    c.upsert("x", np.full(DIM, scale, dtype=np.float32))
    stored = c.get("x", include_vector=True).vector
    assert abs(float(np.linalg.norm(stored)) - 1.0) < 1e-6
    db.close()


def test_the_refusal_uses_the_normalisers_own_floor():
    from annex.util import math as m

    just_below = np.array([m.NORM_FLOOR * 0.9, 0.0, 0.0, 0.0], dtype=np.float64)
    at_floor = np.array([m.NORM_FLOOR, 0.0, 0.0, 0.0], dtype=np.float64)
    with pytest.raises(SchemaError):
        m.check_normalizable(just_below)
    m.check_normalizable(at_floor)
    assert abs(float(np.linalg.norm(m.l2_normalize(at_floor))) - 1.0) < 1e-12
