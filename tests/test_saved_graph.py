"""The graph saved beside a store, and loaded instead of built when the store is opened (L72)."""

from __future__ import annotations

import dataclasses
import errno
import json
import os
import shutil
import stat
import sys
from hashlib import blake2b

import numpy as np
import pytest

from annex import Database, graph_file, kernel
from annex.config import HNSWConfig, StorageConfig
from annex.errors import IndexError_
from annex.index.hnsw import HNSWIndex
from annex.index.hnsw_native import NativeHNSWIndex
from annex.index.saved import NONE, ROOT, SavedGraph
from annex.index.space import ExactSpace
from annex.storage import lsm
from annex.types import Metric

CFG = HNSWConfig(m=4, ef_construction=16, ef_search=16, seed=11)
DIM = 6
KINDS = ("gaussian", "duplicates", "grid")
native = pytest.mark.skipif(not kernel.HAS_SAVED_GRAPH, reason="the kernel saves no graph")
BACKENDS = [pytest.param("1", marks=native, id="native"), pytest.param("0", id="python")]


def _data(kind: str, n: int, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if kind == "duplicates":
        return rng.standard_normal((n // 5 + 1, DIM)).astype(np.float32)[rng.integers(0, n // 5, n)]
    if kind == "grid":
        return rng.integers(-2, 3, size=(n, DIM)).astype(np.float32)
    return rng.standard_normal((n, DIM)).astype(np.float32)


def _index(cls, metric=Metric.L2):
    return cls(ExactSpace(DIM, metric, capacity=16), CFG)


def _fields(saved: SavedGraph) -> list[list[int]]:
    return [np.atleast_1d(getattr(saved, f.name)).tolist() for f in dataclasses.fields(saved)]


def _churned(cls, data: np.ndarray, metric=Metric.L2):
    """A graph with a history: rows deleted, erased and overwritten."""
    index = _index(cls, metric)
    for key, row in enumerate(data):
        index.add(key, row)
    rng = np.random.default_rng(7)
    for key in rng.permutation(len(data))[:24].tolist():
        [index.remove, index.purge, lambda k: index.add(k, data[k - 1])][key % 3](key)
    return index


# ---------------------------------------------------------------------- the arrays
@native
@pytest.mark.parametrize("metric", [Metric.L2, Metric.DOT], ids=lambda m: m.value)
@pytest.mark.parametrize("kind", KINDS)
def test_both_graphs_are_saved_as_the_same_arrays_and_come_back_link_for_link(kind, metric):
    data = _data(kind, 200)
    py, nat = _churned(HNSWIndex, data, metric), _churned(NativeHNSWIndex, data, metric)
    saved = py.dump()
    assert _fields(nat.dump()) == _fields(saved)
    held = saved.carrier != NONE
    rows = py.space.data[held]
    again = []
    for cls in (HNSWIndex, NativeHNSWIndex):
        index = _index(cls, metric)
        index.load(saved, ~held, rows)
        again.append(_fields(index.dump()))
        keys = np.flatnonzero(held)
        for new, old in enumerate(keys.tolist()):
            for level in range(py.levels_of(old) + 1):
                links = [int(np.searchsorted(keys, n)) for n in py.neighbors(old, level)]
                assert index.neighbors(new, level) == links
    assert again[0] == again[1]


@native
@pytest.mark.parametrize("share", [0.02, 0.3, 0.9])
@pytest.mark.parametrize("kind", KINDS)
def test_rows_that_left_leave_a_whole_graph_and_both_backends_the_same_one(kind, share):
    data = _data(kind, 220)
    saved = _churned(HNSWIndex, data).dump()
    vectors = np.array(data)
    for key in range(1, len(data)):  # as `_churned` wrote them
        if saved.carrier[key] != NONE:
            vectors[key] = _churned_row(data, key)
    rng = np.random.default_rng(5)
    gone = (saved.carrier == NONE) | (rng.random(len(data)) < share)
    kept = vectors[~gone]
    graphs = []
    for cls, threads in ((HNSWIndex, 0), (NativeHNSWIndex, 1), (NativeHNSWIndex, 5)):
        index = _index(cls)
        index.load(saved, gone, kept, threads=threads)
        index.dump().check(CFG.m, CFG.m_max0)
        found = {k for k, _ in index.search(kept[0], len(kept), ef=len(kept))}
        assert found == set(range(len(kept)))
        for i, row in enumerate(_data(kind, 40, seed=9)):  # and it goes on growing alike
            index.add(len(kept) + i, row)
        graphs.append(_fields(index.dump()))
        with pytest.raises(IndexError_, match="empty index"):
            index.load(saved, gone, kept)
    assert graphs[0] == graphs[1] == graphs[2]


def _churned_row(data: np.ndarray, key: int) -> np.ndarray:
    picked = np.random.default_rng(7).permutation(len(data))[:24]
    return data[key - 1] if key in picked and key % 3 == 2 else data[key]


def _damage(saved: SavedGraph, rng: np.random.Generator) -> SavedGraph:
    """One number of one array changed: to one nearby, to a special value or to noise; or an array cut or grown."""
    name = rng.choice(["carrier", "level", "parent", "degree", "links", "entry"])
    if name == "entry":
        return dataclasses.replace(saved, entry=int(rng.choice([0, 7, 59, 10**6, ROOT, NONE])))
    array = getattr(saved, name).copy()
    if rng.random() < 0.1:
        array = array[:-1] if rng.random() < 0.5 else np.append(array, array[-1:])
        return dataclasses.replace(saved, **{name: array})
    at = rng.integers(len(array))
    high = np.iinfo(array.dtype).max
    values = [0, 1, 2, int(array[at]) + 1, len(saved.level), high, high - 1, high // 2]
    array[at] = min(int(rng.choice(values)), high)
    return dataclasses.replace(saved, **{name: array})


@native
def test_damaged_arrays_are_refused_or_load_as_a_sound_graph_and_never_panic():
    data = _data("duplicates", 60)
    base = _index(HNSWIndex)
    for key, row in enumerate(data):
        base.add(key, row)
    saved, rng, refused = base.dump(), np.random.default_rng(1), 0
    for _ in range(1500):
        bad = _damage(saved, rng)
        gone = rng.random(60) < 0.2
        results = []
        for cls in (HNSWIndex, NativeHNSWIndex):
            index = _index(cls)
            try:
                index.load(bad, gone, data[~gone])
            except ValueError:
                results.append(None)
                assert cls is HNSWIndex or index.entry_point is None  # refused, and nothing changed
                continue
            index.dump().check(CFG.m, CFG.m_max0)
            results.append(_fields(index.dump()))
        assert results[0] == results[1]
        refused += results[0] is None
    assert refused > 1000


@pytest.mark.parametrize("cls", [HNSWIndex, pytest.param(NativeHNSWIndex, marks=native)])
def test_what_would_hang_a_walk_or_hide_a_row_is_refused(cls):
    data = _data("gaussian", 60)
    base = _index(cls)
    for key, row in enumerate(data):
        base.add(key, row)
    saved = base.dump()
    keep = np.zeros(60, dtype=bool)

    def refused(match: str, vectors: np.ndarray = data, **change: object) -> None:
        with pytest.raises(ValueError, match=match):
            _index(cls).load(dataclasses.replace(saved, **change), keep, vectors)

    root = int(np.flatnonzero(saved.parent == ROOT)[0])
    kid = int(np.flatnonzero(saved.parent == root)[0])
    circle = saved.parent.copy()
    circle[root] = kid
    refused("root", parent=circle)
    other = int(np.flatnonzero(saved.parent != root)[1 if root == 0 else 0])
    circle[other] = ROOT
    refused("circle|both lists", parent=circle)
    links = saved.links.copy()
    links[0] = 10**9
    refused("level|no row", links=links)
    end = int(saved.degree[0])
    held = set(saved.links[:end].tolist())
    more = [n for n in range(1, 60) if n not in held][: CFG.m_max0 + CFG.m + 2 - len(held)]
    degree = saved.degree.copy()
    degree[0] += len(more)
    crowded = np.insert(saved.links, end, np.array(more, dtype=np.uint32))
    refused("over its cap", degree=degree, links=crowded)
    level = saved.level.copy()
    level[5] = 2**30
    refused("level|entry", level=level)
    twice = data.copy()
    twice[8] = twice[9]
    refused("same vector", vectors=twice)
    carrier, copy = saved.carrier.copy(), int(np.flatnonzero(saved.parent == root)[0])
    carrier[copy] = root
    refused("carry itself", carrier=carrier)


# ---------------------------------------------------------------------- a collection
@pytest.fixture(params=BACKENDS)
def backend(request, monkeypatch):
    monkeypatch.setenv("ANNEX_NATIVE_GRAPH", request.param)
    monkeypatch.setattr(graph_file, "MIN_ROWS", 40)
    return request.param


ROWS = _data("gaussian", 400, seed=21)


def _fill(path, n=120, **kwargs):
    """A database with ``n`` records, closed, so that its graph is saved."""
    with Database(path) as db:
        c = db.create_collection("c", DIM, metric="l2", hnsw=CFG, **kwargs)
        c.upsert_many(
            [{"id": f"document-{i}", "vector": ROWS[i], "text": f"the text {i}"} for i in range(n)]
        )
    assert _file(path).exists()


def _file(path):
    return path / "c" / "data" / lsm.GRAPH


def _answers(c, k=10):
    """What the walk over the graph finds: a search of so few rows would scan them."""
    ids = {key: ver.doc_id for key, ver in c._versions.items()}
    found = [c._index.search(q, k, ef=16, allow=ids.__contains__) for q in ROWS[300:330]]
    return [[(ids[key], d) for key, d in hits] for hits in found]


def _loaded(c) -> int:
    return c.stats()["index"]["loaded_rows"]


def _graph(c):
    return _fields(c._index.dump())


def _built(path):
    """The graph an open builds with no file to load, and its answers."""
    other = path.with_name("built")
    shutil.rmtree(other, ignore_errors=True)
    shutil.copytree(path, other, ignore=shutil.ignore_patterns(lsm.GRAPH, "annex.lock"))
    with Database(other) as db:
        assert _loaded(db["c"]) == 0
        return _graph(db["c"]), _answers(db["c"])


def test_a_reopened_collection_loads_its_graph_and_answers_as_before(tmp_path, backend):
    with Database(tmp_path / "db") as db:
        c = db.create_collection("c", DIM, metric="cosine", hnsw=CFG)
        for i in range(120):
            c.upsert(f"d{i}", ROWS[i])
        before = _answers(c), _graph(c)
    with Database(tmp_path / "db") as db:
        assert _loaded(db["c"]) == 120
        assert (_answers(db["c"]), _graph(db["c"])) == before
        db["c"].upsert("new", ROWS[200])
        assert db["c"].search(ROWS[200], k=1).ids() == ["new"]


def test_a_process_that_died_leaves_a_graph_the_next_one_brings_up_to_date(tmp_path, backend):
    _fill(tmp_path / "db")
    with Database(tmp_path / "db") as db:
        c = db["c"]
        for i in range(0, 20, 2):
            c.delete(f"document-{i}")
        for i in range(1, 20, 2):
            c.upsert(f"document-{i}", ROWS[150 + i])
        exact = [c.search(q, k=10, certify=True).ids() for q in ROWS[300:330]]
        shutil.copytree(
            tmp_path / "db", tmp_path / "copy", ignore=shutil.ignore_patterns("annex.lock")
        )
    with Database(tmp_path / "copy") as db:
        c = db["c"]
        assert _loaded(c) == 100 and len(c) == 110
        assert c._index.stats()["nodes"] == 110
        from annex.coverage import graph_coverage

        assert graph_coverage(c)["ok"]
        assert [c.search(q, k=10, certify=True).ids() for q in ROWS[300:330]] == exact
        assert len(c.search(ROWS[0], k=110, ef=200).hits) == 110
    with Database(tmp_path / "copy") as db:  # closing saved the graph without the rows that left
        assert _loaded(db["c"]) == 110


def test_a_large_write_is_saved_without_waiting_for_a_close(tmp_path, backend):
    db = Database(tmp_path / "db")
    c = db.create_collection("c", DIM, metric="l2", hnsw=CFG)
    c.upsert_many([{"id": f"d{i}", "vector": ROWS[i]} for i in range(100)])
    shutil.copytree(tmp_path / "db", tmp_path / "copy", ignore=shutil.ignore_patterns("annex.lock"))
    db.close()
    with Database(tmp_path / "copy") as db:
        assert _loaded(db["c"]) == 100


def test_a_graph_most_rows_have_left_is_built_again(tmp_path, backend):
    _fill(tmp_path / "db")
    for start in (0, 20, 40):  # over several restarts too
        with Database(tmp_path / "db") as db:
            assert _loaded(db["c"]) == 120 - start
            for i in range(start, start + 20):
                db["c"].delete(f"document-{i}")
    assert not _file(tmp_path / "db").exists()
    with Database(tmp_path / "db") as db:
        assert _loaded(db["c"]) == 0 and len(db["c"]) == 60


def test_rows_that_left_after_the_save_count_as_well(tmp_path, backend):
    _fill(tmp_path / "db")
    with Database(tmp_path / "db") as db:
        for i in range(60):
            db["c"].delete(f"document-{i}")
        shutil.copytree(
            tmp_path / "db", tmp_path / "copy", ignore=shutil.ignore_patterns("annex.lock")
        )
    _opens_as_built(tmp_path / "copy")


def test_what_a_dead_record_was_leaves_no_mark(tmp_path, backend):
    """Not even a digest: the user may have replaced or deleted it to be rid of it."""
    _fill(tmp_path / "db")
    with Database(tmp_path / "db") as db:
        db["c"].delete("document-3")
        db["c"].upsert("document-4", ROWS[200])
    raw = _file(tmp_path / "db").read_bytes()
    size = int.from_bytes(raw[8:12], "little")
    rows, at = json.loads(raw[12 : 12 + size])["lengths"][0], 12 + size + 32
    seqs = np.frombuffer(raw, "<i8", rows, at)
    marks = np.frombuffer(raw, "<u8", rows, at + 8 * rows)
    assert rows == 121 and np.flatnonzero(seqs == 0).tolist() == [3, 4]
    assert np.flatnonzero(marks == 0).tolist() == [3, 4]


def test_a_half_written_file_is_removed_by_the_next_open_or_erasure(tmp_path, backend):
    _fill(tmp_path / "db")
    left = _file(tmp_path / "db").with_suffix(".agrf.tmp")
    left.write_bytes(b"half")
    with Database(tmp_path / "db") as db:
        assert _loaded(db["c"]) == 120 and not left.exists()
        left.write_bytes(b"half")  # a save that failed for want of space
        db["c"].erase("document-3")
        assert not left.exists()


def test_the_file_holds_no_vector_no_id_and_no_text(tmp_path, backend):
    _fill(tmp_path / "db")
    raw = _file(tmp_path / "db").read_bytes()
    assert stat.S_IMODE(_file(tmp_path / "db").stat().st_mode) == 0o600 or os.name == "nt"
    for i in range(120):
        assert ROWS[i].tobytes() not in raw and ROWS[i][:2].tobytes() not in raw
    assert b"document" not in raw and b"the text" not in raw


@native
def test_a_loaded_graph_has_the_codes_of_its_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(graph_file, "MIN_ROWS", 40)
    _fill(tmp_path / "db")
    plain = _built(tmp_path / "db")[1]
    monkeypatch.setenv("ANNEX_S5", "1")
    with Database(tmp_path / "db") as db:
        if not db["c"].stats()["index"]["traversal_codes"]:
            pytest.skip("the kernel was built without s5")
        assert _loaded(db["c"]) == 120 and _answers(db["c"]) == plain
        assert db["c"].stats()["index"]["codes_skipped"] > 0


# ---------------------------------------------------------------------- erasure
def test_an_erasure_destroys_the_file_and_the_graph_it_leaves_is_not_saved(
    tmp_path, backend, monkeypatch
):
    _fill(tmp_path / "db")
    with Database(tmp_path / "db") as db:
        zeroed = []
        real = lsm.free
        monkeypatch.setattr(
            lsm, "free", lambda p, **kw: (zeroed.append((p.name, kw)), real(p, **kw))
        )
        assert db["c"].erase("document-7").verified
        assert (lsm.GRAPH, {"shred_first": True, "keep_shared": False}) in zeroed
        assert not _file(tmp_path / "db").exists()
        db["c"].upsert("more", ROWS[250])
    assert not _file(tmp_path / "db").exists()
    want = _built(tmp_path / "db")
    with Database(tmp_path / "db") as db:  # the graph of a collection that never held the row
        assert _loaded(db["c"]) == 0 and (_graph(db["c"]), _answers(db["c"])) == want
    with Database(tmp_path / "db") as db:
        assert _loaded(db["c"]) == 120


def test_a_restored_backup_does_not_use_the_graph_of_what_was_erased(tmp_path, backend):
    _fill(tmp_path / "db")
    shutil.copytree(tmp_path / "db", tmp_path / "backup")
    with Database(tmp_path / "db") as db:
        db["c"].erase("document-7")
        journal = db["c"].erasure_journal()
    with Database(tmp_path / "backup") as db:
        c = db.open_collection("c", erasures=journal)
        assert _loaded(c) == 0 and c.get("document-7") is None


def test_a_file_that_outlived_an_erasure_is_refused_and_removed(tmp_path, backend):
    """As an engine that does not know the file would leave it."""
    _fill(tmp_path / "db")
    old = _file(tmp_path / "db").read_bytes()
    with Database(tmp_path / "db") as db:
        db["c"].erase("document-119")
    _file(tmp_path / "db").write_bytes(old)
    want = _built(tmp_path / "db")
    with Database(tmp_path / "db") as db:
        assert _loaded(db["c"]) == 0 and (_graph(db["c"]), _answers(db["c"])) == want
        assert _file(tmp_path / "db").read_bytes() != old


# ---------------------------------------------------------------------- files that cannot be trusted
def _opens_as_built(path) -> None:
    want = _built(path)
    with Database(path) as db:
        assert _loaded(db["c"]) == 0 and (_graph(db["c"]), _answers(db["c"])) == want


def test_a_damaged_file_costs_a_build_and_nothing_else(tmp_path, backend):
    _fill(tmp_path / "db")
    good, rng = _file(tmp_path / "db").read_bytes(), np.random.default_rng(2)
    cases = [b"", b"x", good[:31], good[:-1], good + b"\0", bytes(len(good))]
    for at in rng.integers(0, len(good), 6).tolist():
        cases.append(good[:at] + bytes([good[at] ^ (1 << int(rng.integers(8)))]) + good[at + 1 :])
    for bad in cases:
        _file(tmp_path / "db").write_bytes(bad)
        _opens_as_built(tmp_path / "db")
    with Database(tmp_path / "db") as db:
        assert _loaded(db["c"]) == 120  # and the build was saved


def test_a_file_written_under_another_key_is_not_used(tmp_path, backend, monkeypatch):
    """A database received from someone else: the graph is well formed, and could hide any row it likes."""
    monkeypatch.setenv("ANNEX_GRAPH_KEY", str(tmp_path / "theirs"))
    _fill(tmp_path / "db")
    monkeypatch.setenv("ANNEX_GRAPH_KEY", str(tmp_path / "mine"))
    _opens_as_built(tmp_path / "db")


@pytest.mark.parametrize("digest", ["old", "new"])
def test_a_sound_graph_with_other_links_is_not_used(tmp_path, backend, digest):
    """Made from a file of this user's by someone without the key, who cannot renew the code of the header."""
    _fill(tmp_path / "db")
    raw = _file(tmp_path / "db").read_bytes()
    size = int.from_bytes(raw[8:12], "little")
    head, code, body = raw[12 : 12 + size], raw[12 + size : 44 + size], bytearray(raw[44 + size :])
    links = len(body) - 4 * json.loads(head)["lengths"][-1]
    body[links : links + 8] = body[links + 4 : links + 8] + body[links : links + 4]
    if digest == "new":
        old, new = (blake2b(b).hexdigest().encode() for b in (raw[44 + size :], body))
        assert old in head
        head = head.replace(old, new)
    _file(tmp_path / "db").write_bytes(raw[:12] + head + code + body)
    _opens_as_built(tmp_path / "db")


def test_a_key_that_came_with_the_database_vouches_for_nothing(tmp_path, backend, monkeypatch):
    monkeypatch.setenv("ANNEX_GRAPH_KEY", str(tmp_path / "theirs"))
    _fill(tmp_path / "db")
    shutil.copy(tmp_path / "theirs", tmp_path / "db" / "graph.key")
    monkeypatch.setenv("ANNEX_GRAPH_KEY", str(tmp_path / "db" / "graph.key"))
    _opens_as_built(tmp_path / "db")
    assert not _file(tmp_path / "db").exists()


@pytest.mark.parametrize("value", ["off", "unwritable"])
def test_without_a_key_nothing_is_saved_and_nothing_fails(tmp_path, backend, monkeypatch, value):
    _fill(tmp_path / "db")
    (tmp_path / "file").write_bytes(b"")  # nothing can be made below a file, on any platform
    monkeypatch.setenv(
        "ANNEX_GRAPH_KEY", {"off": "0", "unwritable": str(tmp_path / "file/key")}[value]
    )
    _opens_as_built(tmp_path / "db")
    assert not _file(tmp_path / "db").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX files")
@pytest.mark.parametrize("what", ["link", "pipe", "directory", "sparse", "longer"])
def test_what_stands_in_for_the_file_is_not_followed_waited_for_or_read_whole(
    tmp_path, backend, what
):
    _fill(tmp_path / "db")
    path, outside = _file(tmp_path / "db"), tmp_path / "outside"
    outside.write_bytes(path.read_bytes())
    kept = outside.read_bytes()
    path.unlink()
    if what == "link":
        path.symlink_to(outside)  # a good graph, but not this directory's
    elif what == "pipe":
        os.mkfifo(path)
    elif what == "directory":
        path.mkdir()
    else:
        path.write_bytes(kept if what == "longer" else b"")
        os.truncate(path, 1 << 40)
    with Database(tmp_path / "db") as db:
        assert _loaded(db["c"]) == 0 and len(_answers(db["c"])[0]) == 10
        assert db["c"].erase("document-3").verified
    assert outside.read_bytes() == kept


def test_a_file_is_not_given_the_memory_its_collection_could_need(tmp_path, monkeypatch):
    """``collection.json`` comes with the directory too, and its parameters decide how large a graph can be."""
    from annex.storage.sealed import read_sealed, write_sealed

    with Database(tmp_path / "db") as db:
        c = db.create_collection("c", DIM, metric="l2", hnsw=CFG)
        c.upsert_many([{"id": f"d{i}", "vector": ROWS[i]} for i in range(20)])
    config = tmp_path / "db" / "c" / "collection.json"
    doc, _ = read_sealed(config)
    doc["hnsw"]["m"] = doc["hnsw"]["ef_construction"] = 10**6
    write_sealed(config, doc)
    _file(tmp_path / "db").write_bytes(b"x")
    with Database(tmp_path / "db") as db:
        assert len(db["c"]) == 20 and _loaded(db["c"]) == 0


@pytest.mark.parametrize("blank", [b"", bytes(65)], ids=["empty", "zeros"])
def test_a_key_file_a_power_cut_emptied_is_made_again(tmp_path, backend, monkeypatch, blank):
    key = tmp_path / "graph.key"
    monkeypatch.setenv("ANNEX_GRAPH_KEY", str(key))
    key.write_bytes(blank)
    key.chmod(0o600)
    _fill(tmp_path / "db")
    assert len(key.read_bytes().strip()) == 64
    with Database(tmp_path / "db") as db:
        assert _loaded(db["c"]) == 120


def test_a_key_file_that_holds_something_else_is_left_alone_and_reported(
    tmp_path, backend, monkeypatch, caplog
):
    key = tmp_path / "graph.key"
    monkeypatch.setenv("ANNEX_GRAPH_KEY", str(key))
    key.write_bytes(b"notes")
    key.chmod(0o600)
    with Database(tmp_path / "db") as db:
        c = db.create_collection("c", DIM, metric="l2", hnsw=CFG)
        c.upsert_many([{"id": f"d{i}", "vector": ROWS[i]} for i in range(120)])
    assert key.read_bytes() == b"notes" and not _file(tmp_path / "db").exists()
    (said,) = [r for r in caplog.records if "graphs are not saved" in r.getMessage()]
    assert said.levelname == "WARNING"


def test_a_sequence_number_given_twice_is_not_mistaken_for_the_same_record(tmp_path, backend):
    """A power cut can take the end of the log and leave the graph, which was synced: the numbers are then given again."""
    _fill(tmp_path / "db", 100)
    shutil.copytree(tmp_path / "db", tmp_path / "cut")
    for path, at in (("db", 100), ("cut", 200)):
        with Database(tmp_path / path) as db:
            db["c"].upsert_many([{"id": f"n{i}", "vector": ROWS[at + i]} for i in range(10)])
    shutil.copy(_file(tmp_path / "db"), _file(tmp_path / "cut"))
    _opens_as_built(tmp_path / "cut")


def test_a_file_that_lacks_a_record_is_not_used(tmp_path, backend):
    """It has a record the store had lost, or the other way round: only newer records may be missing."""
    _fill(tmp_path / "db", 100)
    old = _file(tmp_path / "db").read_bytes()
    with Database(tmp_path / "db") as db:
        db["c"].upsert("n", ROWS[200])
        db["c"].upsert("document-50", ROWS[201])
    _file(tmp_path / "db").write_bytes(old)
    with Database(tmp_path / "db") as db:
        assert _loaded(db["c"]) == 99  # the replaced one left, the two new ones were added
    newer = _file(tmp_path / "db").read_bytes()
    shutil.rmtree(tmp_path / "db")
    _fill(tmp_path / "db", 100)
    _file(tmp_path / "db").write_bytes(newer)
    _opens_as_built(tmp_path / "db")


def test_a_collection_with_other_parameters_does_not_use_the_file(tmp_path, backend):
    from annex.storage.sealed import read_sealed, write_sealed

    _fill(tmp_path / "db")
    config = tmp_path / "db" / "c" / "collection.json"
    doc, _ = read_sealed(config)
    doc["hnsw"]["m"] = 5
    write_sealed(config, doc)
    _opens_as_built(tmp_path / "db")


# ---------------------------------------------------------------------- writing it
def test_a_failed_save_is_not_a_failed_write(tmp_path, backend, monkeypatch):
    _fill(tmp_path / "db")
    real = os.fsync

    def full(fd):
        if os.name != "nt" and os.readlink(f"/proc/self/fd/{fd}").endswith(f"{lsm.GRAPH}.tmp"):
            raise OSError(errno.ENOSPC, "no space")
        real(fd)

    if not os.path.isdir("/proc/self/fd"):
        pytest.skip("needs /proc")
    with monkeypatch.context() as m, Database(tmp_path / "db") as db:
        m.setattr(os, "fsync", full)
        db["c"].upsert_many([{"id": f"n{i}", "vector": ROWS[200 + i]} for i in range(60)])
        db["c"].upsert("last", ROWS[290])
        assert not list(
            _file(tmp_path / "db").parent.glob("*.tmp")
        )  # it may be what filled the disk
        db.close()
    with Database(tmp_path / "db") as db:
        assert len(db["c"]) == 181 and db["c"].search(ROWS[290], k=1).ids() == ["last"]


def test_a_crash_at_any_step_of_a_save_leaves_a_database_that_opens(tmp_path, backend, monkeypatch):
    class Killed(BaseException):
        pass

    real_replace = os.replace

    def dies(
        *a, **kw
    ):  # what a killed process leaves is what there is now: nothing cleans up after it
        shutil.copytree(
            tmp_path / step,
            tmp_path / f"{step}-after",
            ignore=shutil.ignore_patterns("annex.lock"),
            dirs_exist_ok=True,
        )
        raise Killed

    def dies_at_the_file(a, b):
        return dies() if str(b).endswith(lsm.GRAPH) else real_replace(a, b)

    _fill(tmp_path / "base")
    for step in ("free", "replace", "fsync_dir"):
        shutil.copytree(tmp_path / "base", tmp_path / step)
        db = Database(tmp_path / step)
        c = db["c"]
        c.upsert("new", ROWS[200])
        with monkeypatch.context() as m:
            if step == "replace":
                m.setattr(os, "replace", dies_at_the_file)
            else:
                m.setattr(graph_file, step, dies)
            with pytest.raises(Killed):
                c._save_graph(closing=True)
        db.close()
        with Database(tmp_path / f"{step}-after") as db:
            assert len(db["c"]) == 121
            assert _loaded(db["c"]) == {"free": 120, "replace": 0, "fsync_dir": 121}[step]
            assert db["c"].search(ROWS[200], k=1).ids() == ["new"]


def test_a_save_that_fails_is_not_tried_again_by_every_write(tmp_path, backend, monkeypatch):
    _fill(tmp_path / "db")
    path = _file(tmp_path / "db")
    path.unlink()
    (path / "sub").mkdir(parents=True)  # nothing can take its place
    tries = []
    real = graph_file.GraphFile._write
    monkeypatch.setattr(
        graph_file.GraphFile, "_write", lambda self, *a: (tries.append(1), real(self, *a))
    )
    with Database(tmp_path / "db") as db:
        c = db["c"]
        for i in range(39):
            c.upsert(f"n{i}", ROWS[200 + i])
        assert len(tries) == 1  # at the open
        c.upsert("n39", ROWS[239])  # a third more rows: worth another try
        assert len(tries) == 2
        c.upsert("n40", ROWS[240])
        shutil.rmtree(path)
    assert len(tries) == 3
    with Database(tmp_path / "db") as db:
        assert _loaded(db["c"]) == 161


def test_the_file_a_new_one_replaces_is_zeroed_unless_a_backup_holds_it(
    tmp_path, backend, monkeypatch
):
    _fill(tmp_path / "db")
    freed = []
    real = graph_file.free
    monkeypatch.setattr(graph_file, "free", lambda p, **kw: (freed.append(kw), real(p, **kw)))
    backup = tmp_path / "backup"
    os.link(_file(tmp_path / "db"), backup)
    kept = backup.read_bytes()
    with Database(tmp_path / "db") as db:
        db["c"].upsert("new", ROWS[200])
    assert freed == [{"shred_first": True, "keep_shared": True}]
    assert backup.read_bytes() == kept and _file(tmp_path / "db").read_bytes() != kept


def test_a_rebuilt_index_is_saved_with_its_new_keys(tmp_path, backend):
    _fill(tmp_path / "db", storage=StorageConfig(memtable_max_records=50))
    with Database(tmp_path / "db") as db:
        c = db["c"]
        c.erase("document-5")
        for i in range(10, 60):
            c.upsert(f"document-{i}", ROWS[200 + i])
        c.rebuild_index()
        before = _answers(c), _graph(c)
    with Database(tmp_path / "db") as db:
        assert _loaded(db["c"]) == 119 and (_answers(db["c"]), _graph(db["c"])) == before


def test_small_and_other_collections_have_no_file(tmp_path, monkeypatch):
    monkeypatch.setenv("ANNEX_GRAPH_KEY", str(tmp_path / "key"))
    with Database(tmp_path / "db") as db:
        for name, kind in (("c", "hnsw"), ("f", "flat")):
            c = db.create_collection(name, DIM, index=kind)
            c.upsert_many([{"id": str(i), "vector": ROWS[i]} for i in range(200)])
    assert not list((tmp_path / "db").rglob(lsm.GRAPH)) and not (tmp_path / "key").exists()
