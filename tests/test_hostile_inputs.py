"""Security pass on the importers, the verifier and the dimension limit: hostile files and certificates fail cleanly."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

from annex import Database
from annex.config import ConfigError
from annex.migrate import import_arrays, import_jsonl, import_npy

D = np.random.default_rng(2).standard_normal((20, 8)).astype(np.float32)
V = json.dumps(D[0].tolist())


def run(tmp_path, content: bytes | str, **kw):
    p = tmp_path / "in.jsonl"
    p.write_bytes(content if isinstance(content, bytes) else content.encode())
    with Database(tmp_path / "db") as db:
        return import_jsonl(db, "c", p, metric="l2", index="flat", **kw)


def test_a_deeply_nested_line_is_skipped_not_a_crash(tmp_path):
    good = f'{{"id":"b","vector":{V}}}'
    bomb = f'{{"id":"a","vector":{V},"metadata":{"[" * 200000}{"]" * 200000}}}'
    rep = run(tmp_path, bomb + "\n" + good)
    assert rep.written == 1 and rep.skipped[0].startswith("line 1")


def test_invalid_utf8_and_binary_junk_are_skipped_with_their_line_numbers(tmp_path):
    rep = run(
        tmp_path,
        f'{{"id":"a","vector":{V}}}\n'.encode()
        + b"\xff\xfe\n"
        + os.urandom(2000)
        + b"\n"
        + f'{{"id":"b","vector":{V}}}\n'.encode(),
    )
    assert rep.written == 2 and any(s.startswith("line 2") for s in rep.skipped)


def test_a_huge_line_is_refused_without_reading_it_all(tmp_path):
    rep = run(
        tmp_path,
        f'{{"id":"a","vector":{V}}}\n'
        + "x" * (20 * 1024 * 1024)
        + "\n"
        + f'{{"id":"b","vector":{V}}}\n',
    )
    assert rep.written == 2 and any("too long" in s for s in rep.skipped)


def test_numpy_input_must_be_a_matrix_and_say_what_is_wrong(tmp_path):
    with Database(tmp_path / "db") as db:
        np.save(tmp_path / "one.npy", np.arange(5, dtype=np.float32))
        with pytest.raises(ValueError, match="2-D"):
            import_npy(db, "a", tmp_path / "one.npy", metric="l2", index="flat")
        np.save(tmp_path / "three.npy", np.zeros((2, 3, 4), np.float32))
        with pytest.raises(ValueError, match="2-D"):
            import_npy(db, "b", tmp_path / "three.npy", metric="l2", index="flat")
        np.savez(tmp_path / "n.npz", other=np.zeros((2, 2)))
        with pytest.raises(ValueError, match="vectors"):
            import_npy(db, "c", tmp_path / "n.npz", metric="l2", index="flat")
        np.save(tmp_path / "s.npy", np.array([["a", "b"]]))
        with pytest.raises(ValueError, match="numbers"):
            import_npy(db, "d", tmp_path / "s.npy", metric="l2", index="flat")


def test_importing_vectors_of_another_size_into_an_existing_collection_says_so(tmp_path):
    with Database(tmp_path / "db") as db:
        import_arrays(db, "c", D[:5], metric="l2", index="flat")
        with pytest.raises(ValueError, match="dimension"):
            import_arrays(db, "c", D[:5, :4], metric="l2", index="flat")


def test_a_collection_cannot_be_given_an_absurd_dimension(tmp_path):
    with Database(tmp_path / "db") as db:
        with pytest.raises(ConfigError):
            db.create_collection("big", 10**8, metric="l2", index="flat")
        db.create_collection("ok", 16384, metric="l2", index="flat")


def test_a_certificate_with_a_filter_nested_to_the_stack_limit_fails_cleanly(tmp_path):
    with Database(tmp_path / "db") as db:
        c = db.create_collection("c", 8, metric="l2", index="flat")
        for i in range(20):
            c.upsert(f"d{i}", D[i], {"g": i % 3})
        cert = c.search(D[0], k=3, certify=True).certificate
        deep: dict = {"g": 1}
        for _ in range(5000):
            deep = {"$and": [deep]}
        assert c.verify({**cert, "filter": deep}, D[0])["ok"] is False
