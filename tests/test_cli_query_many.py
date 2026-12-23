"""``annex query-many``: a batch of vector queries from a file, on one snapshot (L45, CLI half)."""

from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("typer")
from typer.testing import CliRunner  # noqa: E402

from annex import Database  # noqa: E402
from annex.cli import app  # noqa: E402

runner = CliRunner()
DIM = 6


@pytest.fixture
def made(tmp_path):
    data = tmp_path / "db"
    db = Database(data)
    c = db.create_collection("m", DIM, index="flat", metric="l2")
    rng = np.random.default_rng(5)
    vecs = rng.normal(size=(40, DIM)).astype(np.float32)
    for i, v in enumerate(vecs):
        c.upsert(f"d{i}", v, {"g": i % 3})
    db.close()
    return data, vecs, tmp_path


def run(data, *args):
    return runner.invoke(app, ["query-many", "m", *args, "--data", str(data)])


def test_a_npy_batch_answers_exactly_what_each_single_query_answers(made):
    data, vecs, tmp = made
    qs = vecs[:5] + 0.01
    np.save(tmp / "q.npy", qs)
    out = tmp / "answers.json"
    r = run(data, "--vectors", str(tmp / "q.npy"), "-k", "4", "--out", str(out))
    assert r.exit_code == 0, r.output
    got = json.loads(out.read_text())
    assert len(got["ids"]) == 5
    with Database(data) as db:
        c = db["m"]
        for i, q in enumerate(qs):
            one = c.search(q, k=4)
            assert got["ids"][i] == one.ids()
            assert got["scores"][i] == [h.score for h in one.hits]


def test_a_jsonl_batch_and_a_filter(made):
    data, vecs, tmp = made
    (tmp / "q.jsonl").write_text("\n".join(json.dumps(v.tolist()) for v in vecs[:3]) + "\n")
    out = tmp / "a.json"
    r = run(
        data,
        "--vectors",
        str(tmp / "q.jsonl"),
        "-k",
        "5",
        "--filter",
        '{"g": 1}',
        "--out",
        str(out),
    )
    assert r.exit_code == 0, r.output
    ids = [i for row in json.loads(out.read_text())["ids"] for i in row]
    assert ids and all(int(i[1:]) % 3 == 1 for i in ids)


def test_without_out_it_prints_a_summary(made):
    data, vecs, tmp = made
    np.save(tmp / "q.npy", vecs[:2])
    r = run(data, "--vectors", str(tmp / "q.npy"))
    assert r.exit_code == 0 and "2 queries" in r.output


@pytest.mark.parametrize(
    "case",
    ["wrong_dim", "too_many", "missing", "pickle", "bad_k"],
)
def test_bad_input_is_refused_with_an_error_line_not_a_traceback(made, case):
    data, vecs, tmp = made
    path = tmp / "q.npy"
    extra: list[str] = []
    if case == "wrong_dim":
        np.save(path, np.ones((2, DIM + 1), dtype=np.float32))
    elif case == "too_many":
        np.save(path, np.ones((1001, DIM), dtype=np.float32))
    elif case == "missing":
        path = tmp / "nope.npy"
    elif case == "pickle":
        np.save(path, np.array([{"a": 1}], dtype=object), allow_pickle=True)
    else:
        np.save(path, vecs[:2])
        extra = ["-k", "0"]
    r = run(data, "--vectors", str(path), *extra)
    assert r.exit_code != 0
    assert "Traceback" not in r.output and "error" in (r.output + str(r.exception)).lower()


def test_an_existing_output_file_is_never_overwritten(made):
    data, vecs, tmp = made
    np.save(tmp / "q.npy", vecs[:2])
    out = tmp / "keep.json"
    out.write_text("precious")
    r = run(data, "--vectors", str(tmp / "q.npy"), "--out", str(out))
    assert r.exit_code != 0 and out.read_text() == "precious"
