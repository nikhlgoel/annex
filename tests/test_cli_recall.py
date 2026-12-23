"""``annex recall-report`` and ``annex recall-check``: the recall statement from the command line."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

pytest.importorskip("typer")
from typer.testing import CliRunner  # noqa: E402

from annex import Database  # noqa: E402
from annex.cli import app  # noqa: E402
from annex.config import HNSWConfig  # noqa: E402
from annex.signing import SigningKey  # noqa: E402

runner = CliRunner()
DIM = 8


@pytest.fixture
def made(tmp_path):
    data = tmp_path / "db"
    rng = np.random.default_rng(2)
    rows = rng.normal(size=(300, DIM)).astype(np.float32)
    with Database(data) as db:
        c = db.create_collection(
            "m", DIM, index="hnsw", metric="l2", hnsw=HNSWConfig(m=4, ef_construction=16, seed=1)
        )
        c.upsert_many(
            {"id": f"d{i}", "vector": rows[i], "metadata": {"g": i % 2}} for i in range(300)
        )
    q = rng.normal(size=(20, DIM)).astype(np.float32)
    np.save(tmp_path / "q.npy", q)
    return data, tmp_path


def report(data, tmp, *extra, out="r.json"):
    return runner.invoke(
        app,
        [
            "recall-report",
            "m",
            "--vectors",
            str(tmp / "q.npy"),
            "--ef",
            "8",
            "--out",
            str(tmp / out),
        ]
        + list(extra)
        + ["--data", str(data)],
    )


def check(data, tmp, *extra, rep="r.json"):
    return runner.invoke(app, ["recall-check", str(tmp / rep), *extra, "--data", str(data)])


def test_report_then_check_roundtrip_including_the_repeated_measurement(made):
    data, tmp = made
    r = report(data, tmp, "--filter", '{"g": 1}', "--seed", "4")
    assert r.exit_code == 0, r.output
    doc = json.loads((tmp / "r.json").read_text())
    assert doc["queries"]["count"] == 20 and doc["scope"]["rows"] == 150 and doc["ef"] == 8
    assert "recall" in r.output and "interval" in r.output
    c = check(data, tmp, "--vectors", str(tmp / "q.npy"), "--collection", "m")
    assert c.exit_code == 0, c.output
    assert "FAIL" not in c.output and "rerun" in c.output


def test_a_signed_report_is_checked_against_a_trusted_key(made):
    data, tmp = made
    key = SigningKey.generate()
    keyfile = tmp / "key"
    fd = os.open(keyfile, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(key._seed.hex() + "\n")
    assert report(data, tmp, "--signing-key", str(keyfile)).exit_code == 0
    assert check(data, tmp, "--trust", key.public_hex).exit_code == 0
    other = check(data, tmp, "--trust", SigningKey.generate().public_hex)
    assert other.exit_code == 1 and "FAIL signature" in other.output


def test_a_doctored_report_fails_the_check(made):
    data, tmp = made
    assert report(data, tmp).exit_code == 0
    doc = json.loads((tmp / "r.json").read_text())
    doc["recall"]["mean"] = 0.123
    (tmp / "bad.json").write_text(json.dumps(doc))
    c = check(data, tmp, rep="bad.json")
    assert c.exit_code == 1 and "FAIL summary" in c.output


@pytest.mark.parametrize(
    "args",
    [
        ["--signing-key", "nope"],  # a missing key is never created by this command
        ["-k", "0"],
        ["--level", "1.5"],
        ["--resamples", "3"],
    ],
)
def test_bad_arguments_are_one_error_line_and_write_nothing(made, args):
    data, tmp = made
    r = report(data, tmp, *args)
    assert r.exit_code != 0 and "Traceback" not in r.output
    assert not (tmp / "r.json").exists()
    assert not (tmp / "nope").exists()


def test_an_existing_output_file_is_not_overwritten(made):
    data, tmp = made
    (tmp / "r.json").write_text("keep")
    r = report(data, tmp)
    assert r.exit_code != 0 and (tmp / "r.json").read_text() == "keep"


def test_check_refuses_junk_and_a_collection_without_vectors(made):
    data, tmp = made
    (tmp / "junk.json").write_text("{not json")
    assert check(data, tmp, rep="junk.json").exit_code != 0
    assert report(data, tmp).exit_code == 0
    r = check(data, tmp, "--collection", "m")
    assert r.exit_code != 0 and "Traceback" not in r.output
