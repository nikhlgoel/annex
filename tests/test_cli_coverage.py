"""``annex coverage``: the graph-reaches-every-row check from the command line."""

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
    rng = np.random.default_rng(3)
    with Database(data) as db:
        c = db.create_collection("m", DIM, index="hnsw", metric="l2")
        c.upsert_many(
            {"id": f"d{i}", "vector": rng.normal(size=DIM).astype(np.float32)} for i in range(60)
        )
    return data, tmp_path


def test_a_healthy_collection_reports_covered_and_writes_the_result(made):
    data, tmp = made
    r = runner.invoke(app, ["coverage", "m", "--out", str(tmp / "c.json"), "--data", str(data)])
    assert r.exit_code == 0, r.output
    assert "60 rows" in r.output and "covered" in r.output
    doc = json.loads((tmp / "c.json").read_text())
    assert doc["ok"] and doc["rows"] == doc["reachable"] == 60


def test_an_existing_output_file_is_refused_and_a_missing_collection_is_one_line(made):
    data, tmp = made
    (tmp / "c.json").write_text("keep")
    r = runner.invoke(app, ["coverage", "m", "--out", str(tmp / "c.json"), "--data", str(data)])
    assert r.exit_code != 0 and (tmp / "c.json").read_text() == "keep"
    r = runner.invoke(app, ["coverage", "nope", "--data", str(data)])
    assert r.exit_code != 0 and "Traceback" not in r.output
