from __future__ import annotations

import numpy as np
import pytest

from annex import Database
from annex.util.math import l2_normalize


@pytest.fixture(autouse=True)
def graph_key_of_the_test(tmp_path_factory, monkeypatch):
    """Tests leave the user's own key for saved graphs alone."""
    monkeypatch.setenv("ANNEX_GRAPH_KEY", str(tmp_path_factory.getbasetemp() / "graph.key"))


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(1234)


@pytest.fixture
def db(tmp_path):
    database = Database(tmp_path / "db")
    yield database
    database.close()


@pytest.fixture
def vectors(rng):
    return l2_normalize(rng.normal(size=(500, 32)).astype("float32"))


@pytest.fixture
def collection(db):
    return db.create_collection("docs", dim=32)
