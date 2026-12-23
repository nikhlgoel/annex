"""The metadata a hit carries is a copy: changing it never changes what is stored (R55: replaces ``copy.deepcopy``).

A behaviour pin, not a fix: the old code passed these too.  They exist because the copy is now hand-written.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest

from annex import Database
from annex.db import _copy_json

NESTED = {
    "s": "x",
    "i": 3,
    "f": 1.5,
    "b": True,
    "n": None,
    "list": [1, [2, {"deep": [3]}], "z"],
    "obj": {"a": {"b": {"c": [1, 2]}}},
}


def test_the_copy_equals_a_deep_copy_and_shares_no_container():
    out = _copy_json(NESTED)
    assert out == copy.deepcopy(NESTED)
    assert out is not NESTED and out["list"] is not NESTED["list"]
    assert (
        out["list"][1] is not NESTED["list"][1]
        and out["obj"]["a"]["b"] is not NESTED["obj"]["a"]["b"]
    )
    assert type(out["b"]) is bool and out["n"] is None  # a bool stays a bool, not 1


@pytest.mark.parametrize("value", [(1, 2), {1, 2}, b"ab", bytearray(b"ab"), np.float32(1.0)])
def test_a_value_that_is_not_json_still_gets_an_independent_copy(value):
    assert _copy_json(value) == copy.deepcopy(value)


def test_changing_a_returned_hit_does_not_change_the_stored_metadata(tmp_path):
    db = Database(tmp_path / "db")
    c = db.create_collection("c", dim=4, metric="l2", index="flat")
    c.upsert("a", np.array([1, 0, 0, 0], dtype=np.float32), copy.deepcopy(NESTED))
    for hit in (c.get("a"), c.search(np.array([1, 0, 0, 0], dtype=np.float32), k=1).hits[0]):
        hit.metadata["list"][1][1]["deep"].append(99)
        hit.metadata["obj"]["a"]["b"]["c"].clear()
        hit.metadata["s"] = "changed"
    again = c.get("a")
    assert again.metadata == NESTED
    db.close()
