"""Collection names that Windows reserves for devices are refused everywhere (L40, T103)."""

from __future__ import annotations

import pytest

from annex import Database
from annex.errors import ConfigError


@pytest.mark.parametrize(
    "name", ["con", "CON", "Nul", "aux", "prn", "com1", "COM9", "lpt3", "com0"]
)
def test_a_windows_device_name_is_not_a_collection_name(tmp_path, name):
    db = Database(tmp_path / "db")
    with pytest.raises(ConfigError):
        db.create_collection(name, dim=4)
    db.close()


@pytest.mark.parametrize("name", ["console", "com10", "nulls", "lpt", "docs_1"])
def test_names_that_only_start_like_one_are_fine(tmp_path, name):
    db = Database(tmp_path / "db")
    db.create_collection(name, dim=4)
    db.close()
