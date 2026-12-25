"""A saved index received from someone else must not pull the reader's own files into the copy it saves again."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from annex.compat import faiss as facade_faiss
from annex.compat import hnswlib as facade_hnswlib


def _plant(saved: Path, target: Path) -> None:
    try:
        os.symlink(target, saved / "extra")
    except (OSError, NotImplementedError):
        pytest.skip("this account cannot create symbolic links")


def test_a_linked_file_in_a_saved_faiss_index_is_refused(tmp_path: Path) -> None:
    index = facade_faiss.IndexFlatL2(4)
    index.add(np.eye(4, dtype=np.float32))
    facade_faiss.write_index(index, str(tmp_path / "saved"))
    (tmp_path / "private").write_text("key material")
    _plant(tmp_path / "saved", tmp_path / "private")
    with pytest.raises(RuntimeError, match="not a regular file"):
        facade_faiss.read_index(str(tmp_path / "saved"))


def test_a_linked_directory_in_a_saved_hnswlib_index_is_refused(tmp_path: Path) -> None:
    index = facade_hnswlib.Index(space="l2", dim=4)
    index.init_index(max_elements=4)
    index.add_items(np.eye(4, dtype=np.float32))
    index.save_index(str(tmp_path / "saved"))
    (tmp_path / "home").mkdir()
    (tmp_path / "home" / "mail").write_text("private mail")
    _plant(tmp_path / "saved", tmp_path / "home")
    loaded = facade_hnswlib.Index(space="l2", dim=4)
    with pytest.raises(RuntimeError, match="not a regular file"):
        loaded.load_index(str(tmp_path / "saved"))
