"""The FAISS index API (``IndexFlatL2``, ``IndexFlatIP``, ``IndexHNSWFlat``) on an ANNEX collection.

Covered: ``add``, ``search``, ``ntotal``, ``d``, ``reconstruct``, ``reconstruct_n``, ``is_trained`` and, for
``IndexHNSWFlat``, ``hnsw.efSearch`` / ``hnsw.efConstruction``; ``write_index`` and ``read_index`` for these classes (an
ANNEX-saved directory).

Conventions kept: vectors are numbered ``0, 1, 2, ...`` in the order added; ``search`` returns ``(D, I)`` of shape
``(n_queries, k)``; ``IndexFlatL2`` and ``IndexHNSWFlat`` with ``METRIC_L2`` give squared L2 distances (smallest first),
``IndexFlatIP`` and ``METRIC_INNER_PRODUCT`` give inner products (largest first); when fewer than ``k`` vectors exist
the rest is ``-1`` with distance ``inf`` (``-inf`` for inner product), as in FAISS.

Not covered (raise ``NotImplementedError``): ``add_with_ids``, ``remove_ids``, ``range_search``, ``train``-based indexes
(IVF, PQ), and reading an index file written by the real FAISS (use ``annex.migrate.import_faiss``).
"""

from __future__ import annotations

import contextlib
import shutil
import tempfile
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..config import HNSWConfig
from ..db import Database
from ..errors import AnnexError
from ..types import Metric
from ..util.fsmode import check_plain_tree

METRIC_INNER_PRODUCT = 0
METRIC_L2 = 1


def _drop(directory: str, db: Database | None) -> None:
    if db is not None:
        with contextlib.suppress(Exception):  # a finalizer has nobody to report to
            db.close()
    shutil.rmtree(directory, ignore_errors=True)


class _Index:
    _kind = "flat"

    def __init__(self, d: int, metric: int, hnsw: HNSWConfig | None = None) -> None:
        self.d = int(d)
        self.metric_type = metric
        self._metric = Metric.DOT if metric == METRIC_INNER_PRODUCT else Metric.L2
        self._dir = tempfile.mkdtemp(prefix="annex-faiss-")
        self._db = Database(self._dir)
        if hnsw is not None:
            self.collection = self._db.create_collection(
                "index",
                self.d,
                metric=self._metric,
                index=self._kind,
                enable_text_index=False,
                hnsw=hnsw,
            )
        else:
            self.collection = self._db.create_collection(
                "index", self.d, metric=self._metric, index=self._kind, enable_text_index=False
            )
        self._n = 0
        self._finalizer = weakref.finalize(self, _drop, self._dir, self._db)

    # ------------------------------------------------------------------ data
    @property
    def ntotal(self) -> int:
        return self._n

    @property
    def is_trained(self) -> bool:
        return True

    def train(self, x) -> None:  # nothing to train, as in FAISS's flat and HNSW indexes
        return None

    def add(self, x) -> None:
        x = np.atleast_2d(np.asarray(x, dtype=np.float32))
        if x.shape[1] != self.d:
            raise ValueError(f"vectors have dimension {x.shape[1]}, the index has {self.d}")
        # two adds must not number their vectors from the same place
        with self.collection.write_lock:
            self.collection.upsert_many(
                {"id": str(self._n + i), "vector": x[i]} for i in range(len(x))
            )
            self._n += len(x)

    def add_with_ids(self, x, ids) -> None:
        raise NotImplementedError("add_with_ids is not supported: ids are the order of adding")

    def remove_ids(self, sel) -> int:
        raise NotImplementedError("remove_ids is not supported by this index type")

    def range_search(self, x, thresh):
        raise NotImplementedError("range_search is not supported")

    def reconstruct(self, key: int) -> np.ndarray:
        hit = self.collection.get(str(int(key)), include_vector=True)
        if hit is None:
            raise RuntimeError(f"key {key} out of range")
        return np.asarray(hit.vector, dtype=np.float32)

    def reconstruct_n(self, i0: int, ni: int) -> np.ndarray:
        return (
            np.stack([self.reconstruct(i) for i in range(i0, i0 + ni)])
            if ni
            else np.empty((0, self.d), np.float32)
        )

    # ------------------------------------------------------------------ query
    def _ef(self) -> int | None:
        return None

    def search(self, x, k: int):
        x = np.atleast_2d(np.asarray(x, dtype=np.float32))
        big = np.inf if self._metric is Metric.L2 else -np.inf
        D = np.full((len(x), k), big, dtype=np.float32)
        I = np.full((len(x), k), -1, dtype=np.int64)  # noqa: E741 - FAISS's names
        if self._n == 0 or not len(x):
            return D, I
        batch = self.collection.search_many(x, k=k, ef=self._ef())
        for i, (ids, scores) in enumerate(zip(batch.ids, batch.scores, strict=True)):
            for j, (doc_id, score) in enumerate(zip(ids, scores, strict=True)):
                I[i, j] = int(doc_id)
                D[i, j] = -score if self._metric is Metric.L2 else score
        return D, I


class IndexFlatL2(_Index):
    def __init__(self, d: int) -> None:
        super().__init__(d, METRIC_L2)


class IndexFlatIP(_Index):
    def __init__(self, d: int) -> None:
        super().__init__(d, METRIC_INNER_PRODUCT)


class IndexHNSWFlat(_Index):
    _kind = "hnsw"

    def __init__(self, d: int, M: int = 32, metric: int = METRIC_L2) -> None:  # noqa: N803
        super().__init__(
            d, metric, HNSWConfig(m=int(M), ef_construction=max(40, int(M)), ef_search=16)
        )
        # FAISS's defaults: efConstruction 40, efSearch 16; the attributes are read at the next add or search
        self.hnsw = SimpleNamespace(efSearch=16, efConstruction=40)

    def _ef(self) -> int | None:
        return int(self.hnsw.efSearch)


def write_index(index: _Index, fname: str) -> None:
    index.collection.flush()
    target = Path(fname)
    if target.exists():
        if not (target / "FAISS-FACADE").exists():
            raise FileExistsError(
                f"{target} exists and is not an ANNEX-saved index: refusing to replace it"
            )
        shutil.rmtree(target)
    shutil.copytree(index._dir, target, ignore=shutil.ignore_patterns("annex.lock"))  # noqa: SLF001
    (target / "FAISS-FACADE").write_text(
        f"{type(index).__name__} {index.d} {index.metric_type} {index._n}\n"
    )  # noqa: SLF001


_CLASSES = {"IndexFlatL2": IndexFlatL2, "IndexFlatIP": IndexFlatIP, "IndexHNSWFlat": IndexHNSWFlat}


def _read_marker(marker: Path) -> tuple[str, int, int, int]:
    """The class, dimension, metric and count a saved index says it holds; anything else is a damaged file."""
    fields = marker.read_text(errors="replace").split()
    if len(fields) != 4 or fields[0] not in _CLASSES or not all(f.isdigit() for f in fields[1:]):
        raise RuntimeError(f"{marker} is damaged: expected 'IndexClass dimension metric count'")
    return fields[0], int(fields[1]), int(fields[2]), int(fields[3])


def read_index(fname: str) -> _Index:
    src = Path(fname)
    marker = src / "FAISS-FACADE"
    if not marker.exists():
        raise RuntimeError(
            "not an ANNEX-saved index (an index file from the real FAISS is read with annex.migrate.import_faiss)"
        )
    check_plain_tree(src)
    name, d, metric, n = _read_marker(marker)
    workdir = tempfile.mkdtemp(prefix="annex-faiss-")
    db: Database | None = None
    try:
        shutil.copytree(
            src, workdir, dirs_exist_ok=True, ignore=shutil.ignore_patterns("annex.lock")
        )
        db = Database(workdir)
        coll = db.open_collection("index")
        want = Metric.L2 if name == "IndexFlatL2" else Metric.DOT
        if name == "IndexHNSWFlat":
            want = Metric.DOT if metric == METRIC_INNER_PRODUCT else Metric.L2
        # the marker is a copy of what the collection says: when they differ, one of the two was changed by hand
        if (coll.config.dim, coll.metric, len(coll)) != (d, want, n):
            raise RuntimeError(
                f"{src} is damaged: its marker says dimension {d}, metric {want.value}, {n} vectors; "
                f"the collection holds dimension {coll.config.dim}, metric {coll.metric.value}, {len(coll)} vectors"
            )
    except BaseException as exc:
        _drop(workdir, db)
        if isinstance(exc, (AnnexError, OSError)):
            raise RuntimeError(f"{src} is not a readable ANNEX-saved index: {exc}") from exc
        raise
    cls = _CLASSES[name]
    idx = cls(d) if name != "IndexHNSWFlat" else IndexHNSWFlat(d, metric=metric)
    idx._finalizer()  # noqa: SLF001 - closes the empty database the constructor made and removes its directory
    idx._dir, idx._db, idx.collection, idx._n = workdir, db, coll, n  # noqa: SLF001
    idx._finalizer = weakref.finalize(idx, _drop, workdir, db)  # noqa: SLF001
    return idx
