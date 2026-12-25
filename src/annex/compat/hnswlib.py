"""The ``hnswlib.Index`` API on an ANNEX collection.

Covered: ``Index(space, dim)``, ``init_index``, ``add_items``, ``knn_query``, ``set_ef`` / ``ef``,
``get_current_count``, ``get_max_elements``, ``element_count``, ``get_ids_list``, ``get_items``, ``mark_deleted``,
``resize_index``, ``save_index``, ``load_index``; ``filter`` in ``knn_query`` (a callable on the label, as in hnswlib
0.8). ``unmark_deleted`` raises ``NotImplementedError``: a deleted label is gone, and is added again instead.

Conventions kept: labels are non-negative integers; ``knn_query`` returns ``(labels, distances)`` as arrays of shape
``(n_queries, k)``; ``l2`` distances are squared, ``cosine`` is ``1 - cosine similarity``, ``ip`` is ``1 - inner
product``; asking for more neighbours than exist raises ``RuntimeError``.

``num_threads`` of ``knn_query`` is the number of kernel threads of the batch (-1 or 0: every core); elsewhere it is
accepted and ignored.

An index may be written from several threads: a call that lists or adds labels takes the collection's lock, so two
``add_items`` without ids cannot hand out the same labels and a listing is of one moment.

Not covered (raise ``NotImplementedError``):
``replace_deleted`` and ``allow_replace_deleted``, ``get_ef_construction`` and ``get_M`` beyond the values given to
``init_index``, and loading an index file written by the real hnswlib (use ``annex.migrate.import_hnswlib``).
"""

from __future__ import annotations

import contextlib
import shutil
import tempfile
import weakref
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from ..config import HNSWConfig
from ..db import Database
from ..errors import AnnexError
from ..types import Metric
from ..util.fsmode import check_plain_tree

MARKER = "ANNEX-HNSWLIB-FACADE"
_SPACES = {"l2": Metric.L2, "ip": Metric.DOT, "cosine": Metric.COSINE}


def _drop(directory: str, db: Database | None) -> None:
    if db is not None:
        with contextlib.suppress(Exception):  # a finalizer has nobody to report to
            db.close()
    shutil.rmtree(directory, ignore_errors=True)


def _labels(ids) -> list[int]:
    """hnswlib labels are non-negative integers below 2**64; anything else is an error, not a silent conversion."""
    arr = np.asarray(ids)
    if arr.dtype.kind not in "iu" and not (
        arr.dtype == object
        and all(isinstance(i, int) and not isinstance(i, bool) for i in arr.ravel())
    ):
        raise ValueError("labels must be integers")
    out = [int(i) for i in arr.ravel()]
    if any(i < 0 or i >= 2**64 for i in out):
        raise ValueError("labels must be non-negative integers below 2**64")
    return out


class Index:
    def __init__(self, space: str, dim: int) -> None:
        if space not in _SPACES:
            raise ValueError(f"space must be one of {sorted(_SPACES)}, got {space!r}")
        self.space, self.dim = space, int(dim)
        self._metric = _SPACES[space]
        self._db: Database | None = None
        self._dir: str | None = None
        self._max = 0
        self._m, self._efc, self._ef = 16, 200, 10  # hnswlib's defaults
        self._deleted: set[int] = set()
        self._finalizer: weakref.finalize | None = None

    # ------------------------------------------------------------------ set-up
    def init_index(
        self,
        max_elements: int,
        M: int = 16,  # noqa: N803 - the library's own name
        ef_construction: int = 200,
        random_seed: int = 100,
        allow_replace_deleted: bool = False,
    ) -> None:
        if allow_replace_deleted:
            raise NotImplementedError("allow_replace_deleted is not supported")
        self._m, self._efc, self._max = int(M), int(ef_construction), int(max_elements)
        self._open_new(seed=int(random_seed))

    def _open_new(self, seed: int = 100) -> None:
        self._dir = tempfile.mkdtemp(prefix="annex-hnswlib-")
        self._db = Database(self._dir)
        cfg = HNSWConfig(
            m=self._m, ef_construction=max(self._efc, self._m), ef_search=self._ef, seed=seed
        )
        self._coll = self._db.create_collection(
            "index", self.dim, metric=self._metric, index="hnsw", hnsw=cfg, enable_text_index=False
        )
        self._finalizer = weakref.finalize(self, _drop, self._dir, self._db)

    @property
    def collection(self):
        """The ANNEX collection behind this index."""
        self._need()
        return self._coll

    def _need(self) -> None:
        if self._db is None:
            raise RuntimeError("the index is not initialised: call init_index or load_index")

    # ------------------------------------------------------------------ data
    def add_items(
        self,
        data,
        ids: Sequence[int] | None = None,
        num_threads: int = -1,
        replace_deleted: bool = False,
    ) -> None:
        self._need()
        if replace_deleted:
            raise NotImplementedError("replace_deleted is not supported")
        x = np.atleast_2d(np.asarray(data, dtype=np.float32))
        if x.shape[1] != self.dim:
            raise ValueError(f"data has dimension {x.shape[1]}, the index has {self.dim}")
        # the labels handed out and the limit checked must still hold at the write
        with self._coll.write_lock:
            n0 = self.get_current_count()
            labels = list(range(n0, n0 + len(x))) if ids is None else _labels(ids)
            if len(labels) != len(x):
                raise ValueError("ids and data have different lengths")
            fresh = sum(1 for lb in set(labels) if str(lb) not in self._coll)
            if n0 + fresh > self._max:
                raise RuntimeError("The number of elements exceeds the specified limit")
            self._deleted.difference_update(
                labels
            )  # adding a deleted label brings it back, as in hnswlib
            self._coll.upsert_many(
                {"id": str(lb), "vector": x[i], "metadata": {"label": lb}}
                for i, lb in enumerate(labels)
            )

    def get_ids_list(self) -> list[int]:
        self._need()
        return sorted(int(i) for i in self._labels())

    def _labels(self) -> list[int]:
        with self._coll.write_lock:  # a writer resizes the table being walked
            return [int(d) for d in self._coll._current]  # noqa: SLF001 - the live ids, as strings of integers

    def get_current_count(self) -> int:
        self._need()
        with self._coll.write_lock:  # a delete moves a label from one of the two to the other
            # hnswlib counts a deleted element until it is replaced
            return len(self._coll) + len(self._deleted)

    def get_max_elements(self) -> int:
        return self._max

    @property
    def element_count(self) -> int:
        return self.get_current_count()

    @property
    def max_elements(self) -> int:
        return self._max

    @property
    def ef(self) -> int:
        return self._ef

    def set_ef(self, ef: int) -> None:
        self._ef = int(ef)

    def resize_index(self, new_size: int) -> None:
        if new_size < self.get_current_count():
            raise RuntimeError(
                "Cannot resize, max element is less than the current number of elements"
            )
        self._max = int(new_size)

    def get_items(self, ids: Sequence[int] | None = None, return_type: str = "numpy"):
        self._need()
        out = []
        with self._coll.write_lock:  # a label listed here is still there when it is read
            want = self.get_ids_list() if ids is None else [int(i) for i in ids]
            for lb in want:
                hit = self._coll.get(str(lb), include_vector=True)
                if hit is None:
                    raise RuntimeError("Label not found")
                out.append(np.asarray(hit.vector, dtype=np.float32))
        arr = np.stack(out) if out else np.empty((0, self.dim), dtype=np.float32)
        return arr if return_type == "numpy" else arr.tolist()

    def mark_deleted(self, label: int) -> None:
        self._need()
        with self._coll.write_lock:
            if not self._coll.delete(str(int(label))):
                raise RuntimeError("Label not found")
            self._deleted.add(int(label))

    def unmark_deleted(self, label: int) -> None:
        raise NotImplementedError(
            "unmark_deleted is not supported: a deleted label is gone; add it again"
        )

    # ------------------------------------------------------------------ query
    def knn_query(
        self, data, k: int = 1, num_threads: int = -1, filter: Callable[[int], bool] | None = None
    ):  # noqa: A002
        self._need()
        x = np.atleast_2d(np.asarray(data, dtype=np.float32))
        labels = np.zeros((len(x), k), dtype=np.uint64)
        dists = np.zeros((len(x), k), dtype=np.float32)
        ef = max(self._ef, k)
        if filter is None:
            batch = self._coll.search_many(x, k=k, ef=ef, threads=max(int(num_threads), 0))
        else:
            # the predicate is evaluated once on every live label (it does not depend on the query), then the search is
            # restricted to the ones it allows, so a selective filter finds its k answers instead of searching a wider
            # list and hoping
            allowed = [int(lb) for lb in self._labels() if filter(int(lb))]
            if not allowed:
                if len(x):
                    raise RuntimeError(
                        "Cannot return the results in a contiguous 2D array. Probably ef or M is too small"
                    )
                return labels, dists
            batch = self._coll.search_many(x, k=k, ef=ef, filter={"label": {"$in": allowed}})
        for i, (ids, scores) in enumerate(zip(batch.ids, batch.scores, strict=True)):
            if len(ids) < k:
                raise RuntimeError(
                    "Cannot return the results in a contiguous 2D array. Probably ef or M is too small"
                )
            for j, (doc_id, score) in enumerate(zip(ids, scores, strict=True)):
                labels[i, j] = int(doc_id)
                dists[i, j] = self._distance(score)
        return labels, dists

    def _distance(self, score: float) -> float:
        if self._metric is Metric.L2:
            return -score
        return 1.0 - score  # cosine: 1 - similarity; ip: 1 - inner product

    # ------------------------------------------------------------------ persistence
    def save_index(self, path_to_index: str) -> None:
        self._need()
        self._coll.flush()
        target = Path(path_to_index)
        if target.exists():
            if not (target / MARKER).exists():
                raise FileExistsError(
                    f"{target} exists and is not an ANNEX-saved index: refusing to replace it"
                )
            shutil.rmtree(target)
        shutil.copytree(self._dir, target, ignore=shutil.ignore_patterns("annex.lock"))  # type: ignore[arg-type]
        (target / MARKER).write_text(f"{self.space} {self.dim}\n")

    def load_index(
        self, path_to_index: str, max_elements: int = 0, allow_replace_deleted: bool = False
    ) -> None:
        if allow_replace_deleted:
            raise NotImplementedError("allow_replace_deleted is not supported")
        src = Path(path_to_index)
        marker = src / MARKER
        if not marker.exists():
            raise RuntimeError(
                "not an ANNEX-saved index (an index file from the real hnswlib is read with annex.migrate.import_hnswlib)"
            )
        check_plain_tree(src)
        fields = marker.read_text(errors="replace").split()
        if len(fields) != 2 or fields[0] not in _SPACES or not fields[1].isdigit():
            raise RuntimeError(f"{marker} is damaged: expected 'space dimension'")
        space, dim = fields[0], int(fields[1])
        if space != self.space or dim != self.dim:
            raise RuntimeError(
                f"the saved index is space={space!r}, dim={dim}; this Index is space={self.space!r}, dim={self.dim}"
            )
        workdir = tempfile.mkdtemp(prefix="annex-hnswlib-")
        db: Database | None = None
        try:
            shutil.copytree(
                src, workdir, dirs_exist_ok=True, ignore=shutil.ignore_patterns("annex.lock")
            )
            db = Database(workdir)
            coll = db.open_collection("index")
            # the marker is a copy of what the collection says: when they differ, one of the two was changed by hand
            if coll.config.dim != dim or coll.metric is not _SPACES[space]:
                raise RuntimeError(
                    f"{src} is damaged: its marker says space={space!r}, dim={dim}; the collection holds "
                    f"dimension {coll.config.dim}, metric {coll.metric.value}"
                )
        except BaseException as exc:
            _drop(workdir, db)
            if isinstance(exc, (AnnexError, OSError)):
                raise RuntimeError(f"{src} is not a readable ANNEX-saved index: {exc}") from exc
            raise
        self._dir, self._db, self._coll = workdir, db, coll
        self._m = coll.config.hnsw.m
        self._efc = coll.config.hnsw.ef_construction
        self._max = max(int(max_elements), len(coll))
        self._deleted = set()  # what was deleted before the save is not in the saved collection
        self._finalizer = weakref.finalize(self, _drop, workdir, db)
