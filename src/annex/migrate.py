"""Bring data from other systems into ANNEX in one call.

Each importer creates (or extends) a collection, loads the vectors in batches inside ANNEX's own atomic batches, keeps the
ids and metadata it can find, and returns an :class:`ImportReport` that says what was read and what was not, so nothing is
dropped silently.

* :func:`import_arrays` : NumPy vectors with optional ids, metadata and texts (every other importer ends here).
* :func:`import_jsonl`  : one JSON object per line, ``{"id", "vector"|"embedding", "metadata"|"payload", "text"|"document"}``;
  the field names of ANNEX, Chroma, Qdrant and pgvector exports are accepted. The file is streamed, never held whole.
* :func:`import_npy`    : a ``.npy`` file of vectors (``.npz`` with ``vectors`` / ``ids`` also works).
* :func:`import_faiss`  : a FAISS index file (flat, HNSW and IVF indexes; needs the ``faiss`` package to read it).
* :func:`import_hnswlib`: an hnswlib index file (needs the ``hnswlib`` package to read it).

The metric is a property of the source and is not guessed: pass ``metric=`` (``"l2"``, ``"cosine"``, ``"dot"``).

Each importer takes ``atomic`` and ``on_duplicate``.

What a failed or killed import leaves behind depends on ``atomic``:

* ``atomic=True``: nothing, or the whole import. This is the default when the import creates the collection: it is built
  aside, inside the database directory, and takes its name in one rename when everything is in it; until then nothing
  lists or opens it, and what a killed process left there is shredded when the database is next opened. Into an existing
  collection, ``atomic=True`` writes every row as one transaction, so the source is held in memory until then.
* ``atomic=False``: the default into an existing collection. Rows are written in batches of :data:`BATCH`, each batch one
  atomic ``upsert_many``, so the collection holds a *prefix of whole batches* of the source, in source order, never half
  of a batch. Running the same import again completes it: a row is written under its id, so a row that is already there
  is replaced by the same data, not duplicated.

A source with no valid row creates no collection. An id the source gives twice is settled by ``on_duplicate``:
``"last"`` (the default, as two upserts would do), ``"first"``, or ``"error"``; each row left out is named in the
report. This is about ids within one source: a document already in the collection is replaced, as by any upsert.
"""

from __future__ import annotations

import json
import os
import pickle
import stat
import struct
import zipfile
import zlib
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .db import Collection, Database, _check_record
from .errors import ConfigError, NotFoundError, SchemaError
from .types import IndexKind, Metric
from .util.math import check_normalizable

BATCH = 2000
MAX_LINE = 16 * 1024 * 1024  # a JSONL line longer than this is skipped, and never held in memory
_BOM = b"\xef\xbb\xbf"  # Excel and many Windows tools put this at the start of a UTF-8 file
ON_DUPLICATE = ("last", "first", "error")


@dataclass
class ImportReport:
    collection: str
    read: int = 0
    written: int = 0
    skipped: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        extra = f"; skipped {len(self.skipped)}" if self.skipped else ""
        return f"imported {self.written} of {self.read} into {self.collection!r}{extra}"


def _doc_id(raw: Any) -> str | None:
    """The stored id for a source id: a string, or a number written as the source wrote it. ``None`` for anything else
    (a list, a dict, a bool): ``str()`` of those is a Python repr nobody asked for."""
    if isinstance(raw, str):
        return str(raw)
    if isinstance(raw, bool | np.bool_) or not isinstance(
        raw, int | float | np.integer | np.floating
    ):
        return None
    return str(raw)


class _Loader:
    """Checks rows one at a time, names each one it cannot take, and writes the rest.

    Nothing is made before the first row that can be stored: a source with no usable row leaves nothing behind, and a
    refusal that comes from the source (a wrong dimension, a wrong metric) is raised before anything is written. Used as
    a context manager: leaving it without :meth:`finish` drops whatever was built aside.
    """

    def __init__(
        self,
        db: Database,
        name: str,
        metric: Metric | str,
        index: IndexKind | str,
        *,
        atomic: bool | None = None,
        on_duplicate: str = "last",
    ) -> None:
        self.db, self.name = db, name
        try:  # a misspelt metric or index kind is the caller's mistake, said before any work is done
            self.metric = Metric(metric)
            self.index = IndexKind(index)
        except ValueError as exc:
            raise ConfigError(
                f"{exc}; metrics: {[m.value for m in Metric]}, index kinds: {[k.value for k in IndexKind]}"
            ) from exc
        if on_duplicate not in ON_DUPLICATE:
            raise ConfigError(f"on_duplicate must be one of {ON_DUPLICATE}, got {on_duplicate!r}")
        self.on_duplicate = on_duplicate
        self.rep = ImportReport(name)
        self.seen: dict[str, str] = {}  # id -> the row of the source it was last taken from
        self.batch: dict[str, dict] = {}
        self.dim: int | None = None
        self.coll: Collection | None = None
        self.staged: Collection | None = None  # the collection being built aside, if any
        try:
            self.coll = db.open_collection(name)
        except NotFoundError:
            pass
        else:
            self._check_existing(self.coll)
            self.dim = self.coll.config.dim
        if atomic is None:  # a new collection, or a source that is to be refused as a whole
            atomic = self.coll is None or on_duplicate == "error"
        self.atomic = bool(atomic)
        # an existing collection is changed atomically only by one write, so nothing is written until the end
        self.one_write = self.atomic and self.coll is not None

    def __enter__(self) -> _Loader:
        return self

    def __exit__(self, *exc) -> None:
        if self.staged is not None:  # nothing to do once it has been put in place
            self.db._discard_staged(self.staged)  # noqa: SLF001

    def _check_existing(self, coll: Collection) -> None:
        if coll.metric is not self.metric:
            # an existing collection keeps its metric: loading vectors made for another one would give wrong answers silently
            raise ValueError(
                f"collection {self.name!r} already exists with metric {coll.metric.value!r}, not {self.metric.value!r}"
            )

    def set_dim(self, dim: int) -> None:
        """Fix the size of the vectors of this source; an existing collection must already have it."""
        if self.dim is not None and self.dim != dim:
            raise ValueError(
                f"collection {self.name!r} has dimension {self.dim}, the vectors have {dim}"
            )
        self.dim = dim

    def add(self, raw_id: Any, vec: np.ndarray, meta: Any, text: Any, where: str) -> None:
        rep = self.rep
        if raw_id is None:
            rep.skipped.append(f"{where}: null id")
            return
        doc_id = _doc_id(raw_id)
        if doc_id is None:
            rep.skipped.append(
                f"{where}: an id must be a string or a number, not {type(raw_id).__name__}"
            )
            return
        first = self.seen.get(doc_id)
        if first is not None:
            if self.on_duplicate == "error":
                raise ValueError(f"{where}: duplicate id {doc_id!r}, already given by {first}")
            if self.on_duplicate == "first":
                rep.skipped.append(f"{where}: duplicate id {doc_id!r}; {first} is kept")
                return
        if not np.isfinite(vec).all():
            rep.skipped.append(f"{where} ({doc_id!r}): the vector holds NaN or infinity")
            return
        if self.metric.normalizes:
            if not vec.any():
                rep.skipped.append(f"{where} ({doc_id!r}): a zero vector has no direction (cosine)")
                return
            try:  # the write refuses a vector too short or too long to scale to unit length, and with it the whole batch
                check_normalizable(vec)
            except SchemaError as exc:
                rep.skipped.append(f"{where} ({doc_id!r}): {exc}")
                return
        if meta is not None and not isinstance(meta, dict):
            rep.skipped.append(f"{where} ({doc_id!r}): metadata is not an object")
            return
        if text is not None and not isinstance(text, str):
            rep.skipped.append(f"{where} ({doc_id!r}): the text is not a string")
            return
        rec: dict[str, Any] = {"id": doc_id, "vector": vec}
        if meta:
            rec["metadata"] = _clean(meta, rep, where)
        if text:
            rec["text"] = text
        try:  # one bad row must not reject the batch it sits in: check it alone, name it, go on
            _check_record(doc_id, rec.get("metadata", {}), rec.get("text"))
        except SchemaError as exc:
            rep.skipped.append(f"{where}: {exc}")
            return
        if first is not None:  # "last": the row that can be stored replaces the one before it
            rep.skipped.append(f"{first}: duplicate id {doc_id!r}; replaced by {where}")
            self.batch.pop(doc_id, None)  # written where the later row stands, as two upserts would
        self.seen[doc_id] = where
        self.batch[doc_id] = rec
        if len(self.batch) >= BATCH and not self.one_write:
            self.flush()

    def flush(self) -> None:
        if not self.batch:
            return
        if self.coll is None:
            assert self.dim is not None
            if self.atomic:
                self.coll = self.staged = self.db._stage_collection(  # noqa: SLF001
                    self.name, self.dim, metric=self.metric, index=self.index
                )
            else:
                # create_collection hands back one that someone made a moment ago; it is then checked like any other
                self.coll = self.db.create_collection(
                    self.name, self.dim, metric=self.metric, index=self.index
                )
                self._check_existing(self.coll)
                self.set_dim(self.coll.config.dim)
        self.coll.upsert_many(list(self.batch.values()))
        self.batch = {}

    def finish(self) -> ImportReport:
        self.flush()
        if self.staged is not None:
            self._publish(self.staged)
        elif self.coll is not None:
            self.coll.flush()
        if self.coll is None:
            self.rep.notes.append("no row could be imported, so no collection was created")
        self.rep.written = len(self.seen)
        return self.rep

    def _publish(self, staged: Collection) -> None:
        if self.db._publish_staged(staged):  # noqa: SLF001
            return
        # someone made a collection of this name while the source was being read: the rows go into it, in one write
        target = self.db.open_collection(self.name)
        self._check_existing(target)
        if target.config.dim != self.dim:
            raise ValueError(
                f"collection {self.name!r} has dimension {target.config.dim}, the vectors have {self.dim}"
            )
        rows = sorted(staged._store.iter_live(), key=lambda r: r.seq)  # noqa: SLF001
        target.upsert_many(
            {"id": r.id, "vector": r.vector, "metadata": r.metadata, "text": r.text} for r in rows
        )
        target.flush()
        self.rep.notes.append(
            f"collection {self.name!r} was created by someone else during the import; the rows were added to it"
        )


def _clean(meta: dict, rep: ImportReport, where: str) -> dict:
    """Metadata as ANNEX stores it: scalar values, lists of scalars; reserved ``_`` fields are renamed, not trusted."""
    out: dict[str, Any] = {}
    for k, v in meta.items():
        key = str(k)
        if key.startswith("_"):
            renamed = "imported" + key
            while (
                renamed in meta or renamed in out
            ):  # never overwrite a field the source really has
                renamed += "_"
            rep.notes.append(
                f"{where}: field {k!r} starts with an underscore, stored as {renamed!r}"
            )
            key = renamed
        out[key] = v
    return out


def _as_float32(vectors) -> np.ndarray:
    try:
        with np.errstate(
            over="ignore"
        ):  # a value beyond float32 becomes infinity, and its row is named and skipped
            return np.asarray(vectors, dtype=np.float32)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"the vectors must be numbers in equal-length rows: {exc}") from exc


def _per_row(label: str, seq: Iterable[Any] | None, n: int) -> list[Any] | None:
    if seq is None:
        return None
    rows = list(seq)
    if len(rows) != n:
        raise ValueError(f"{label} and vectors have different lengths")
    return rows


def import_arrays(
    db: Database,
    name: str,
    vectors,
    *,
    ids: Sequence[Any] | None = None,
    metadata: Sequence[dict | None] | None = None,
    texts: Sequence[str | None] | None = None,
    metric: str = "cosine",
    index: str = "hnsw",
    atomic: bool | None = None,
    on_duplicate: str = "last",
) -> ImportReport:
    x = _as_float32(vectors)
    if x.ndim != 2:
        raise ValueError(f"the vectors must be a 2-D array (rows of equal length), got {x.ndim}-D")
    n = len(x)
    if n == 0 or x.shape[1] == 0:
        raise ValueError("the source holds no vectors")
    # every length is checked before the first write: a short list found at row 5000 would leave 4000 rows behind
    id_list = _per_row("ids", ids, n)
    meta_list = _per_row("metadata", metadata, n)
    text_list = _per_row("texts", texts, n)
    with _Loader(db, name, metric, index, atomic=atomic, on_duplicate=on_duplicate) as loader:
        loader.set_dim(x.shape[1])
        loader.rep.read = n
        for i in range(n):
            loader.add(
                id_list[i] if id_list is not None else i,
                x[i],
                meta_list[i] if meta_list is not None else None,
                text_list[i] if text_list is not None else None,
                f"row {i}",
            )
        return loader.finish()


def _lines(fh: Any, size: int | None) -> Iterator[tuple[bytes, bool]]:
    """``(line, too_long)`` for each line of the first ``size`` bytes of ``fh`` (of all of it when ``size`` is None).

    A line longer than :data:`MAX_LINE` comes cut at that length, the rest of it read and dropped.
    """
    left = size

    def read(limit: int) -> bytes:
        nonlocal left
        if left is not None:
            limit = min(limit, left)
        chunk = fh.readline(limit) if limit else b""
        if left is not None:
            left -= len(chunk)
        return chunk

    while raw := read(MAX_LINE + 1):
        too_long = len(raw) > MAX_LINE and not raw.endswith(b"\n")
        if too_long:
            while (rest := read(MAX_LINE)) and not rest.endswith(b"\n"):
                pass  # drop the rest of the line without keeping it
        yield raw, too_long


def import_jsonl(
    db: Database,
    name: str,
    path: str | Path,
    *,
    metric: str = "cosine",
    index: str = "hnsw",
    atomic: bool | None = None,
    on_duplicate: str = "last",
) -> ImportReport:
    """Import one JSON object per line. A file is read up to the size it had when the import started: what is appended
    to it meanwhile is left for the next import, and the report says so."""
    with _Loader(db, name, metric, index, atomic=atomic, on_duplicate=on_duplicate) as loader:
        rep = loader.rep
        first_bad: str | None = None
        file_dim: int | None = (
            None  # the size of the first vector in the file: every other one must match
        )
        parsed = 0  # lines that held a vector of that size; also the id of a line that names none
        with Path(path).open("rb") as fh:
            at_start = os.fstat(fh.fileno())
            # a pipe has no size to stop at: it is read until its writer closes it
            size = at_start.st_size if stat.S_ISREG(at_start.st_mode) else None
            for n, (raw, too_long) in enumerate(_lines(fh, size), 1):
                if n == 1 and raw.startswith(_BOM):
                    raw = raw[len(_BOM) :]
                where = f"line {n}"
                if too_long:
                    rep.read += 1
                    rep.skipped.append(
                        f"{where}: too long (more than {MAX_LINE // (1024 * 1024)} MB)"
                    )
                    first_bad = first_bad or rep.skipped[-1]
                    continue
                problem = None
                vec = None
                rec: Any = None
                try:
                    line = raw.decode("utf-8").strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                except UnicodeDecodeError:
                    problem = "not valid UTF-8"
                except (ValueError, RecursionError):
                    problem = "not valid JSON (or nested too deeply)"
                else:
                    raw_vec = (
                        rec.get("vector", rec.get("embedding")) if isinstance(rec, dict) else None
                    )
                    if (
                        not isinstance(raw_vec, list)
                        or not raw_vec
                        or not all(
                            isinstance(v, int | float) and not isinstance(v, bool) for v in raw_vec
                        )
                    ):
                        problem = "no 'vector' or 'embedding' that is a list of numbers"
                    else:
                        try:
                            with np.errstate(over="ignore"):
                                vec = np.asarray(raw_vec, dtype=np.float32)
                        except OverflowError:  # a JSON integer of hundreds of digits
                            problem = "a number too large to be part of a vector"
                rep.read += 1
                if vec is not None:
                    if file_dim is None:
                        file_dim = len(vec)
                        loader.set_dim(
                            file_dim
                        )  # an existing collection of another size is refused here, before any write
                    elif len(vec) != file_dim:
                        problem = f"vector of {len(vec)} numbers, the first one had {file_dim}"
                if problem is not None:
                    unfinished = size is not None and not raw.endswith(b"\n")
                    if unfinished and os.fstat(fh.fileno()).st_size > at_start.st_size:
                        problem = "cut off at the size the file had when the import started (it was still being written)"
                    rep.skipped.append(f"{where}: {problem}")
                    first_bad = first_bad or rep.skipped[-1]
                    continue
                assert vec is not None  # no problem was found, so the row has a vector
                loader.add(
                    rec.get("id", parsed),
                    vec,
                    rec.get("metadata", rec.get("payload", rec.get("metadatas"))),
                    rec.get("text", rec.get("document", rec.get("documents"))),
                    where,
                )
                parsed += 1
            if size is not None and (now := os.fstat(fh.fileno()).st_size) != size:
                rep.notes.insert(
                    0,
                    f"the file grew while it was imported: the {now - size} bytes appended after the start were not read"
                    if now > size
                    else "the file shrank while it was imported: check that nothing is missing",
                )
        if not parsed:
            raise ValueError(
                "the file holds no usable records" + (f" ({first_bad})" if first_bad else "")
            )
        return loader.finish()


class _NoVectors(Exception):
    """An .npz archive that is readable but has no array named ``vectors``."""


def import_npy(
    db: Database,
    name: str,
    path: str | Path,
    *,
    ids: Iterable[Any] | None = None,
    metric: str = "cosine",
    index: str = "hnsw",
    atomic: bool | None = None,
    on_duplicate: str = "last",
) -> ImportReport:
    path = Path(path)
    # an empty, truncated or hostile file is a refusal, not a crash; a header that claims more than memory holds is one too
    # (numpy reports a header that claims more data than the file holds as a ValueError on some platforms and as a
    # MemoryError on others)
    damaged = (
        EOFError,
        ValueError,
        zipfile.BadZipFile,
        zlib.error,
        pickle.UnpicklingError,
        MemoryError,
    )
    try:
        loaded = np.load(path, allow_pickle=False)
        if isinstance(loaded, np.lib.npyio.NpzFile):
            with loaded:  # an open archive keeps its file handle, and on Windows a lock on the file
                if "vectors" not in loaded.files:
                    raise _NoVectors(loaded.files)
                vectors = loaded["vectors"]
                if ids is None and "ids" in loaded.files:
                    ids = _npz_ids(loaded["ids"])
        else:
            vectors = loaded
    except _NoVectors as exc:
        raise ValueError(
            f"the .npz file has no array named 'vectors' (it has {exc.args[0]})"
        ) from None
    except damaged as exc:
        raise ValueError(f"{path} is not a readable .npy or .npz file: {exc}") from exc
    if vectors.ndim != 2:
        raise ValueError(f"the array must be 2-D (one row per vector), got {vectors.ndim}-D")
    if vectors.dtype.kind not in "fiu":
        raise ValueError(f"the array must hold numbers, not {vectors.dtype}")
    return import_arrays(
        db,
        name,
        vectors,
        ids=None if ids is None else list(ids),
        metric=metric,
        index=index,
        atomic=atomic,
        on_duplicate=on_duplicate,
    )


def _npz_ids(arr: np.ndarray) -> list[str]:
    if arr.ndim != 1:
        raise ValueError(f"the 'ids' array must be 1-D (one id per vector), got {arr.ndim}-D")
    return [i.decode("utf-8") if isinstance(i, bytes) else str(i) for i in arr.tolist()]


def _first_line(exc: BaseException) -> str:
    return (str(exc).splitlines() or [""])[0][:300]


# the IVF indexes whose lists can be read one vector at a time. The others are refused: FAISS crashes the process on
# some (the fast-scan codes), and IVFFlatDedup keeps repeated vectors outside its lists
_IVF_READABLE = (
    "IndexIVFFlat",
    "IndexIVFFlatPanorama",
    "IndexIVFRaBitQ",
    "IndexIVFPQR",
    "IndexIVFScalarQuantizer",
    "IndexIVFPQ",
    "IndexIVFResidualQuantizer",
    "IndexIVFLocalSearchQuantizer",
    "IndexIVFProductResidualQuantizer",
    "IndexIVFProductLocalSearchQuantizer",
)


def _no_vectors(index: Any, why: str = "") -> ValueError:
    return ValueError(
        f"this FAISS index type cannot give its vectors back ({type(index).__name__}{why}); "
        "export the original vectors instead"
    )


def _ivf_rows(faiss: Any, ivf: Any) -> tuple[np.ndarray, np.ndarray]:
    """The ids and vectors of an IVF index, read from its lists (where ``add_with_ids`` keeps the ids), by id."""
    lists, total = ivf.invlists, ivf.ntotal
    ids = np.empty(total, dtype=np.int64)
    vectors = np.empty((total, ivf.d), dtype=np.float32)
    at = 0
    for list_no in range(ivf.nlist):
        n = lists.list_size(list_no)
        if not n:
            continue
        if at + n > total:
            raise _no_vectors(ivf, ": its lists hold more rows than it counts")
        ids[at : at + n] = faiss.rev_swig_ptr(lists.get_ids(list_no), n)
        for offset in range(n):
            ivf.reconstruct_from_offset(list_no, offset, faiss.swig_ptr(vectors[at + offset]))
        at += n
    if at != total:
        raise _no_vectors(ivf, f": its lists hold {at} of its {total} rows")
    order = np.argsort(ids, kind="stable")
    return ids[order], vectors[order]


def _faiss_rows(faiss: Any, index: Any) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """``(ids, vectors, how)`` of every row a FAISS index holds; ``how`` says why the vectors are not the originals.

    ``index`` is kept by the caller: the views taken of it below do not keep it alive.
    """
    inner = faiss.downcast_index(index)
    if isinstance(inner, faiss.IndexIDMap):  # IndexIDMap2 too: ids of the caller's, over any index
        labels = faiss.vector_to_array(inner.id_map).astype(np.int64)
        positions, vectors, how = _faiss_rows(faiss, inner.index)
        if len(positions) != len(labels) or not np.array_equal(
            np.sort(positions), np.arange(len(labels))
        ):
            raise _no_vectors(inner, ": its id map does not match the index inside it")
        return labels, vectors[np.argsort(positions)], how  # labels stay in the order added
    if isinstance(inner, faiss.IndexPreTransform):
        ids, vectors, how = _faiss_rows(faiss, inner.index)
        for i in reversed(range(inner.chain.size())):
            step = faiss.downcast_VectorTransform(inner.chain.at(i))
            vectors = step.reverse_transform(vectors)  # RuntimeError when it cannot be undone
        how.append(
            "the index transforms vectors before it stores them: what was imported is what undoing the transform "
            "gives, not the original vectors"
        )
        return ids, vectors, how
    name = type(inner).__name__
    how = []
    if not name.startswith(("IndexFlat", "IndexHNSWFlat", "IndexIVFFlat")):
        how.append(
            f"{name} keeps compressed vectors: what was imported is what it decodes them to, not the original vectors"
        )
    if isinstance(inner, faiss.IndexIVF):
        if name not in _IVF_READABLE:
            raise _no_vectors(inner)
        ids, vectors = _ivf_rows(faiss, inner)
        if len(np.unique(ids)) < len(ids):
            how.append(
                "the index holds some ids more than once, and its lists do not keep the order rows were added in: "
                "which of those rows was kept is not the last one added"
            )
        return ids, vectors, how
    # one vector first: asked for a range, an index type with no reconstruct can make FAISS abort the whole process,
    # while a single vector is refused with an error that can be caught
    inner.reconstruct(0)
    return np.arange(inner.ntotal, dtype=np.int64), inner.reconstruct_n(0, inner.ntotal), how


def import_faiss(
    db: Database,
    name: str,
    path: str | Path,
    *,
    metric: str | None = None,
    index: str = "hnsw",
    atomic: bool | None = None,
    on_duplicate: str = "last",
) -> ImportReport:
    """Import a FAISS index file. The ids of an ``IndexIDMap`` or of an IVF index filled with ``add_with_ids`` become
    the document ids; other indexes number their rows by position."""
    try:
        import faiss
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "reading a FAISS index file needs the faiss package (pip install faiss-cpu)"
        ) from exc
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no FAISS index file at {path}")
    try:
        src = faiss.read_index(str(path))
    except RuntimeError as exc:  # a truncated or foreign file: FAISS reports it as a RuntimeError
        raise ValueError(
            f"{path} is not a FAISS index file this FAISS can read: {_first_line(exc)}"
        ) from exc
    if metric is None:
        metrics = {faiss.METRIC_INNER_PRODUCT: "dot", faiss.METRIC_L2: "l2"}
        if src.metric_type not in metrics:
            raise ValueError(
                f"{path} uses FAISS metric type {src.metric_type}, which ANNEX does not have: pass metric="
            )
        metric = metrics[src.metric_type]
    if src.ntotal == 0:
        raise ValueError("the source holds no vectors")
    try:
        ids, vectors, how = _faiss_rows(faiss, src)
    except RuntimeError as exc:
        raise _no_vectors(src) from exc
    rep = import_arrays(
        db,
        name,
        vectors,
        ids=ids.tolist(),
        metric=metric,
        index=index,
        atomic=atomic,
        on_duplicate=on_duplicate,
    )
    positions = np.array_equal(ids, np.arange(len(ids)))
    rep.notes.append(
        "FAISS stores no metadata: ids are the positions 0, 1, 2, ..."
        if positions
        else "FAISS stores no metadata: ids are the index's own ids"
    )
    rep.notes.extend(how)
    return rep


def _hnswlib_dim(path: Path) -> int:
    """The vector size an hnswlib file was written with, read from its header (the library trusts the size it is told)."""
    with path.open("rb") as fh:
        head = fh.read(48)
    if len(head) < 48:
        raise ValueError(f"{path} is not an hnswlib index file (it is shorter than a header)")
    _, max_elements, count, per_element, label_offset, data_offset = struct.unpack("<6Q", head)
    if (
        count > max_elements
        or label_offset < data_offset
        or (label_offset - data_offset) % 4
        or per_element != label_offset + 8
    ):
        raise ValueError(f"{path} is not an hnswlib index file this reader knows (float vectors)")
    return (label_offset - data_offset) // 4


def import_hnswlib(
    db: Database,
    name: str,
    path: str | Path,
    *,
    dim: int,
    space: str = "l2",
    index: str = "hnsw",
    atomic: bool | None = None,
    on_duplicate: str = "last",
) -> ImportReport:
    try:
        import hnswlib
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("reading an hnswlib index file needs the hnswlib package") from exc
    metrics = {"l2": "l2", "ip": "dot", "cosine": "cosine"}
    if space not in metrics:
        raise ValueError(f"space must be one of {sorted(metrics)}, got {space!r}")
    if int(dim) < 1:
        raise ValueError(f"dim is the size of the vectors in the file, at least 1; got {dim!r}")
    path = Path(path)
    in_file = _hnswlib_dim(path)
    if in_file != int(dim):
        # hnswlib reads the file with whatever size it is told, and hands back shifted numbers
        raise ValueError(f"{path} holds vectors of {in_file} numbers, not {dim}")
    src = hnswlib.Index(space=space, dim=int(dim))
    try:
        src.load_index(str(path))
    except RuntimeError as exc:
        raise ValueError(
            f"{path} is not an hnswlib index file this hnswlib can read: {_first_line(exc)}"
        ) from exc
    labels = list(src.get_ids_list())
    removed = 0
    try:
        vectors = np.asarray(src.get_items(labels), dtype=np.float32)
    except RuntimeError:  # a label marked deleted is still listed, and hnswlib will not return it
        kept, rows = [], []
        for label in labels:
            try:
                rows.append(src.get_items([label])[0])
            except RuntimeError:
                removed += 1
            else:
                kept.append(label)
        labels, vectors = kept, np.asarray(rows, dtype=np.float32)
    if not labels:
        raise ValueError("the source holds no vectors")
    rep = import_arrays(
        db,
        name,
        vectors,
        ids=[str(i) for i in labels],
        metric=metrics[space],
        index=index,
        atomic=atomic,
        on_duplicate=on_duplicate,
    )
    rep.notes.append("hnswlib stores no metadata: ids are the labels")
    if removed:
        rep.notes.append(f"{removed} labels marked deleted in the source were not imported")
    return rep
