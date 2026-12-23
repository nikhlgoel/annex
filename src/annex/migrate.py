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

What a failed or killed import leaves behind: the rows are written in batches of :data:`BATCH` valid rows, each batch
one atomic ``upsert_many``. So the collection holds a *prefix of whole batches* of the source, in source order, never
half of a batch. Running the same import again completes it: a row is written under its id, so a row that is already
there is replaced by the same data, not duplicated. A source with no valid row creates no collection. There is no
all-or-nothing mode: import into a new collection name, and drop that collection if the import did not finish.
"""

from __future__ import annotations

import json
import pickle
import struct
import zipfile
import zlib
from collections.abc import Iterable, Sequence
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
    """Checks rows one at a time, names each one it cannot take, and writes the rest in batches of :data:`BATCH`.

    The collection is made when the first batch is written, not before: a source with no usable row leaves nothing behind,
    and a refusal that comes from the source (a wrong dimension, a wrong metric) is raised before anything is written.
    """

    def __init__(
        self, db: Database, name: str, metric: Metric | str, index: IndexKind | str
    ) -> None:
        self.db, self.name = db, name
        try:  # a misspelt metric or index kind is the caller's mistake, said before any work is done
            self.metric = Metric(metric)
            self.index = IndexKind(index)
        except ValueError as exc:
            raise ConfigError(
                f"{exc}; metrics: {[m.value for m in Metric]}, index kinds: {[k.value for k in IndexKind]}"
            ) from exc
        self.rep = ImportReport(name)
        self.seen: set[str] = set()
        self.batch: list[dict] = []
        self.dim: int | None = None
        self.coll: Collection | None = None
        try:
            self.coll = db.open_collection(name)
        except NotFoundError:
            pass
        else:
            self._check_existing(self.coll)
            self.dim = self.coll.config.dim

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
        if doc_id in self.seen:
            rep.skipped.append(f"{where}: duplicate id {doc_id!r}")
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
        self.seen.add(doc_id)
        self.batch.append(rec)
        if len(self.batch) >= BATCH:
            self.flush()

    def flush(self) -> None:
        if not self.batch:
            return
        if self.coll is None:
            assert self.dim is not None
            # create_collection hands back one that another importer made a moment ago; then it is checked like any other
            self.coll = self.db.create_collection(
                self.name, self.dim, metric=self.metric, index=self.index
            )
            self._check_existing(self.coll)
            self.set_dim(self.coll.config.dim)
        self.rep.written += self.coll.upsert_many(self.batch)
        self.batch = []

    def finish(self) -> ImportReport:
        self.flush()
        if self.coll is not None:
            self.coll.flush()
        elif not self.rep.written:
            self.rep.notes.append("no row could be imported, so no collection was created")
        return self.rep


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
    loader = _Loader(db, name, metric, index)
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


def import_jsonl(
    db: Database, name: str, path: str | Path, *, metric: str = "cosine", index: str = "hnsw"
) -> ImportReport:
    loader = _Loader(db, name, metric, index)
    rep = loader.rep
    first_bad: str | None = None
    file_dim: int | None = (
        None  # the size of the first vector in the file: every other one must match
    )
    parsed = 0  # lines that held a vector of that size; also the id of a line that names none
    with Path(path).open("rb") as fh:
        n = 0
        while True:
            raw = fh.readline(MAX_LINE + 1)
            if not raw:
                break
            n += 1
            if n == 1 and raw.startswith(_BOM):
                raw = raw[len(_BOM) :]
            where = f"line {n}"
            if len(raw) > MAX_LINE and not raw.endswith(b"\n"):
                while True:  # drop the rest of the line without keeping it
                    rest = fh.readline(MAX_LINE)
                    if not rest or rest.endswith(b"\n"):
                        break
                rep.read += 1
                rep.skipped.append(f"{where}: too long (more than {MAX_LINE // (1024 * 1024)} MB)")
                first_bad = first_bad or rep.skipped[-1]
                continue
            try:
                line = raw.decode("utf-8").strip()
            except UnicodeDecodeError:
                rep.read += 1
                rep.skipped.append(f"{where}: not valid UTF-8")
                first_bad = first_bad or rep.skipped[-1]
                continue
            if not line:
                continue
            rep.read += 1
            problem = None
            vec = None
            rec: Any = None
            try:
                rec = json.loads(line)
            except (ValueError, RecursionError):
                problem = "not valid JSON (or nested too deeply)"
            else:
                raw_vec = rec.get("vector", rec.get("embedding")) if isinstance(rec, dict) else None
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
            if vec is not None:
                if file_dim is None:
                    file_dim = len(vec)
                    loader.set_dim(
                        file_dim
                    )  # an existing collection of another size is refused here, before any write
                elif len(vec) != file_dim:
                    problem = f"vector of {len(vec)} numbers, the first one had {file_dim}"
            if problem is not None:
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
        db, name, vectors, ids=None if ids is None else list(ids), metric=metric, index=index
    )


def _npz_ids(arr: np.ndarray) -> list[str]:
    if arr.ndim != 1:
        raise ValueError(f"the 'ids' array must be 1-D (one id per vector), got {arr.ndim}-D")
    return [i.decode("utf-8") if isinstance(i, bytes) else str(i) for i in arr.tolist()]


def _first_line(exc: BaseException) -> str:
    return (str(exc).splitlines() or [""])[0][:300]


def import_faiss(
    db: Database, name: str, path: str | Path, *, metric: str | None = None, index: str = "hnsw"
) -> ImportReport:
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
        metric = "dot" if src.metric_type == faiss.METRIC_INNER_PRODUCT else "l2"
    if src.ntotal == 0:
        raise ValueError("the source holds no vectors")
    try:
        # one vector first: asked for a range, an index type with no reconstruct (an IndexIDMap) makes FAISS abort the
        # whole process, while a single vector is refused with an error that can be caught
        src.reconstruct(0)
        vectors = src.reconstruct_n(0, src.ntotal)
    except RuntimeError as exc:
        raise ValueError(
            f"this FAISS index type cannot give its vectors back ({type(src).__name__}); export the original vectors instead"
        ) from exc
    rep = import_arrays(db, name, vectors, metric=metric, index=index)
    rep.notes.append("FAISS stores no metadata: ids are the positions 0, 1, 2, ...")
    if not type(src).__name__.startswith(("IndexFlat", "IndexHNSWFlat", "IndexIVFFlat")):
        rep.notes.append(
            f"{type(src).__name__} keeps compressed vectors: what was imported is what it decodes them to, "
            "not the original vectors"
        )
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
    db: Database, name: str, path: str | Path, *, dim: int, space: str = "l2", index: str = "hnsw"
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
        db, name, vectors, ids=[str(i) for i in labels], metric=metrics[space], index=index
    )
    rep.notes.append("hnswlib stores no metadata: ids are the labels")
    if removed:
        rep.notes.append(f"{removed} labels marked deleted in the source were not imported")
    return rep
