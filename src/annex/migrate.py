"""Bring data from other systems into ANNEX in one call.

Each importer creates (or extends) a collection, loads the vectors in batches inside ANNEX's own atomic batches, keeps the
ids and metadata it can find, and returns an :class:`ImportReport` that says what was read and what was not, so nothing is
dropped silently.

* :func:`import_arrays` : NumPy vectors with optional ids, metadata and texts (every other importer ends here).
* :func:`import_jsonl`  : one JSON object per line, ``{"id", "vector"|"embedding", "metadata"|"payload", "text"|"document"}``;
  the field names of ANNEX, Chroma, Qdrant and pgvector exports are accepted.
* :func:`import_npy`    : a ``.npy`` file of vectors (``.npz`` with ``vectors`` / ``ids`` also works).
* :func:`import_faiss`  : a FAISS index file (flat and HNSW indexes; needs the ``faiss`` package to read it).
* :func:`import_hnswlib`: an hnswlib index file (needs the ``hnswlib`` package to read it).

The metric is a property of the source and is not guessed: pass ``metric=`` (``"l2"``, ``"cosine"``, ``"dot"``).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .db import Collection, Database

BATCH = 2000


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


def _collection(db: Database, name: str, dim: int, metric: str, index: str) -> Collection:
    return db.create_collection(name, dim, metric=metric, index=index)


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
    x = np.atleast_2d(np.asarray(vectors, dtype=np.float32))
    n = len(x)
    if ids is not None and len(ids) != n:
        raise ValueError("ids and vectors have different lengths")
    coll = _collection(db, name, x.shape[1], metric, index)
    rep = ImportReport(name, read=n)
    seen: set[str] = set()
    batch: list[dict] = []

    def flush() -> None:
        if batch:
            rep.written += coll.upsert_many(batch)
            batch.clear()

    for i in range(n):
        doc_id = str(ids[i]) if ids is not None else str(i)
        if not doc_id or doc_id in seen:
            rep.skipped.append(f"row {i}: {'empty' if not doc_id else 'duplicate'} id {doc_id!r}")
            continue
        seen.add(doc_id)
        rec: dict[str, Any] = {"id": doc_id, "vector": x[i]}
        meta = metadata[i] if metadata is not None else None
        if meta:
            rec["metadata"] = _clean(meta, rep, i)
        if texts is not None and texts[i]:
            rec["text"] = str(texts[i])
        batch.append(rec)
        if len(batch) >= BATCH:
            flush()
    flush()
    coll.flush()
    return rep


def _clean(meta: dict, rep: ImportReport, row: int) -> dict:
    """Metadata as ANNEX stores it: scalar values, lists of scalars; reserved ``_`` fields are renamed, not trusted."""
    out: dict[str, Any] = {}
    for k, v in meta.items():
        key = str(k)
        if key.startswith("_"):
            key = "imported" + key
            rep.notes.append(f"row {row}: field {k!r} starts with an underscore, stored as {key!r}")
        out[key] = v
    return out


def _records(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def import_jsonl(
    db: Database, name: str, path: str | Path, *, metric: str = "cosine", index: str = "hnsw"
) -> ImportReport:
    ids: list[Any] = []
    vecs: list[Any] = []
    metas: list[dict | None] = []
    texts: list[str | None] = []
    for i, rec in enumerate(_records(Path(path))):
        vec = rec.get("vector", rec.get("embedding"))
        if vec is None:
            raise ValueError(f"line {i + 1}: no 'vector' or 'embedding'")
        ids.append(rec.get("id", i))
        vecs.append(vec)
        metas.append(rec.get("metadata", rec.get("payload", rec.get("metadatas"))))
        texts.append(rec.get("text", rec.get("document", rec.get("documents"))))
    return import_arrays(
        db, name, vecs, ids=ids, metadata=metas, texts=texts, metric=metric, index=index
    )


def import_npy(
    db: Database,
    name: str,
    path: str | Path,
    *,
    ids: Iterable[Any] | None = None,
    metric: str = "cosine",
    index: str = "hnsw",
) -> ImportReport:
    loaded = np.load(Path(path), allow_pickle=False)
    if isinstance(loaded, np.lib.npyio.NpzFile):
        vectors = loaded["vectors"]
        if ids is None and "ids" in loaded.files:
            ids = [str(i) for i in loaded["ids"]]
    else:
        vectors = loaded
    return import_arrays(
        db, name, vectors, ids=None if ids is None else list(ids), metric=metric, index=index
    )


def import_faiss(
    db: Database, name: str, path: str | Path, *, metric: str | None = None, index: str = "hnsw"
) -> ImportReport:
    try:
        import faiss
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "reading a FAISS index file needs the faiss package (pip install faiss-cpu)"
        ) from exc
    src = faiss.read_index(str(path))
    if metric is None:
        metric = "dot" if src.metric_type == faiss.METRIC_INNER_PRODUCT else "l2"
    try:
        vectors = src.reconstruct_n(0, src.ntotal)
    except RuntimeError as exc:
        raise ValueError(
            f"this FAISS index type cannot give its vectors back ({type(src).__name__}); export the original vectors instead"
        ) from exc
    rep = import_arrays(db, name, vectors, metric=metric, index=index)
    rep.notes.append("FAISS stores no metadata: ids are the positions 0, 1, 2, ...")
    return rep


def import_hnswlib(
    db: Database, name: str, path: str | Path, *, dim: int, space: str = "l2", index: str = "hnsw"
) -> ImportReport:
    try:
        import hnswlib
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("reading an hnswlib index file needs the hnswlib package") from exc
    src = hnswlib.Index(space=space, dim=dim)
    src.load_index(str(path))
    labels = src.get_ids_list()
    vectors = np.asarray(src.get_items(labels), dtype=np.float32)
    metric = {"l2": "l2", "ip": "dot", "cosine": "cosine"}[space]
    rep = import_arrays(db, name, vectors, ids=[str(i) for i in labels], metric=metric, index=index)
    rep.notes.append("hnswlib stores no metadata: ids are the labels")
    return rep
