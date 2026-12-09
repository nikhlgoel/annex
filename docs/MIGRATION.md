# Moving to ANNEX

Two ways, both without rewriting an application.

## 1. Change one import

```python
from annex.compat import hnswlib      # was: import hnswlib
from annex.compat import faiss        # was: import faiss

index = hnswlib.Index(space="cosine", dim=384)
index.init_index(max_elements=100_000, M=16, ef_construction=200)
index.add_items(vectors, ids)
labels, distances = index.knn_query(queries, k=10)
```

Shapes, dtypes and distance conventions are those of the library being replaced (squared L2, `1 - cosine`, `1 - inner product`
for hnswlib; squared L2 and raw inner product with `-1` padding for FAISS), and the answers are the same on the same data
(`tests/test_compat_and_migrate.py`, RESULTS R36). Underneath is a real ANNEX collection: `index.collection` gives it to you, with
filters, transactions, erasure and certified search. A call that is not supported raises `NotImplementedError`; each module's
docstring lists them (for hnswlib: `replace_deleted`, `unmark_deleted`; for FAISS: `add_with_ids`, `remove_ids`, `range_search`,
IVF and PQ indexes).

## 2. Import your data once

```bash
annex import papers vectors.jsonl --metric cosine          # one JSON object per line
annex import papers vectors.npy   --metric l2              # or .npz with vectors and ids
annex import papers my.faiss      --metric l2              # FAISS flat or HNSW file (needs faiss installed to read it)
annex import papers my.bin        --metric cosine --dim 384  # hnswlib file (needs hnswlib installed to read it)
```

or from Python (`annex.migrate`): `import_arrays`, `import_jsonl`, `import_npy`, `import_faiss`, `import_hnswlib`. Every importer returns a report
of what it read, wrote and skipped (empty or repeated ids), so nothing disappears silently. JSONL accepts the field names of
Chroma (`embedding`, `document`, `metadatas`), Qdrant (`payload`) and pgvector exports as well as ANNEX's own. Fields whose name starts
with an underscore are reserved by ANNEX (scopes, provenance): they are kept under another name, never trusted.

FAISS and hnswlib index files hold no metadata, so ids are positions or labels. The metric is a property of the source and is never guessed.
