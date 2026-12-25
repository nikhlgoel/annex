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
annex import papers my.faiss      --metric l2              # FAISS index file (needs faiss installed to read it)
annex import papers my.bin        --metric cosine --dim 384  # hnswlib file (needs hnswlib installed to read it)
```

or from Python (`annex.migrate`): `import_arrays`, `import_jsonl`, `import_npy`, `import_faiss`, `import_hnswlib`. Every importer returns a report
of what it read, wrote and skipped (empty or repeated ids), so nothing disappears silently. JSONL accepts the field names of
Chroma (`embedding`, `document`, `metadatas`), Qdrant (`payload`) and pgvector exports as well as ANNEX's own. Fields whose name starts
with an underscore are reserved by ANNEX (scopes, provenance): they are kept under another name, never trusted.
The metric is a property of the source and is never guessed.

### All of it, or nothing

An import that creates its collection is atomic: the collection is built aside, inside the database directory, and takes
its name in one rename once everything is in it. If the import fails, or the process is killed, there is no collection;
what a killed process left is shredded when the database is next opened. Until the import ends, nothing lists or opens
the collection.

Into a collection that already exists, rows are written in batches by default, so a failed import leaves a prefix of the
source (whole batches, in order) and running it again completes it. `--atomic` (`atomic=True`) writes every row as one
transaction instead; the source is then held in memory until that write. `--no-atomic` (`atomic=False`) keeps the
batches for a new collection too.

### An id the source gives twice

`--on-duplicate` (`on_duplicate=`) is `last` (the default: what two upserts would do), `first`, or `error`. Every row
left out is named in the report. `error` refuses the source: unless `--no-atomic` is given, nothing is written. This is
about ids within one source; a document already in the collection is replaced, as by any upsert.

### A file that is still being written

A JSONL file is read up to the size it had when the import started. What is appended meanwhile is not read, a line that
was only half written by then is skipped, and the report says both.

### FAISS and hnswlib files

Neither holds metadata. hnswlib labels become document ids. For FAISS, the ids of an `IndexIDMap` / `IndexIDMap2` and
of an IVF index filled with `add_with_ids` become document ids; other indexes number their rows by position.

Flat, HNSW and IVF flat files give back the original float32 vectors. Indexes that compress or transform vectors (PQ,
scalar and residual quantisers, PCA and other pre-transforms) give back what they decode to, and the report says so;
import the original vectors if you still have them. Refused, with a message: IVF with fast-scan codes, `IndexIVFFlatDedup`
and any other type that cannot give every vector back.
