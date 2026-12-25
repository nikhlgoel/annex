# ANNEX

An embedded vector search engine and memory store, written from scratch in Python with an optional Rust kernel.
NumPy is the only required dependency.

A research preview, not a product. See [docs/PREVIEW.md](docs/PREVIEW.md).

## What it does

- **Checkable answers.** A search can return a certificate that its result is exact. It can be verified later with one
  standard-library script, and signed with Ed25519.
- **Identical scores** with or without the Rust kernel.
- **Erasure** removes a record, and records declared as derived from it, from the engine's files.
- **Isolation.** Principals read and write only their own scopes.
- **History.** Snapshots, and superseding a record without losing the old version.
- **Search.** HNSW, exact scan, product quantisation, BM25 hybrid and metadata filters, with a planner that says why it
  chose a strategy.
- **Interfaces.** Python, CLI, HTTP, MCP, and `hnswlib` / `faiss` compatible facades.
- **Durability and replication.** Write-ahead log, crash recovery, transactions and Raft.

## Install

```bash
git clone https://github.com/nikhlgoel/annex && cd annex
make install   # .venv with all extras
make kernel    # optional, faster: needs Rust
make test
```

Python 3.10 or newer. Tested on Linux, macOS and WSL2; native Windows runs without the kernel.

## Use

```python
import numpy as np
import annex

vectors = np.random.default_rng(0).normal(size=(100, 32)).astype(np.float32)

db = annex.Database("./data")
docs = db.create_collection("docs", dim=32, metric="cosine", index="hnsw")
docs.upsert("a", vectors[0], {"year": 2024}, "approximate nearest neighbour search")
docs.upsert("b", vectors[1], {"year": 2019}, "write-ahead logging")

query = vectors[0]
hits = docs.search(query, text="nearest neighbour", k=5, filter={"year": {"$gte": 2020}})
print([(h.id, h.score) for h in hits], hits.plan["strategy"])

exact = docs.search(query, k=5, certify=True)
print(docs.verify(exact.certificate, query)["ok"])   # True

docs.erase("a")
db.close()
```

```bash
python examples/quickstart.py                    # guided tour
annex serve                                      # HTTP API
annex import papers vectors.jsonl                # from another store
python tools/verify_certificate.py bundle.json   # check a certificate without ANNEX
```

## Limits

- Slower than hnswlib and FAISS at building and querying ([comparison](docs/COMPARISON.md)).
- A collection must fit in memory; not measured at millions of vectors.
- One writer per collection.
- Raft has no built-in TLS, and a replica that restarts catches up from the others: its log is not kept on disk.

Open work is tracked in [issues](https://github.com/nikhlgoel/annex/issues).

## Documentation

[Architecture](docs/ARCHITECTURE.md) ·
[Algorithms](docs/ALGORITHMS.md) ·
[Storage](docs/STORAGE.md) ·
[Benchmarks](docs/BENCHMARKS.md) ·
[Migration](docs/MIGRATION.md) ·
[Development](docs/DEVELOPMENT.md) ·
[Decisions](docs/adr/) ·
[Roadmap](docs/ROADMAP.md) ·
[Demo](https://nikhlgoel.github.io/annex/)

[Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Code of conduct](CODE_OF_CONDUCT.md) ·
[Apache-2.0](LICENSE)
