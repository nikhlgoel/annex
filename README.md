<h1 align="center">Annex</h1>

<p align="center">
  <b>An embedded, transactional, vector-native search engine — written from scratch.</b><br>
  HNSW · product quantisation · LSM storage with WAL &amp; crash recovery · MVCC snapshots<br>
  BM25 hybrid search · a cost-based query planner · Raft replication · an optional Rust kernel
</p>

<p align="center">
  <a href="https://github.com/nikhlgoel/annex/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/nikhlgoel/annex/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="tests" src="https://img.shields.io/badge/tests-1372%20python%20%2B%2021%20rust-0a6a67">
  <img alt="coverage" src="https://img.shields.io/badge/coverage-93%25-0a6a67">
  <img alt="python" src="https://img.shields.io/badge/python-3.10%20to%203.14-blue">
  <img alt="rust" src="https://img.shields.io/badge/rust-1.89%2B-b7410e">
  <a href="LICENSE"><img alt="licence" src="https://img.shields.io/badge/licence-Apache--2.0-lightgrey"></a>
</p>

<p align="center">
  <a href="https://nikhlgoel.github.io/annex/"><b>Live demo &amp; site</b></a> ·
  <a href="docs/ARCHITECTURE.md">Architecture</a> ·
  <a href="docs/ALGORITHMS.md">Algorithms</a> ·
  <a href="docs/BENCHMARKS.md">Benchmarks</a> ·
  <a href="docs/adr/">Decisions</a> ·
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

---

> **Closed preview.** ANNEX is a research project, not yet a product. If you want to try it in a sandbox and tell us what it
> is good for and what it lacks, start with [`docs/PREVIEW.md`](docs/PREVIEW.md) and run `python examples/quickstart.py`.

## Why this exists

Vector databases are usually consumed as a black box: you call `add()` and
`query()` and hope the recall is good. Annex is the opposite — a *readable*
implementation of every layer a production vector database actually needs, built
without FAISS, without hnswlib, without SQLite, and with **NumPy as the only
runtime dependency**.

Two things black boxes hide hardest are first-class API here:

```python
>>> result = papers.search(query_vec, k=10, filter={"venue": "NeurIPS"})
>>> result.plan          # EXPLAIN, for vector search
{'strategy': 'exact_scan',        # ... not the graph. Here is why:
 'live': 1200,                    # 1,200 live vectors
 'selectivity': 0.1,              # measured: the filter keeps 10% of them
 'payload_candidates': 120,       # the payload index narrowed the scan to 120 keys
 'scan_cost': 190.0,              # in distance-computation equivalents
 'traverse_cost': 3000.0,         # walking the graph and filtering results
 'acorn_cost': 10625.9,           # walking only nodes that pass the filter
 'reason': 'collection below small-collection threshold'}

>>> with papers.snapshot() as snap:          # a point in time you can hold
...     papers.search(query_vec, k=10, snapshot=snap)   # reproducible retrieval
```

## What is actually implemented

| Layer | What is in here | Where |
|---|---|---|
| **ANN index** | HNSW with exponential level assignment, the Algorithm-4 neighbour-selection heuristic, bidirectional pruning, batched distance evaluation, tombstoned deletes, predicate-filtered traversal | [`index/hnsw.py`](src/annex/index/hnsw.py) |
| **Compression** | Product quantisation: k-means++ codebooks, asymmetric (ADC) and symmetric (SDC) distance computation, exact reranking | [`index/pq.py`](src/annex/index/pq.py) |
| **Storage** | Write-ahead log with CRC32 framing and torn-tail truncation, immutable segments installed atomically, memtable flush, full compaction, manifest recovery | [`storage/`](src/annex/storage) |
| **Concurrency** | MVCC — an update creates a version, a snapshot is an integer, vacuum uses an oldest-snapshot horizon | [`mvcc.py`](src/annex/mvcc.py) |
| **Transactions** | Optimistic, buffered, first-committer-wins conflict detection | [`db.py`](src/annex/db.py) |
| **Lexical search** | Incremental BM25 inverted index with deletes and a deterministic analyzer | [`text/bm25.py`](src/annex/text/bm25.py) |
| **Query layer** | Filter DSL compiled to a closure, reciprocal rank fusion, and a **cost-based planner** that chooses between exact scan, graph traversal and hybrid | [`query/`](src/annex/query) |
| **Distribution** | Raft — election, log matching, the leader-completeness commit rule, `InstallSnapshot` compaction, one-at-a-time membership changes — as a *pure, tick-driven* state machine, plus in-process and HTTP transports | [`cluster/`](src/annex/cluster) |
| **Native kernel** | Rust + PyO3: a SIMD fast pass (AVX-512, AVX2, scalar; NEON untested) with a proven error bound, and canonical float64 scores. Optional, and every score is bit-identical with and without it. **Recommended in production**: about 1.7x faster HNSW and 1.8x faster flat search than NumPy alone (`benchmarks/experiments/perf/engine-bench-canonical-*.json`). Since kernel 0.3.0 the HNSW graph itself runs in Rust: the index builds about 8 times faster and queries about 6 times faster than the Python graph, with identical results (RESULTS R22). Since 0.4.0 a bulk load (`upsert_many`, `add_many`, reopening a database) plans its batches on every core, and the graph it builds is the same whatever the number of threads (set `ANNEX_BUILD_THREADS` to fix it): 20,000 SIFT vectors in 0.6 s against 3.9 s one vector at a time, at the same recall (RESULTS R51) | [`kernel/`](kernel) |
| **Serving** | FastAPI HTTP API, Typer CLI, Dockerfile, benchmark harness | [`server/`](src/annex/server), [`cli.py`](src/annex/cli.py), [`bench/`](src/annex/bench) |

## Install

```bash
git clone https://github.com/nikhlgoel/annex && cd annex
make install          # .venv + annex[all], editable
make test             # about 1,370 tests, 3 to 5 minutes
make bench            # recall / latency, measured against exact ground truth
make kernel           # optional: build the Rust extension, then re-run make bench
```

Rust is optional for correctness and recommended for speed: scores are
identical with and without it, but without it HNSW search is about 1.5 to 1.65
times slower than before round 14, and flat search about 1.8 times slower than
with the kernel. `python -c "from annex import kernel; print(kernel.info())"`
reports which backend is active.

**Platforms.** Linux, macOS and WSL2 are the tested platforms. Native Windows runs the suite without the Rust kernel
(R53) but has had little use; prefer WSL2 or Docker for anything you care about. On Ubuntu, `make install` needs
`sudo apt install python3-venv build-essential`.

**Python.** CI runs 3.10, 3.11, 3.12 and 3.13; the full suite also passes on 3.14. The native kernel is one stable-ABI wheel per platform (Python 3.10 and newer). The native kernel's
PyO3 (0.30) supports Python 3.14, so `make kernel` builds it there too.

**Branches.** `main` is the default branch; `workbench` holds run outputs, scratch tools and the
pinned TLA+ tools jar for people continuing the research (see [`docs/HANDOVER.md`](docs/HANDOVER.md)).

## Try it without installing anything

The [project site](https://nikhlgoel.github.io/annex/) runs a faithful
browser port of the retrieval path — HNSW, BM25, rank fusion and the planner —
over a corpus of 40 real papers, entirely client-side. The plan panel updates
live: ticking *pad the corpus* takes the planner past its small-collection rule onto the
cost model of the demo's simplified planner, where a small beam width (`ef = 8`) makes it switch from an exact scan to the graph.

<p align="center">
  <img src="docs/assets/site-demo.png" alt="The interactive demo: eight ranked results on the left, the live query plan on the right showing strategy exact_scan, scan cost 3.3 against graph cost 476.8" width="880">
</p>

## 60-second tour

```python
import numpy as np
import annex

db = annex.Database("./data")
papers = db.create_collection("papers", dim=384, metric="cosine", index="hnsw")

papers.upsert(
    "2306.01234",
    embedding,
    metadata={"year": 2023, "venue": "NeurIPS", "tags": ["retrieval", "ann"]},
    text="Efficient approximate nearest neighbour search with learned partitions",
)

# dense + lexical, fused by reciprocal rank fusion, filtered on metadata
result = papers.search(
    query_embedding,
    text="approximate nearest neighbour",
    k=10,
    filter={"$and": [{"year": {"$gte": 2020}}, {"tags": {"$contains": "ann"}}]},
)

for hit in result:
    print(f"{hit.score:6.3f}  {hit.id}  {hit.text}")
```

### Snapshots and transactions

```python
with papers.snapshot() as snap:            # pinned, consistent view
    before = papers.search(q, k=5, snapshot=snap)

with papers.transaction() as txn:          # atomic; rolls back on exception
    txn.upsert("a", vec_a, {"status": "published"})
    txn.delete("b")
```

### Answers you can check

```python
res = papers.search(q, k=10, filter={"venue": "NeurIPS"}, certify=True)
res.certificate          # the claim, the scope (a digest of the rows), what was read, what the proof ruled out
papers.verify(res.certificate, q)["ok"]   # re-derived without the search path: no index, no planner, no fast pass
```

Over HTTP: `POST /v1/collections/papers/search` with `"certify": true` returns the certificate, `POST .../verify` checks it.
`annex coverage NAME` checks that the graph contains every row and can reach it from its entry point, and names the rows it cannot (limit L49). `annex.coverage.repair_graph(col)` reinserts them in a running process; a reopen rebuilds the graph from the store (L53).

How good is the graph search on your data? `annex recall-report NAME --vectors q.npy --ef 64 --out report.json` compares it with the engine's certified exact answer on one snapshot and writes the recall, an interval, the per-query counts and (with `--signing-key`) a signature; `annex recall-check report.json` recomputes them. The number is the recall of those queries, not a promise about other ones (limit L48).

Many queries at once: `Collection.search_many(vectors, k=...)` answers a batch on one snapshot (row `i` equals `search(vectors[i])`), and `POST /v1/collections/papers/search_many` does the same over HTTP on open servers (up to 1,000 queries; under a principals file each query is scoped like a single search and counts against the request budget). `annex query-many NAME --vectors q.npy` does it from the command line. The MCP server has no batch tool yet (limit L45).

A third party can check it without trusting ANNEX: `papers.export_proof_bundle(res.certificate, q)` writes the scope as JSON, and
`python3 tools/verify_certificate.py bundle.json` (standard library only, one file) recomputes every distance and the claim.

The answer is exact by the canonical score, and the certificate says so in a form a program can verify. If the engine's pruning
were wrong, the verifier would fail it (`tests/test_certified_search.py`, RESULTS R35).

Text and hybrid queries (`text=`), scoped callers and the standalone verifier are covered too; a hybrid certificate also proves the BM25 stage and the fusion. The tokenizer behind it is a published specification with test vectors and a second implementation in JavaScript ([`spec/TOKENIZER.md`](spec/TOKENIZER.md)), so a verifier can be written in any language.

#### Who says so, and verifying later

```python
from annex.signing import SigningKey

db.signing_key = SigningKey.generate()              # or ANNEX_SIGNING_KEY_FILE for the server
res = col.search(q, k=10, certify=True, bundle=True)  # bundle: every row of the proof, kept
res.certificate["signature"]                           # Ed25519 over the canonical certificate
col.verify(res.certificate, q, trusted_keys=[db.signing_key.public_hex])   # integrity and origin
```

`res.bundle` can be written to a file and checked years later, on a machine with only Python:
`python3 tools/verify_certificate.py bundle.json --trust <public key hex>`.

### Moving from another library

```python
from annex.compat import hnswlib      # was: import hnswlib   (or: from annex.compat import faiss)
```

or `annex import papers vectors.jsonl`. Same shapes and distance conventions, the same answers on the same data, and a real ANNEX collection underneath: [`docs/MIGRATION.md`](docs/MIGRATION.md).

### Running a cluster

```bash
python examples/http_cluster.py --id n1 --port 9101   # three terminals,
python examples/http_cluster.py --id n2 --port 9102   # three processes
python examples/http_cluster.py --id n3 --port 9103
curl -s localhost:9101/v1/raft/status | python -m json.tool
```

Each node serves the ordinary API plus `/v1/raft/message`. Writes sent to a
follower are refused with the current leader's id.

### MCP server

An agent can use a database as memory over the Model Context Protocol (stdio). The
server runs as one principal, with the scopes and limits that principal was given:

```bash
annex principal new agent1 --write user:alice --read user:alice --file principals.json
ANNEX_MCP_KEY=<key printed above> annex mcp --path ./db --principals principals.json
annex mcp --print-descriptors     # the eight tools and their pinned digest
```

Add `--read-only` to refuse writes, and `--embedder hash` if the agent sends only
text (hashing gives lexical overlap, not semantic similarity). The tool list is
fixed and digest-pinned; see [SECURITY.md](SECURITY.md#mcp-server).

## Measured performance

20,000 clustered 128-dimensional vectors, 200 queries, *k* = 10,
single-threaded, recall scored against exact brute force on the same data.
[Full method and results](docs/BENCHMARKS.md) · raw output in
[`benchmarks/`](benchmarks).

<p align="center">
  <img src="docs/assets/benchmarks.png" alt="Two charts. Left: recall at 10 against queries per second, showing HNSW from ef=32 at 0.977 recall and 1825 queries per second up to ef=256 at 0.997 recall and 329 queries per second, with the exact flat scan marked at 1.000 recall and 398 queries per second. Right: Rust speedup over NumPy per operation, showing gathers of 8 and 16 rows and top-10 selection above 1x and routed to Rust, while larger gathers and the full scan fall below 1x and stay on NumPy." width="940">
</p>

| Configuration | recall@10 | queries/sec | p50 | vector memory |
|---|---:|---:|---:|---:|
| `flat` (exact ground truth) | 1.000 | 398 | 2.47 ms | 10.2 MB |
| `hnsw ef=32` | 0.977 | **1825** | 0.50 ms | 10.2 MB |
| `hnsw ef=64` | 0.987 | 1180 | 0.82 ms | 10.2 MB |
| `hnsw ef=128` | 0.994 | 636 | 1.54 ms | 10.2 MB |
| `hnsw ef=256` | 0.997 | 329 | 3.02 ms | 10.2 MB |
| `hnsw+pq` (reranked on originals) | 0.986 | 114 | 8.69 ms | 10.9 MB |
| `hnsw+pq` (codes only) | 0.636 | 108 | 8.93 ms | **0.6 MB** |

Three results worth reading twice:

1. **`ef` is a clean, monotone dial.** 0.977 → 0.997 recall costs 5.5× the
   latency, and recall saturates long before latency does — which is why `ef` is
   a per-query argument, not just a collection setting.
2. **The exact scan really does win on small collections.** At n = 4,000 a flat
   BLAS scan beats the graph outright, both at perfect recall. That crossover is
   the entire justification for having a query planner
   ([ADR-0004](docs/adr/0004-cost-based-planner.md)).
3. **The Rust kernel wins in the opposite place from where you would guess.**
   NumPy's dense scan is a BLAS `sgemv` and beats scalar Rust by 12×. But for
   the 16–32 neighbours an HNSW expansion actually touches, Rust is ~2× faster
   because it never allocates the temporary. So the kernel takes gathers under
   48 keys and top-k, and leaves the scan to BLAS — **+37% queries/second at
   `ef=128`, recall unchanged** ([ADR-0007](docs/adr/0007-rust-kernel-scope.md)).
   This was measured before round 14. Since then every score is one canonical
   float64 value and the kernel's SIMD pass only picks candidates for it, so the
   split described here no longer applies; see
   [`RESULTS.md`](benchmarks/experiments/RESULTS.md), R17.

## The tests are the specification

```console
$ make test
1272 passed, 23 skipped

$ make kernel-test
running 21 tests ... test result: ok. 21 passed; 0 failed
```

Correctness claims here are executable. "HNSW recall is high" is a test that
measures recall against exact ground truth. "A torn write cannot corrupt the
database" is a test that appends garbage to a live WAL and reopens it. "A
minority partition cannot commit" is a test that partitions a simulated
five-node cluster.

| | |
|---|---:|
| Python tests | 249 |
| Rust tests | 15 |
| Line coverage (gated at 80% in CI) | 90% |
| mypy errors | 0 |
| ruff violations | 0 |
| Runtime dependencies (core) | 1 |
| Lines of engine / lines of tests | 5,362 / 1,962 |

## Documentation

| Document | What is in it |
|---|---|
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | Layer-by-layer design, data flow, failure model |
| [ALGORITHMS.md](docs/ALGORITHMS.md) | HNSW, PQ, BM25, RRF, the planner cost model and Raft — with the maths |
| [STORAGE.md](docs/STORAGE.md) | On-disk formats, durability guarantees, recovery procedure |
| [BENCHMARKS.md](docs/BENCHMARKS.md) | Method, results, and how to reproduce them |
| [TECH_STACK.md](docs/TECH_STACK.md) | Every dependency, and why it is there |
| [DEVELOPMENT.md](docs/DEVELOPMENT.md) | Repo map, what is committed vs. local, how to debug a result |
| [PROGRESS.md](docs/PROGRESS.md) | Dated log of what was built and what it taught |
| [ROADMAP.md](docs/ROADMAP.md) | What a production version needs next |
| [adr/](docs/adr/) | The eight decisions that would be expensive to reverse |
| [annex-project-page.html](docs/annex-project-page.html) | The build sheet: phases, status, measured results |

Governance lives in [GOVERNANCE.md](GOVERNANCE.md),
[CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) and
[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

## Guarantees, and honest limits

**Guaranteed**

- An acknowledged write is in the WAL before it returns; a crash recovers to
  exactly that point, and a torn tail is detected by CRC and truncated.
- A reader is never failed by a writer, and a snapshot sees a consistent point in time. (On the native graph a search and a
  write take turns: see the limits below.)
- `flat` results are exact; HNSW recall is tunable via `ef` and *measured*
  against exact ground truth rather than assumed.
- Committed Raft entries survive leader changes — the commit rule is
  implemented, not approximated.

**Not claimed**

- This is Python plus a small Rust kernel. Query throughput is well below a
  SIMD C++ engine; the design and its testability are the artefact, not the
  constant factor.
- **Index construction is slower than the libraries on equal threads**: SIFT
  20,000 x 128 builds in 3.9 s one vector at a time and 0.56 s in bulk on 16
  threads, the same graph for any thread count (R50, R51). That is 2.3x
  hnswlib's time and 1.5x FAISS's on equal threads; what remains is the cost of
  the canonical float64 distance (limit L17 in `docs/PHASES.md`).
- Raft has no pre-vote, no leadership transfer and no read-index leases. Raft
  traffic carries the bearer key but is not encrypted: run it over TLS on a
  private network — see [SECURITY.md](SECURITY.md).
- One writer per collection. Searches on the native graph take turns (one lock guards the graph), so more reader threads
  do not add throughput, and a search beside a continuous writer takes milliseconds, not tenths of one (RESULTS R55, L30).

## Status

Phases 0–5 of the [eight-phase build plan](docs/PROGRESS.md) are complete;
Phase 6 (performance) is in progress. This is a personal engineering project,
not a product — see [MAINTAINERS.md](MAINTAINERS.md) for realistic response
times.

## Licence

[Apache-2.0](LICENSE).
