# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html) — with the pre-1.0
caveat that minor versions may break APIs, and this file will say so when they
do.

## [Unreleased]

### Changed
- Every score the engine returns is now one canonical float64 value (sequential sum in index
  order, no FMA), identical with and without `annex-kernel`, on any CPU, instruction set or thread
  count and however many candidates a query had. Exact search is two-stage: a fast pass, a
  rigorous error bound, canonical re-scoring of the surviving candidates, ties broken by key.
  `annex-kernel` 0.2.0 (required for the native path) replaces `gather`/`scan` with `fast_scan`,
  `fast_gather`, `canon_gather` and `row_norms`, with AVX-512/AVX2/NEON dispatch. Scores differ
  from earlier releases in the last bits (they were float32); HNSW graphs are built from the
  canonical distances, so they no longer depend on the backend either.

### Added
- Filtered search: `filter_mode="acorn"` on HNSW, a lazily built equality and numeric-range
  payload index, and selectivity measured from the data instead of a fixed prior. Filtered
  queries on 20k vectors are 7-56x faster with recall unchanged; see `docs/BENCHMARKS.md`.
- `benchmarks/baseline_sift.py`, `filtered_search.py` and `filtered_e2e.py`; `logs/bench.jsonl`.
- Rust kernel (`annex-kernel`, PyO3) providing allocation-free gather and
  bounded top-k selection; optional at runtime, with a NumPy fallback that is
  required to be numerically identical (#12).
- `annex.kernel` backend dispatcher, `kernel.info()` in `Collection.stats()`,
  and `benchmarks/backend_compare.py` for A/B measurement.
- Project website under `site/`, deployed to GitHub Pages, including a
  browser-side port of the retrieval path and the query planner.
- Governance: `GOVERNANCE.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md`,
  `MAINTAINERS.md`, issue and pull request templates, CODEOWNERS, Dependabot.
- Architecture Decision Records under `docs/adr/`.

### Changed
- The planner prices exact scan, filtered traversal and acorn separately, accepts a measured
  selectivity, and reports all three costs in `SearchResult.plan`.
- Gathers of 48 keys or fewer are routed to the native kernel; larger gathers
  and full scans stay on NumPy, because BLAS wins there. The crossover was
  measured, not assumed — see `docs/BENCHMARKS.md`.

### Fixed
- CI failed on Python 3.12 because mypy was pinned to `python_version = "3.10"`
  while type-checking NumPy stubs that use 3.12 syntax (#11).
- `.coverage` was committed by accident and is now ignored (#10).

## [0.1.0] — 2026-09-08

First working engine. Phases 0 through 5 of the
[build plan](docs/annex-project-page.html) complete.

### Added
- **Storage**: write-ahead log with CRC32 framing and torn-tail truncation,
  immutable segments installed atomically, LSM memtable/flush/compaction,
  manifest-driven recovery.
- **Indexes**: HNSW with exponential level assignment, the Algorithm-4
  neighbour heuristic, bidirectional pruning, tombstoned deletes and
  predicate-filtered traversal; product quantisation with k-means++ codebooks,
  asymmetric and symmetric distance computation and exact reranking; a
  `VectorSpace` abstraction so one graph implementation serves both.
- **Concurrency**: MVCC versions with snapshot reads and horizon-based vacuum;
  optimistic transactions with first-committer-wins conflict detection.
- **Query**: metadata filter DSL compiled to closures, incremental BM25,
  reciprocal rank fusion, and a cost-based planner that returns its plan with
  every result.
- **Cluster**: Raft — leader election, log matching, the leader-completeness
  commit rule, log compaction with `InstallSnapshot`, one-at-a-time membership
  changes — as a pure tick-driven state machine, plus in-process and HTTP
  transports and a deterministic network simulator.
- **Surfaces**: FastAPI HTTP API, Typer CLI, Dockerfile, benchmark harness
  reporting recall@k against exact ground truth with p50/p95/p99 latency.

[Unreleased]: https://github.com/nikhlgoel/pythonPJ/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/nikhlgoel/pythonPJ/releases/tag/v0.1.0
