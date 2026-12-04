# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html) — with the pre-1.0
caveat that minor versions may break APIs, and this file will say so when they
do.

## [Unreleased]

### Changed
- **Versions of scoped records are per scope.** A write that carries a `_scope` (every write through the authority layer) now
  gets that scope's own serial as its version (`_sv`, 1, 2, 3 ... counting only that scope's writes), which is what a read
  returns and what `if_version` compares. Before, versions came from one collection-wide sequence, so a tenant could read other
  tenants' write volume off the gaps (issue #34). A scoped HTTP upsert no longer returns the collection-wide `seq` (it is
  `null`). Records without a scope are unchanged. The serials are kept in `scope_versions.json` in the collection directory; a crash
  can skip up to 64 numbers of a scope but never repeats one. Records written before this change keep their old version number until
  they are rewritten.
- `annex-kernel` is built with PyO3 0.30 and rust-numpy 0.30 (it was 0.23). That clears the three PyO3 advisories
  Dependabot raised (an out-of-bounds read in list and tuple iterators, a missing `Sync` bound on closures, a buffer
  overflow in `PyString::from_object`; none of the affected APIs was used) and lets the kernel build on Python 3.14
  without `PYO3_USE_ABI3_FORWARD_COMPATIBILITY`. The only code change is `allow_threads` becoming `detach`. The
  differential tests and a graph digest are unchanged, and speed is the same (RESULTS R28).
- Every score the engine returns is now one canonical float64 value (sequential sum in index
  order, no FMA), identical with and without `annex-kernel`, on any CPU, instruction set or thread
  count and however many candidates a query had. Exact search is two-stage: a fast pass, a
  rigorous error bound, canonical re-scoring of the surviving candidates, ties broken by key.
  `annex-kernel` 0.2.0 (required for the native path) replaces `gather`/`scan` with `fast_scan`,
  `fast_gather`, `canon_gather` and `row_norms`, with AVX-512/AVX2/NEON dispatch. Scores differ
  from earlier releases in the last bits (they were float32); HNSW graphs are built from the
  canonical distances, so they no longer depend on the backend either. Cost: without the native
  kernel HNSW search is about 1.5 to 1.65 times slower than before; with it, HNSW is at its old
  speed and flat search about twice as fast, so install `annex-kernel` in production. All 18
  `engine_bench` digests are identical between the two backends (`benchmarks/experiments/RESULTS.md`, R17).
- `$or` and `$not` filters are answered from the payload index by set algebra, instead of running
  the Python predicate on every record. At 20,000 records an `$or` filter takes 0.64 ms instead of
  25.5 ms (flat) and 0.33 ms instead of 8.1 ms (HNSW). A complement is taken only of an exact set, so
  a `$not` cannot drop a matching record (R16).
- MCP tool descriptors are at `DESCRIPTOR_VERSION = 2` (new source-class and time arguments); the
  pinned digest changed with them.

### Added
- `annex-kernel` 0.3.0 contains the HNSW graph (`HnswGraph`, ADR 0009): `add`, `search`, `remove` and `purge`
  run in Rust with one call each, and a graph built there equals the Python graph neighbour list for neighbour
  list (22 differential tests). On 20,000 x 128 vectors the index builds in 6.0 s instead of 77.6 s and answers
  about 10 times faster at identical recall (RESULTS R22 and R24); the canonical distance runs in AVX2 when the
  machine has it (same bits, a further 29% off the build, which now takes 2.8 times hnswlib's time; R25). It is used automatically when the kernel is installed
  and the space is exact; `ANNEX_NATIVE_GRAPH=0` switches to the Python graph, which remains the reference and the
  fallback.
- Source classes (`observed`, `told`, `inferred`, `summarised`) on every record in a scoped
  collection and event time with a half-open range search (PROVE-M rules R22 and R24, library, HTTP
  and MCP). Unlabelled writes are `inferred`; `told` and `summarised` must be granted in the
  principals file (`annex principal new --sources`). Promotion never upgrades a class. In a seeded
  misinformation suite, 0 inferred or injected records were returned as `told` or `observed`.
- `docs/research/human-memory.md` (47 sources, with the claims that failed verification) and
  `docs/framework/MEMORY.md` (rules R22 to R27; only R22 and R24 are built).
- `benchmarks/experiments/security/regex_campaign.py`: a differential campaign of the `$regex`
  matcher against `re` (40,000 patterns, 0 mismatches).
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
- A compaction could delete the live segment. Segment files were named with a millisecond timestamp
  only; two compactions of the same segment count in one millisecond (possible on a fast machine)
  wrote the file the first had listed and then freed it, leaving the manifest naming a missing file.
  Names now carry a random suffix (T045).
- `$regex`: `a{٣}` (a non-ASCII digit) was read as `a{3}` where `re` treats it as literal text;
  `a{²}` made the filter compiler raise `ValueError`, which the HTTP API returned as a 500 instead of
  a 400; invalid and duplicate group names were accepted. Counts are now ASCII-only and every
  pattern is compiled by `re` first, so the accepted language never exceeds `re`'s.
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

[Unreleased]: https://github.com/nikhlgoel/annex/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/nikhlgoel/annex/releases/tag/v0.1.0
