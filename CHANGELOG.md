# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html) — with the pre-1.0
caveat that minor versions may break APIs, and this file will say so when they
do.

## [Unreleased]

### Faster filters and quantised collections

- Filtered search with ranges, `$or`, `$not`, `$ne` and `$nin` is up to 25x faster; answers are unchanged.
- With the native kernel, product-quantised collections build 7x to 10x faster; results are identical.

### Durability on macOS
- Every `fsync` is now followed by `F_FULLFSYNC`: on macOS `fsync` alone leaves data in the drive's cache, which a
  power cut loses. Writes that sync are slower there (Apple M2, internal drive): a synced upsert 0.06 ms to 2.7 ms, a
  one-write transaction 0.3 ms to 10 ms, a close that saves the graph 1 ms to 20 ms. Unsynced upserts are unchanged.

### Speed
- On AArch64 the 8-bit walk (`s5` builds) prefetches, as it does on x86-64: up to 1.23x faster searches at 768
  dimensions (Apple M2), no change at 128. No answer changes.
- New opt-in `ANNEX_WALK=codes` (kernel built with the `s5` feature), for L2 and cosine collections of 32 dimensions or
  more: the HNSW graph is walked on 8-bit codes and what it returns is rescored exactly, so scores are unchanged but the
  answers may differ from the default walk (recall within 0.0013 on 100,000 SIFT vectors and 180,000 text
  embeddings, within 0.015 over 300 random data shapes). That is measured, not guaranteed: data built so that many
  rows differ in distance by less than the code error can lose all recall at a low `ef`. Searches and batch builds
  are faster; see docs/LIMITS.md L73.
- `search` and `search_many` do less Python work per query, and `search_many` on the native graph is up to 1.37x
  faster on 16 threads. No answer changes.

- Reopening a collection loads its saved HNSW graph instead of building it again (100,000 x 128: 3.1 s against
  17.9 s). A MAC key for that file is kept outside the database, in `~/.local/state/annex/graph.key`;
  `ANNEX_GRAPH_KEY` moves it and `ANNEX_GRAPH_KEY=0` turns the saved graph off.

- With the native kernel, filtered and exact search choose their candidates in it (up to 1.4x on filtered queries at
  100,000 rows; a full scan is limited by memory and barely changes). No answer changes.

- Without the native kernel the HNSW graph builds over twice as fast; links and answers are unchanged.

- Text search beside a writer is much faster (lock held, 50,000 documents: 8.5 ms to 0.6 ms); scores are unchanged.

- Product-quantised collections build 2x to 7x faster, with identical results.

- Filtered queries, and searches while writes continue, do less work per query; answers are unchanged.

### Certificates
- Certificates are now `annex-certificate/2` (coverage and recall reports too): verification no longer depends on the
  verifying Python's Unicode version. Version 1 is still verified; update copies of the standalone verifier.
- `compact=True` works with `search(bundle=True)` and over HTTP.

### Security
- A database directory or saved index received from someone else (a backup, a copy, an archive) can no longer make ANNEX
  destroy files outside it, publish your files with it, or hang it. A link or junction inside it is never written
  through; a linked collection is refused unless `ANNEX_ALLOW_LINKED_COLLECTIONS=1` (a linked database root still
  works); named pipes are refused; files are never cut in place; a manifest may only name its own segments.
- Cluster: each node can have its own Ed25519 key, so a message is accepted only from the node it names and cannot be
  replayed (see "Node keys" in SECURITY.md). A node that was cut off no longer deposes a healthy leader (pre-vote).
- **A derived record is tied only to what its writer read.** Every `derived_from` entry names the `version` that was
  read, or `"new"` for a record the same request writes: an entry without a version is refused (400), a version that is
  no longer current is a conflict (409), and `promote` takes an optional `version` too. Before, a tenant who could rewrite
  a shared note could tie someone else's later summary to a record of its own, or make a summary outlive the erasure of
  its real source. A hit's provenance has a new field, `hidden_sources`.
- A certificate, proof bundle and verify report no longer show a scoped caller how much other scopes write: rows are
  numbered by record version and `snapshot` is an opaque number (`"numbering": "scope"`), with the insertion order, which
  breaks ties, signed beside them. Scoped callers can no longer verify certificates issued to them before this change.

### Changed
- Import: a new collection is imported all or nothing (`--no-atomic` keeps the batch-by-batch behaviour, `--atomic`
  makes an import into an existing collection one transaction). For an id the source gives twice the last row wins
  (`--on-duplicate last|first|error`).
- A log or erasure journal that was damaged or shortened after a clean close is now refused instead of being read as a
  torn write (`ANNEX_ACCEPT_LOG_LOSS=1` opens a damaged log with what is still readable).
- An erasure during which the vector graph fails raises and gives no receipt; the documents are still removed.
- Certifying a scope again no longer reads and hashes it again (about 4 ms instead of 135 ms for a hybrid query over
  20,000 rows); certificates are byte for byte the same.

### Fixed
- A range filter's cached mask could be built across an index rebuild and silently hide rows until the next write.
- `strict` scoped searches with `as_of` or `time_from` are no longer refused because of the engine's own clauses.
- A use whose disk write failed is not counted; `history` follows a correction link only when the other record points back.
- numpy `float32` filter values no longer miss rows; `$nin` with a set no longer rejects list values; `strict` accepts
  boolean-number and numpy comparisons that match; a metadata key containing a dot is now named as unfilterable.
- A closed or foreign snapshot, a filter that is not an object, and malformed `ef`, `oversample`, `rrf_k` or `weights`
  raise `QueryError`; the recall report checker rejects non-integer counts instead of crashing or truncating them.
- **Every row stays within reach of the graph search**: layer 0 holds a spanning tree that pruning never cuts, and rows
  with identical vectors share one node, so copies no longer trap a search. Needs the matching `annex-kernel`.
- Durability: keeping only a collection object no longer drops the database lock; a missing manifest is refused instead
  of destroying the segments; an interrupted write or index rebuild leaves nothing half done; a close that fails closes
  every collection before releasing the lock; dropping a collection is one rename and cannot come back half deleted.
- A batch cut off by a crash before it committed could be committed by the next batch and reappear after a restart.
- Routine flush and compaction no longer zero a file that a hard-link backup still names; dropping a collection and
  cutting the log now zero what they discard.
- The standalone verifier checks the order of equal distances and text scores as `Collection.verify` does, and both
  refuse a certificate that does not state its filter or whose `returned` count is wrong.
- FAISS import keeps an `IndexIDMap`'s and an IVF index's own ids; a metric other than L2 or inner product is no longer
  read as L2.
- `cargo test` no longer fails to link; building the kernel wheel needs maturin 1.9.4 or newer.
- HTTP: a request body nested too deeply to parse is refused with `{"error": "ValidationError"}` like other
  bad requests (Python 3.10 and 3.11 reach that limit after a few hundred levels of filter).
- `max_k` bounds the records a search with `prior_weight` ranks, not only those it returns.
- In a scope with records older than per-scope version numbers, a new version can no longer show the number of an old one.

### Repository
- The repository holds the project only: code, tests, user documentation and the legal files. Research notes, raw
  benchmark outputs and working records are kept outside it; record numbers such as R22 or L17 refer to those.

### Added
- `annex kernel` says which backend is active and why; `--bench` compares it with the pure-Python path (#9).
- MCP tool `memory_search_many`: up to 100 searches on one snapshot, scoped like single searches (#50).
- `export_proof_bundle(..., compact=True)`: vectors as base64 float32, about a quarter of the size.
- CI tests Python 3.14.
- **Erasure reaches derived records.** An `inferred` or `summarised` record can name what it was made from (`derived_from`, over the library, HTTP and MCP; tool descriptor version 6), and the version it read of each. It stores the ids of everything behind it, so erasing a source erases it even after the records in between were deleted, rewritten or compacted away, in any scope, and again when an older backup is restored. Copies of promoted copies go too, and the use log forgets erased records after a restart. These ids cannot be used in a filter. The receipt says how many records went (`derived_records_erased`). Only declared links are followed. A record may be made from at most 1,000 others, one batch stores at most 100,000 such links, and a batch may not derive from a record it writes twice.
- Fixed: a crash while a backup was being restored with `erasures=` could leave the erased records in place on the next open (T127).
- Fixed, native index used directly: NaN rows no longer panic the kernel; a search during an overwrite no longer follows the row's old 8-bit code; a vector of the wrong shape is refused instead of being broadcast across the row (T126).
- **Closed preview.** `docs/PREVIEW.md` says what ANNEX is for, what it lacks and how to try it in a sandbox;
  `examples/quickstart.py` is a five-minute tour (hybrid search with its plan, a certified answer and a forged one,
  a snapshot, an erasure receipt); a *Preview feedback* issue template.
- **One kernel wheel per platform.** `annex-kernel` is built against the stable ABI (`abi3-py310`), so one wheel serves
  Python 3.10 and every later version. The release workflow builds it for Linux (x86-64 and aarch64, in the manylinux
  container), macOS (arm64) and Windows, installs the wheels into clean environments on Python 3.10, 3.12 and 3.13, runs the
  quickstart, and only then publishes, with a `SHA256SUMS` file. The Dockerfile builds the kernel into the image; CI builds
  and runs the image. CI also tests Python 3.13.
- `make test-nokernel` runs the suite as CI's Python 3.10 to 3.12 jobs do, with no native kernel; `make check` includes it.
- **Native Windows** runs the test suite without the kernel (RESULTS R53); CI has an informational Windows job.

- **Searches run side by side.** The kernel's graph lock is now a reader/writer lock that serves a waiting writer first; searches share it, so throughput rises with threads (1.45x at two, RESULTS R58) instead of falling; answers are bit-identical.
- `annex recall-report` / `annex recall-check` and `annex.recall.recall_report`: the recall of the graph search on your own queries, measured against the engine's certified exact answer on one snapshot, with a bootstrap interval, per-query counts and a signature; the checker recomputes the numbers and can repeat the measurement (L48, T111).
- `annex coverage NAME` / `annex.coverage.graph_coverage`: checks that the graph contains and can reach every visible row and names the rows it cannot (L49, T114).
- Fixed: an interrupt during an erasure or rebuild could leave the bookkeeping that protects lock-free readers stuck (T122).
- Fixed: a fresh codes-only PQ collection (`keep_originals=False`) refused its second write and failed searches until reopened (T121).
- `annex.coverage.repair_graph`: reinserts visible rows that no graph walk can reach (found after erasures, and in some fresh builds at small `M`). Explicit and in-process only (a reopen rebuilds the graph); rows, vectors and certificates are unchanged (L53, T120).
- Experimental, off by default: cargo feature `s5` in the kernel, a lossless 8-bit skip of exact distances in the layer-0 walk; identical results, 26 to 31% faster at 384 dimensions and 6 to 9% at 128 (R61, T112). Not used by the Python engine.
- With that kernel, `ANNEX_S5=1` makes collections use the skip: the graph keeps and erases its own codes. Same answers; about 1.1 to 1.4x query speed at 384 dimensions and no measurable change at 128 (RESULTS R69).
- `POST /v1/collections/{name}/search_many` (open servers; with a principals file every query is scoped like a single search and charged to the request budget, L45, T110) and `annex query-many`.
- `search_many(..., threads=)` runs the whole batch on the kernel's threads in one call with the interpreter lock released (1.3 to 1.9x a loop of `search()`; still slower than hnswlib, RESULTS R60). The kernel now refuses a matrix that is not C-contiguous instead of reading its columns as rows.
- `Collection.search_many(vectors, k=...)`: search a whole batch on one snapshot with one plan; row `i` equals `search(vectors[i])` exactly and costs 21 to 24% less in Python overhead (RESULTS R56).

### Fixed (lock and security audit, RESULTS R57)
- Deletes, erasures and `mark_used` now count against a principal's `write_records_per_minute` (L38, T105).
- The signing key file is created atomically (two servers starting at once no longer fail one), is not read through a symlink, and its owner is checked on POSIX (L39, T104).
- Windows device names (`con`, `nul`, `com1`, ...) are refused as collection names (L40, T103).
- A search on a snapshot returned no hits when newer copies of the query's vector had crowded the graph (RESULTS R59, T101).
- New database, collection and data directories are created owner-only (0700) instead of with the process umask (L36, T099).
- Every file the engine creates is owner-only (0600) whatever the umask, and opening a database directory that group or others can reach logs a warning (L36, T109).
- Verifying a certificate or exporting a proof bundle no longer holds the collection lock while it evaluates the certificate's filter and reads every vector (L31, T107).
- One collection can no longer take every worker thread of the HTTP server (503 beyond a share, `ANNEX_MAX_INFLIGHT_PER_COLLECTION`), and `/health` answers when every worker is busy (L32, T108).
- A collection name differing only in case no longer opens a second collection on the same files (case-insensitive filesystems); a collection kept after its database closed can no longer write into the directory; erasure no longer races promotion; a scoped erasure receipt no longer shows other tenants' activity; the `$regex` budget is per query; promotions count against the write rate; `annex principal new` no longer follows a planted temporary file; abandoned snapshots no longer block vacuum for the process; the signing key set while a collection opens reaches it; promote and supersede no longer return 500 when an erasure lands between the write and the read-back. New: `docs/CONCURRENCY.md` (every lock, the order, the rules).

### Corrected (RESULTS R55)
- The documentation said readers scale freely and never block writers. On the native graph searches take turns (one lock), more reader threads do not raise throughput, and a search beside a continuous writer takes 1 to 5 ms. Measured, stated in README, ARCHITECTURE and PREVIEW, and registered as L30.

### Fixed (importers, review and Windows, RESULTS R53)
- Importers: JSONL is streamed; a damaged `.npy`/`.npz` is a clear `ValueError` on every platform; hnswlib and FAISS files are checked before use.
- `rebuild_index` no longer drops versions a snapshot still pins; `erase` of an id with a lone surrogate is refused cleanly.
- Cluster: a command no replica can apply is refused at the leader before it is appended (a malformed one used to be appended and stall replication); a wrong-dimension upsert is skipped alike by every replica.
- A database lock error shows the path as written; the lock is retried briefly on Windows.

### Fixed (hunt of 2026-12-15, RESULTS R52)
- Reopening a cosine collection changed stored vector bits (and with them scores and certificates made before the restart).
- A graph overwrite or purge could leave a link to a level the node had left.
- Malformed or very deeply nested filters, creating a collection that exists with another dimension, a hostile Raft message
  and many bad command lines gave a 5xx or a Python traceback; they now give a 4xx or one `error:` line. Creating an existing
  collection with a different configuration is a 409.
- The library certificate verifier accepted a wrong answer whose distance fell inside its rounding window; numeric fields of a
  certificate are checked for type; a filter holding NaN, an infinity or a NumPy value no longer crashes signing.
- One bad write (a lone surrogate in an id, text or metadata) no longer breaks the collection; a write that fails on a full
  disk is not present after a restart; erasure and writes log before they change memory; a crash while shredding a log can no
  longer leave a store that will not open; cosine vectors with a tiny or overflowing norm are refused.
- Searches no longer fail or read torn statistics when a delete, vacuum, erase or write runs beside them.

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
build plan complete.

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
