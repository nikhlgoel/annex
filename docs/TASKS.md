# Task register

Every piece of work has an id `Tnnn`. Commits for a task start with its id, for example
`T033: supersede a record atomically`, so `git log --grep '^T033'` lists everything done for it.
`T000` is project housekeeping. Handover for a new session: `docs/HANDOVER.md`. Work committed before this register existed is mapped below by its
key commits.

Status: **done**, **active**, **next**, **open** (planned, not started), **blocked** (waiting on
something outside the project).

## Engine, framework and research

| Id | Task | Status | Key commits / where |
|---|---|---|---|
| T001 | Zero-trust audit of the proof-search correctness claim | done | `benchmarks/experiments/audit/` |
| T002 | Rust proof-search prototype, measured at 1M/10M with filters | done | `benchmarks/experiments/proofscan/` |
| T003 | High-dimensional and Matryoshka embeddings (768-3072-d) | done | RESULTS |
| T004 | Verify cited sources with web research | done | RESULTS |
| T005 | Design review of PROVE across use cases; revise to v3 | done | `docs/framework/PROVE.md` |
| T006 | Floating-point error bounds for proofs, stress-tested | done | RESULTS |
| T007 | Generative scenario fuzzing of the proof pipeline | done | `benchmarks/experiments/fuzz/` |
| T008 | AI-client hazards: embedding-space mismatch, silent filter failures | done | RESULTS |
| T009 | Model-check snapshots, erasure, caches, compaction, standing queries | done | RESULTS |
| T010 | Deployment hazard analysis and PROVE v4 | done | `855841a`, `c17b459` |
| T011 | Autotuner and cost model | done | `2ef56d6` |
| T012 | Cross-architecture determinism (x86, ARM, WASM) | done | `e754fe2`, `bcd0cd3` |
| T013 | Offline edge sync semantics, model-checked | done | `0c3b619` |
| T014 | Reproduce Black-Hole and MINJA attacks; test defences | done | `fe3eae1` |
| T015 | TLA+ specification; run TLC | done | all four configurations as expected: `docs/framework/tla/tlc-results.txt` |
| T016 | Multi-agent concurrency and MCP-client suite | done | `2aaadda` |
| T017 | Fix engine/API bugs found by the agent suite | done | `87ab4d8` |
| T018 | Erasure end to end | done | `87ab4d8`, `fe05e07` |
| T019 | Filter diagnostics, auth default, compare-and-set | done | `87ab4d8` |
| T020 | The book: data, diagrams, worked examples | done (ongoing per round) | `8a565ce` |
| T021 | Phase A4: kernels, any k, range, inner product | done | `7167179` to `2c834d7` |
| T022 | Security audit: exploits, loopholes, patches | active (standing) | `bdf7d55` to `fd19d43`, `f3f2c75` |
| T023 | Native inner-product bounds | done | `ec4279b`, `c087bc3`, `75fd892` |
| T024 | R20 authority-scoped memory: principals, scopes, provenance | done | `c872d2d` |
| T025 | MCP server with static, versioned descriptors | done | `34b0e70` |
| T026 | Per-principal budgets and quotas | done | `c79e996` |
| T027 | Search fast paths (array visibility, cached live view) | done | `d301a11` |
| T028 | Canonical scores and SIMD kernel, backend-independent results | done | `4e59b42` to `ccbdec8` |
| T029 | Boolean filters (`$or`, `$not`) answered from the index | done | `edba680` to `f37db20` |
| T030 | Regex differential campaign and parser fixes | done | `344149a`, `4168fae`, `f3f2c75` |
| T031 | Human-memory research and PROVE-M rules R22-R27 | done | `7ab32cf`, `93cdc57` |
| T032 | R22 source classes and R24 event time | done | `6c48a94` |
| T033 | R23 supersede, never overwrite | done | `2853969`, `835cac1`, `06fca21` |
| T034 | Round 14 write-up: RESULTS, PROVE, SECURITY, book | done | `2f437cd`, `4f3deb0`, `7aebc5b`, `d0a59b9` |
| T035 | R25 activation as a per-principal ranking prior | done | `9cb0ad7`, `b8fecff`, `6573ec4` |
| T036 | R26 neighbours arrive together (session expansion, capped groups) | done (measured, not adopted as a default) | RESULTS R19: loses to flat top-N at equal returned turns on LongMemEval-S; helps single-session questions only. A conditional or per-query form is open and untested |
| T037 | R27 revocable consolidation | open | |
| T038 | Fast-pass choice under load: BLAS threads versus single-threaded kernels | open | RESULTS R13 correction |
| T039 | NEON kernel tested on aarch64 (cross build plus qemu) | open | |
| T040 | Product quantisation bit-reproducible across thread counts | partly done | measured: on this machine (OpenBLAS 0.3.34) the trained codebooks, the codes and the ADC scores are bit-identical for 1 to 16 BLAS threads and for every batch shape (1 to 4,096 vectors), so the hazard in issue #33 is not reproduced here; guarded by `tests/test_pq_reproducible.py` (9 tests; the thread test is shown to fail when a thread-dependent step is injected). Open: the matrix products come from BLAS, so their bits belong to the machine; a difference between CPUs or BLAS builds needs another x86 and the ARM machine, and a fix would be a canonical (kernel) form of the PQ distances, at a cost to be measured |
| T041 | Per-scope version sequences (closes the write-volume side channel) | open | PROVE hazard register |
| T042 | Full texts of unverified research sources | active | four read (`46e06d5`, `003ec93`); the rest wait on files from the user: the list, with links and what each decides, is `docs/research/reading-list.md` (2026-12-04) |
| T043 | LongMemEval harness: measure memory rules on a public benchmark | done | harness, 14 tests and the full S run (470 questions): RESULTS R19, `benchmarks/experiments/longmemeval/`. Measures retrieval, and R24 and R26 only in part; R22, R23 and R25 need data the benchmark lacks. Metrics checked against the official script: 0 mismatches in 96,000 random comparisons |
| T044 | Single-writer lock: refuse a second `Database` opened on the same directory | done | `1a10e7d`, `fa6673b` | found in T035 review |
| T045 | Compaction deleted the live segment when two segment names collided in one millisecond; two crash tests depended on unbuffered stdout | done | RESULTS R18; found on the first run on a fast local machine |
| T046 | Getting-started and entry-point files brought up to date: repository name, counts measured on 2026-12-02, platform and Python notes, branch model, commit convention | done | README, CONTRIBUTING, `docs/DEVELOPMENT.md`, the book's setup page, metadata URLs |
| T047 | CI is red on the default branch | done | Clippy lint (`kernel/src/core.rs`, `as_chunks`); the 13 mypy errors (types and local names only, `memoryview[bool]` cast for the visibility bits; mypy 2.4.1 reports no issues in 53 files); ruff; the Pages deploy (`pages.yml` runs only when the repository is public); and the website demo check. The demo's planner was right and the claim wrong: padding with 2,400 documents passes the 2,000-document small-collection rule but the scan stays cheaper at ef = 64 until 14,907 documents (indexing 16,000 takes 22 s, so a bigger pad is not an option). The page gains an `ef = 8` option, where the graph wins at 2,440 documents, its copy and the README say so, and the CI check asserts both outcomes |
| T048 | Dependency bumps Dependabot proposed and that were closed unmerged (its branches were removed on 2026-12-02): actions/checkout 5 to 7, setup-python 6 to 7, upload-pages-artifact 3 to 5, configure-pages 5 to 6, softprops/action-gh-release 2 to 3; numpy >= 2.2.6, pydantic >= 2.14.1, httpx >= 0.28.1, rich >= 15.0.0; a dev-tooling group of four | open | Dependabot re-proposes against `main` on its schedule; judge each with CI, after T047 makes CI meaningful |
| T049 | The two benchmark issues re-measured (RESULTS R20): HNSW build 77.6 s for 20,000 x 128; PQ recall 0.986 with rerank, 0.636 codes only; PQ builds 301 s and 1,046 s | done | `benchmarks/results-n20000-d128-2026-12-03.txt`; the remaining work is in the public issues (#1, #8 and the PQ build time) |
| T050 | Making the repository public: audit of the full history, protection of `main`, `workbench` and release tags, security scanners, Actions limits, Pages, issue triage with 12 new structured issues, and a provenance record with third-party timestamps | done | `docs/PROVENANCE.md`, `SECURITY.md`; GitHub settings and rulesets (not stored in the repository) |
| T051 | The LICENSE file held only the short boilerplate, not the licence terms: replaced with the full Apache-2.0 text, and a NOTICE added | done | `LICENSE`, `NOTICE`; found while checking why GitHub could not recognise the licence |
| T052 | The project site: plain copy, current figures, a two-column hero, a short section on what sets the engine apart, a theme toggle | done | `site/index.html`, `site/styles.css`, `site/app.js`; checked at 1280 and 375 px, light and dark, no console errors |
| T053 | Where HNSW construction spends its time: 87% of the build is Python glue around 1.6 million tiny kernel calls; the Rust arithmetic is 13% (RESULTS R21) | done | `benchmarks/experiments/perf/profile_hnsw.py`; basis for the native-graph proposal in the public issues |
| T054 | The HNSW graph in the Rust kernel (ADR 0009): a native `HnswGraph` equal to the Python graph, 8.2x faster to build and about 6x faster to query at identical recall | done | `kernel/src/graph.rs`, `src/annex/index/hnsw_native.py`, `tests/test_native_graph.py`; RESULTS R22; issues #42 and #1. Open: same-data comparison with hnswlib and FAISS, SIMD construction distance, bitset filters in the traversal, PQ spaces |
| T055 | Annex's HNSW against hnswlib and FAISS on the same data (RESULTS R23): queries at 0.43x hnswlib's speed (target met), build 4.4x slower (target missed); and the scan-versus-graph crossover has moved to about 1,500 vectors; the engine's planner, measured end to end, still picks the faster strategy in 17 of 20 cases, so its constants stay (a first reading, that it was stale, came from the website demo's older model and was corrected) | done | `perf/compare_hnsw_libs.py`, `perf/crossover.py`, `perf/planner_probe.py`; the small planner misses and the build gap are public issues |
| T056 | The native graph computes each batch of neighbour distances in one canonical gather (same bits, graph unchanged): build 9.52 s to 8.24 s and ef 32 queries 11,753 to 16,185 per second in an alternating old-against-new run (RESULTS R24); against hnswlib the build is still 4.0x slower (target 3x), the query target stays met; the planner is right in 18 of 20 cases; an insert makes 5,627 distance evaluations at 72 ns | done | `kernel/src/graph.rs`; `perf/batched-gather-ab-2026-12-03.txt`, `perf/compare-hnsw-libs-batched-2026-12-03.txt`, `perf/crossover-batched-2026-12-03.txt`, `perf/planner-probe-batched-2026-12-03.txt`, `perf/distances_per_insert.py`. Next lever: AVX2 canonical gather (8x8 register transpose, same bits), then the fixed-lane float32 construction distance (ADR 0009 decision (b)) |
| T057 | The canonical gather in AVX2 (a widening load, 4x4 float64 transposes, two groups of eight rows per call, no FMA; the bits are the scalar chain's and a graph built with it has the same digest): build 8.37 s to 5.98 s (-29%) and ef 64 queries +30% in an alternating run; against hnswlib the build is now 2.84x slower in two same-run comparisons (the target, 3x, is met) and queries 1.8x to 1.9x slower; a prefetch experiment was rejected (RESULTS R25) | done | `kernel/src/core.rs` (`avx2::canon_groups`, 4 new unit tests, 5 deliberate mistakes caught); `perf/avx2-gather-ab-2026-12-04.txt`, `perf/gather-micro-2026-12-04.txt`, `perf/prefetch-ab-2026-12-04.txt`, `perf/compare-hnsw-libs-avx2-2026-12-04.txt`, `perf/graph_digest.py`, `perf/gather_micro.py`. Next: profile the graph code around the distance (heaps, visited set, neighbour heuristic); decision (b) stays deferred |
| T058 | Profile the graph build (RESULTS R26): cycle counters behind `--features prof` and `graph::tests::profile`; gathers are 57% of a build and neighbour selection alone does 54% of the distances; one interleaved AVX2 pass over as many groups as a batch needs takes 4% to 7% off the build and 3% to 8% off queries; two ideas (an early exit in neighbour selection, FMA with a broadcast query) were tested or sized and rejected | done | `kernel/src/graph.rs` (profiler), `kernel/src/core.rs` (`avx2_block`, `MAX_GROUPS`); `perf/graph-profile-2026-12-04.txt`, `perf/variable-groups-ab-2026-12-04.txt`, `perf/fma-broadcast-rejected-2026-12-04.txt`, `perf/export_profile_data.py`. Next, if wanted: the beam search's neighbour-list lookup (15% of a build) |
| T059 | The beam search's neighbour-list lookup (RESULTS R27): the guess that two dependent pointers were the cost was wrong (the lookup is 3% of a build); the cost was a mispredicted branch and an allocation per expansion in the unvisited filter, replaced by a branch-free write into a reused buffer: same graph, build 7% to 15% faster and ef 64 queries 12% to 21% faster in an alternating run | done | `kernel/src/graph.rs` (`search_layer`); `perf/fresh-filter-ab-2026-12-04.txt`, `perf/graph-profile-after-filter-2026-12-04.txt`. Next, if wanted: the other small allocations and clones around the gather (`select_neighbors`, `add`), each measured first |
| T060 | PyO3 and rust-numpy 0.23 to 0.30 (RESULTS R28): clears the three Dependabot advisories, builds on Python 3.14 without the forward-compatibility variable; one source change (`allow_threads` to `detach`); tests, graph digest and speed unchanged | done | `kernel/Cargo.toml`, `kernel/Cargo.lock`, `kernel/src/lib.rs`; `perf/pyo3-30-ab-2026-12-04.txt` |
| T061 | Prefetch the neighbour list of the next candidate during the gather (RESULTS R29): build 3% to 5% faster in every round of an alternating run, same graph; queries not claimed. What is left outside the gathers is a few percent each | done | `kernel/src/graph.rs` (`search_layer`); `perf/prefetch-list-ab-2026-12-04.txt` |
| T062 | Planner small misses (RESULTS R30, issue #43): a measured grid and a replaying fit (`planner_grid.py`, `planner_fit.py`), refit on one grid and checked on a holdout: wrong 4 of 42 and 6 of 35 before, 1 of 42 and 1 of 35 after; shipped `small_collection_threshold` 500 and `graph_factor` 0.5; end to end 20 of 20 right (was 18 of 20); 3 new tests | done | `src/annex/query/planner.py`, `tests/test_fusion_planner.py`, `docs/ALGORITHMS.md`; `perf/planner-grid*.jsonl`, `perf/planner-fit-2026-12-04.txt`, `perf/planner-probe-r30-2026-12-04.txt` |
| T063 | Filtered search against hnswlib and FAISS (RESULTS R31) found that a broad range filter (50%) costs Annex 0.59 ms where the libraries need 0.07 to 0.11 ms; one cause fixed: the planner's selectivity for a single numeric range is now an exact count from the payload index, not a 256-version sample evaluated on every query (the old estimate was 0.37 for a true 0.4): 22% to 29% faster, test fails on the old code | partly done | `src/annex/db.py`, `src/annex/query/payload.py`, `tests/test_collection.py`; `perf/compare_filtered.py`, `perf/broad-range-filter-2026-12-04.txt`. Open: the 293 predicate callbacks a search (a mask for broad ranges; needs the sorted list as an array kept current under writes) |
