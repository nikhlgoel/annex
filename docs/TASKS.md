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
| T010 | Deployment hazard analysis and PROVE v4 | done | `8687eab`, `78e6827` |
| T011 | Autotuner and cost model | done | `288f960` |
| T012 | Cross-architecture determinism (x86, ARM, WASM) | done | `daf5d32`, `a21db2e` |
| T013 | Offline edge sync semantics, model-checked | done | `bc09d0f` |
| T014 | Reproduce Black-Hole and MINJA attacks; test defences | done | `380a02b` |
| T015 | TLA+ specification; run TLC | done | all four configurations as expected: `docs/framework/tla/tlc-results.txt` |
| T016 | Multi-agent concurrency and MCP-client suite | done | `3c20bc2` |
| T017 | Fix engine/API bugs found by the agent suite | done | `bf3f92b` |
| T018 | Erasure end to end | done | `bf3f92b`, `c75e9dd` |
| T019 | Filter diagnostics, auth default, compare-and-set | done | `bf3f92b` |
| T020 | The book: data, diagrams, worked examples | done (ongoing per round) | `daf23f1` |
| T021 | Phase A4: kernels, any k, range, inner product | done | `93c937a` to `09361b6` |
| T022 | Security audit: exploits, loopholes, patches | active (standing) | `685806c` to `484d372`, `a6757bc` |
| T023 | Native inner-product bounds | done | `37118da`, `be419aa`, `da8a5ff` |
| T024 | R20 authority-scoped memory: principals, scopes, provenance | done | `14d4bfb` |
| T025 | MCP server with static, versioned descriptors | done | `db4bb9b` |
| T026 | Per-principal budgets and quotas | done | `a1e4e56` |
| T027 | Search fast paths (array visibility, cached live view) | done | `eaa08cd` |
| T028 | Canonical scores and SIMD kernel, backend-independent results | done | `8c94dc0` to `45c5510` |
| T029 | Boolean filters (`$or`, `$not`) answered from the index | done | `4e50f12` to `cfccab4` |
| T030 | Regex differential campaign and parser fixes | done | `044980b`, `69a2e20`, `a6757bc` |
| T031 | Human-memory research and PROVE-M rules R22-R27 | done | `84962f2`, `9f90cb3` |
| T032 | R22 source classes and R24 event time | done | `1f967fb` |
| T033 | R23 supersede, never overwrite | done | `30c9725`, `98d566d`, `3ac42f8` |
| T034 | Round 14 write-up: RESULTS, PROVE, SECURITY, book | done | `26498c1`, `b9b3771`, `2a90507`, `845d7c9` |
| T035 | R25 activation as a per-principal ranking prior | done | `4532824`, `8450b8c`, `cb16a0e` |
| T036 | R26 neighbours arrive together (session expansion, capped groups) | open | |
| T037 | R27 revocable consolidation | open | |
| T038 | Fast-pass choice under load: BLAS threads versus single-threaded kernels | open | RESULTS R13 correction |
| T039 | NEON kernel tested on aarch64 (cross build plus qemu) | open | |
| T040 | Product quantisation bit-reproducible across thread counts | open | |
| T041 | Per-scope version sequences (closes the write-volume side channel) | open | PROVE hazard register |
| T042 | Full texts of unverified research sources | active | four read (`5329efc`, `cb8bbb1`); the rest wait on files from the user |
| T043 | LongMemEval harness: measure memory rules on a public benchmark | active | harness, tests and the R26 neighbour measurement built (`benchmarks/experiments/longmemeval/`); full S run and write-up pending |
| T044 | Single-writer lock: refuse a second `Database` opened on the same directory | done | `bdcb067`, `b979165` | found in T035 review |
| T045 | Compaction deleted the live segment when two segment names collided in one millisecond; two crash tests depended on unbuffered stdout | done | RESULTS R18; found on the first run on a fast local machine |
