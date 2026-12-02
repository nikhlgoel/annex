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
| T040 | Product quantisation bit-reproducible across thread counts | open | |
| T041 | Per-scope version sequences (closes the write-volume side channel) | open | PROVE hazard register |
| T042 | Full texts of unverified research sources | active | four read (`46e06d5`, `003ec93`); the rest wait on files from the user |
| T043 | LongMemEval harness: measure memory rules on a public benchmark | done | harness, 14 tests and the full S run (470 questions): RESULTS R19, `benchmarks/experiments/longmemeval/`. Measures retrieval, and R24 and R26 only in part; R22, R23 and R25 need data the benchmark lacks. Not yet checked against the official metric script |
| T044 | Single-writer lock: refuse a second `Database` opened on the same directory | done | `1a10e7d`, `fa6673b` | found in T035 review |
| T045 | Compaction deleted the live segment when two segment names collided in one millisecond; two crash tests depended on unbuffered stdout | done | RESULTS R18; found on the first run on a fast local machine |
| T046 | Getting-started and entry-point files brought up to date: repository name, counts measured on 2026-12-02, platform and Python notes, branch model, commit convention | done | README, CONTRIBUTING, `docs/DEVELOPMENT.md`, the book's setup page, metadata URLs |
| T047 | CI is red on the default branch | active | Fixed 2026-12-02: the clippy lint (`kernel/src/core.rs`, `as_chunks`; 21 Rust tests and 326 Python kernel, canonical-score and index tests pass), the ruff findings in the LongMemEval harness, and the Pages deploy failing on a private repository (`pages.yml` now runs only when the repository is public). **Open:** 13 mypy errors in `db.py`, `authority.py`, `mcp.py`, `activation.py`, `safe_regex.py`, `space.py`, `server/app.py` (mypy 2.4.1, numpy 2.5.5); and the website demo check, whose root cause is a wrong claim, not a wrong planner: padding the demo with 2,400 documents does not cross the planner's threshold (the JS planner mirrors the Python one; with ef = 64 the scan stays cheaper until about 14,500 documents: scan cost 203 against graph cost 1,008 at 2,440). Decide what the demo should show (a larger pad, a lower demo ef, or corrected copy in `site/index.html`, the README and the CI check) |
| T048 | Dependency bumps Dependabot proposed and that were closed unmerged (its branches were removed on 2026-12-02): actions/checkout 5 to 7, setup-python 6 to 7, upload-pages-artifact 3 to 5, configure-pages 5 to 6, softprops/action-gh-release 2 to 3; numpy >= 2.2.6, pydantic >= 2.14.1, httpx >= 0.28.1, rich >= 15.0.0; a dev-tooling group of four | open | Dependabot re-proposes against `main` on its schedule; judge each with CI, after T047 makes CI meaningful |
