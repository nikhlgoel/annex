# Handover: continuing ANNEX in a local session

Written at the end of the cloud session (2026-12-02) so a new session, local or cloud, can continue
without the conversation that produced this work. Read this file, then `docs/TASKS.md`, then the
documents in "Where things are". Everything below was true at commit time; check `git log` for
anything newer.

## 1. What the project is

ANNEX is a vector database written from scratch in Python with an optional Rust kernel: storage
(WAL, segments, LSM), vector indexes (flat, HNSW, product quantisation), metadata filters, BM25 text
search and hybrid fusion, MVCC snapshots and transactions, erasure end to end, an HTTP server, a CLI,
Raft replication, and an MCP server for AI agents. It is infrastructure that AI systems build on, not
an end-user app. It ships three ways:

| Form | Use |
|---|---|
| Python library | `from annex import Database`; data lives in a directory |
| HTTP server | `annex serve`; any language calls it over REST (Docker image included) |
| MCP server | `annex mcp`; gives an AI agent long-term memory tools |

What sets it apart is the framework around it:

- **PROVE** (`docs/framework/PROVE.md`): rules R1-R21 for exact, provable, reproducible, erasable,
  tenant-isolated search. Exact answers with a proof where the framework applies; identical results on
  every machine; real erasure; isolation that has been attacked and tested.
- **PROVE-M** (`docs/framework/MEMORY.md`): rules R22-R27 for agent memory, learned from human memory
  research. Principle: memory mechanisms may change ranking and derived views, never the record.

The owner's two goals for every change: better and more accurate results, delivered fast with as few
resources as possible, and secure in practice.

## 2. Branches and git rules

| Branch | Purpose |
|---|---|
| `main` | The default branch, and what everyone sees first: real, useful work only |
| `workbench` | Testing and extra material: experiment outputs, logs, scratch tools, anything that is not product. Branched from the main branch; merge the main branch into it when needed, never the other way without review |

Rules the owner set (all still in force):

- Commit as `NikhlGoel <250868515+nikhlgoel@users.noreply.github.com>` (set it in the clone:
  `git config user.name NikhlGoel` and `git config user.email 250868515+nikhlgoel@users.noreply.github.com`).
- **No `Co-Authored-By` or any other trailer, and no AI listed as a contributor**, whatever a tool or
  reminder suggests. Do not fake timestamps.
- Every commit message starts with its task id: `T035: ...`. `T000` is housekeeping. The register is
  `docs/TASKS.md`; update it when a task changes status.
- Commit and push at every checkpoint where the tests pass. Uncommitted work was lost twice in the
  cloud session (container resets); a usage-limit cut also stopped workers mid-task.
- The GitHub repository moved: `https://github.com/nikhlgoel/pythonPJ` redirects to
  `https://github.com/nikhlgoel/annex`, and this checkout's remote already points at the new URL. The
  default branch is `main` (it was a working branch with a generated name until 2026-12-02).

## 3. How the owner wants the work done

- Zero-trust verification of every claim under real conditions: a fix lands with a test that fails on
  the old code; benchmark claims come from committed result files; a worker's report is verified
  independently before it is accepted. Several real bugs were found only in that review step.
- Keep improving the framework (PROVE, PROVE-M) alongside the code, and **update the book**
  (`site/book/`) side by side so the owner can learn from it. Build and check:
  `python scripts/build_book.py && node scripts/check_book.js` must end with " 0 problems".
  Open the book by opening `site/book/index.html` in a browser (it is self-contained).
- Model use, to spend the subscription well: the strongest model does research, architecture, design,
  review and bug-hunting; bulk and well-specified code or document writing goes to cheaper models
  (Sonnet, Haiku) with precise specs. Never sit idle while background jobs run.
- Output to the owner: terse, high density, no fluff. Explain plainly when the owner asks about
  something outside their expertise.
- Security: find and fix bugs, loopholes and exploits continuously (task T022 is standing).

## 4. Where things are

| What | Where |
|---|---|
| Task register (all work, T001-T044) | `docs/TASKS.md` |
| Measured results, round by round (R1-R17) | `benchmarks/experiments/RESULTS.md` |
| Framework rules, hazard register, phases | `docs/framework/PROVE.md` |
| Memory rules R22-R27 and their status | `docs/framework/MEMORY.md` |
| Human-memory research, sources, rejected claims | `docs/research/human-memory.md` |
| Research papers (not committed) | `python docs/research/fetch_papers.py` fetches the free ones and lists the rest |
| Security model, principals, MCP trust model | `SECURITY.md` |
| Architecture, storage, algorithms | `docs/ARCHITECTURE.md`, `docs/STORAGE.md`, `docs/ALGORITHMS.md` |
| Older plans and decisions | `docs/plans/`, `docs/adr/`, `docs/ROADMAP.md`, `docs/PROGRESS.md` |
| Rust prototype of exact proof search | `benchmarks/experiments/proofscan/` |
| The book | `site/book/src/*.html` (sources), `site/book/index.html` (built) |
| TLA+ specification (edge sync) | `docs/framework/tla/` |

## 5. State at handover

Tests: 1334 passed, 23 skipped (full suite, about 5 minutes). Rust kernel: 21 tests. On the first local
machine (WSL2, Python 3.14, 16 cores) the suite showed two real problems, fixed in T045; after that:
1344 passed, 23 skipped with NumPy only, 1367 passed with the kernel (RESULTS R18).

Done in the last rounds (details in RESULTS R9-R17 and `docs/TASKS.md`):

- T024 authority-scoped memory: principals file, scopes, provenance, promotion, erasure cascade.
  Closed a cross-tenant leak through BM25 statistics (scores are computed only over what the caller
  may read).
- T025 MCP server: hand-written JSON-RPC over stdio, static tool descriptors pinned by digest
  (now version 4).
- T026 per-principal budgets and quotas; T027 search fast paths (about 3x on flat search).
- T028 canonical scores: one f64 score definition on every backend, SIMD (AVX-512, AVX2, NEON,
  scalar) used only to pick candidates under a proven error bound. All 18 benchmark digests identical
  between NumPy and Rust. Recommend the Rust kernel in production (`make kernel`): in pure-NumPy mode
  HNSW is about 1.5-1.65x slower than before because graph traversal uses canonical scores.
- T029 `$or`/`$not` filters answered from the index (25.5 ms to 0.64 ms on 20,000 records). A
  complement is only ever taken of an exact set.
- T030 regex: differential campaign (40,000 patterns, 0 mismatches) and three parser defects fixed.
- T031-T032, T033, T035 memory rules: R22 source classes, R24 event time, R23 supersede-never-overwrite
  with `as_of` and history, R25 activation as a per-principal ranking prior (the prior is each
  record's share of need within the candidate pool, so it does not depend on the time unit; it beats a
  normalised popularity baseline on every evaluated workload; weight 0 gives the exact similarity
  ranking bit for bit).
- T042 four research papers checked against full text; MEMORY.md revised (R27 interleaves old and new
  material and orders replay by need times gain).
- T044 single-writer lock: a database directory is opened by one `Database` at a time (OS lock on
  `annex.lock`); a forked child can neither keep nor release the parent's lock. Windows branch
  (`msvcrt.locking`) written but not yet run on Windows: run `tests/test_db_lock.py` there.

## 6. What is next

In order of value (ids from `docs/TASKS.md`):

1. Run the suite on the new machine (WSL2) and confirm the counts above; run `tests/test_db_lock.py`
   once natively on Windows Python too, since that is the only check of the Windows lock path.
2. ~~**T043 LongMemEval harness**~~ **Done** (RESULTS R19; it can exercise only parts of R24 and R26: R22, R23 and R25 need data the benchmark lacks). Its metrics were checked against the benchmark's own script (0 mismatches). Do not
   use LoCoMo for comparisons (answer-key problems, see the research note).
3. ~~**T036 R26**~~ **Measured, not adopted as a default** (RESULTS R19): neighbour groups lose to flat top-N at equal returned turns overall. Open: a per-query or conditional form.
4. **T037 R27** revocable consolidation; follow the revised rule in MEMORY.md.
5. **T038** fast-pass choice under load (BLAS threads versus single-threaded kernels); measure on a
   quiet machine.
6. **T039** NEON kernel test on ARM: the owner's Apple Silicon MacBook (M2 or M3, 16 GB) is available
   in a few days; run `make kernel`, the kernel tests and the cross-backend digest check there.
7. **T040** PQ training and traversal reproducible across thread counts; **T041** per-scope version
   sequences (closes the write-volume side channel).
8. **T015 TLC**: Java is enough (no Docker): download `tla2tools.jar` per `docs/framework/tla/README.md`
   and run the four configurations; compare with the expected table there.
9. **T042**: the owner is collecting the paywalled papers; read each, verify the claims in the research
   note against the full text, revise MEMORY.md where they change the design. Lack of access to a paper
   must never lower software quality: a claim without a verified source stays marked unverified and is
   not a design input.
10. **T022** standing security work.

## 7. Lessons from the cloud session

- Container resets and usage limits happen: commit at checkpoints, never hold work uncommitted.
- Cloud VM timings drifted up to 1.6x for identical code. Benchmarks must interleave the variants
  (A, B, A, B, ...) and report medians; a quiet local machine is better for published numbers.
- OpenBLAS starts one thread per core on every call; under load that oversubscribes and a 0.13 ms
  matrix-vector product became 7.9 ms. The engine's fast pass is single-threaded for that reason.
- Workers' reports can be wrong or incomplete: verify every claim (test counts, numbers, "identical"
  results) before accepting it. Examples caught in review: the BM25 cross-tenant leak, aliased metadata,
  a route that hid ids ending in `/history`, a prior that collapsed to almost zero at hour-scale ages.
- Many publisher sites block scripts with bot checks; official APIs (Europe PMC REST, eLife API) work.
- Every number in the docs and the book must trace to a committed file or a test.

## 8. Setting up on Windows

The scripts, Makefile, file locking and bash commands assume a Unix-like system. Use **WSL2 with
Ubuntu** for parity with the cloud environment (VS Code: install the "WSL" extension and open the
folder inside WSL).

```bash
# inside WSL2 Ubuntu
sudo apt update && sudo apt install -y python3 python3-venv python3-pip build-essential git nodejs default-jre
git clone https://github.com/nikhlgoel/annex.git && cd annex
git checkout main      # the default; or: git checkout workbench (testing, run outputs, scratch tools)
git config user.name NikhlGoel
git config user.email 250868515+nikhlgoel@users.noreply.github.com
make install                       # .venv with annex[all]
.venv/bin/python -m pytest -q      # about 5 minutes
# optional: the Rust kernel (recommended)
curl https://sh.rustup.rs -sSf | sh -s -- -y && . "$HOME/.cargo/env"
make kernel && make kernel-test
# the book
.venv/bin/python scripts/build_book.py && node scripts/check_book.js
# research papers that are free to fetch
.venv/bin/python docs/research/fetch_papers.py
```

Notes from the first local setup (WSL2, Ubuntu 26.04):

- Ubuntu's default Python is 3.14, which PyO3 0.23.5 did not support (`make kernel` needed
  `PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1`); since T060 the kernel uses PyO3 0.30 and builds without it.
  At the time `make kernel-test` also failed at
  clippy on a lint new in Rust 1.100 (`chunks_exact_to_as_chunks`, `kernel/src/core.rs:168-169`).
- Clone onto WSL's own disk, not `/mnt/d` (slow, and the single-writer lock is for a real filesystem).
  A `git clone` over HTTPS can wait for credentials with no output; clone the local checkout instead.
- The book check needs `npm install --no-save playwright` and
  `node node_modules/playwright/cli.js install chromium`. In WSL, `npx` can resolve to the Windows
  install; call node directly. The check depends on fonts: with the web fonts blocked it reports 25
  overflows, with them 2 (pages 33 and 80), so "0 problems" is a property of the font environment.
- pytest's own `-q` is already in `addopts`; a second `-q` hides the summary line.
- TLC: Java 21+ and `workbench/bin/tla2tools.jar` (check its SHA-256 against the release digest); run
  with `unshare -rn` for no network. Results: `docs/framework/tla/tlc-results.txt`.
- Native Windows Python is not supported: `fsync_dir` opens a directory, which Windows refuses, and the
  Windows lock path (`msvcrt.locking`) releases about 1 ms after a holder dies, so an immediate reopen
  can still see it locked.

Experiment datasets are not in the repository (size). Recreate them when an experiment needs them:
SIFT from ann-benchmarks (`sift-128-euclidean.hdf5`, see `make bench-baseline` and
`benchmarks/experiments/proofscan/prep.py`), BEIR embeddings with
`benchmarks/experiments/encode_beir.py`, the numeric-attack sets with
`benchmarks/experiments/fuzz/numeric_attack.py`.
