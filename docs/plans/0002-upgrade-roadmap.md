# Plan 0002: Upgrade roadmap

## Goals
Make ANNEX easier to plug into AI applications, safer, and measurably better on
recall, latency and memory, while keeping every part explainable. Each stage is
benchmarked before and after; nothing is claimed without a logged measurement.

## Protocol for every change
1. Research note in `docs/research/` if new external knowledge is involved.
2. Plan note here: goal, files touched, invariants, tests, risks.
3. Failing test first, then the change.
4. Run lint, types, tests (and clippy for kernel work) before committing.
5. One logical change per commit, with the real time it was made.
6. Append measurements to `logs/` (JSONL) and a short entry to `docs/PROGRESS.md`.
7. Record setbacks. Update the book chapter for the feature.

## Stages
| Stage | Work | Proof |
|---|---|---|
| 0 | Real datasets (SIFT1M, GloVe) and hnswlib/FAISS baselines | honest gap table, committed results |
| 1 | Filtered search: neighbour-of-neighbour expansion plus planner | recall vs selectivity curve, 0.1% to 50% |
| 2 | Memory: RaBitQ-style quantisation in the Rust kernel beside PQ | recall vs bytes per vector |
| 3 | Latency: batching and threads in the kernel | p50/p99 |
| 4 | AI integration: LangChain/LlamaIndex adapters, auth, tenant-safe filters | working example, adversarial filter tests |
| 5 | Raft deterministic simulation: seeded faults, invariants, linearizability | seeds run, invariants checked |
| side | Fusion re-test: RRF vs score averaging on a BEIR subset (may supersede ADR-0005) | nDCG@10 |

## Stage 0 detail
- Harness in `benchmarks/` that loads an ann-benchmarks HDF5 file (train, test, neighbours).
- Runs ANNEX, hnswlib and FAISS-HNSW at matched `M` and a sweep of `ef`.
- Records recall@10, queries per second (single thread), build time and memory.
- Subsamples where the machine cannot hold a full run; the subsample size is stated in every result.
- Output: `benchmarks/baseline-<dataset>.json` plus a table in `docs/BENCHMARKS.md`.

## Risks
- Download blocked or slow: fall back to a documented synthetic-but-clustered set and say so.
- Python-only ANNEX will be far slower than C++ libraries. That gap is the honest baseline, not a defect of the harness.
