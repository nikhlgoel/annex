# PROVE v3: a proof-carrying memory engine for AI systems

- **Status**: Proposed, third revision (2026-10-27). A Rust prototype of the core exists in
  `benchmarks/experiments/proofscan/`; nothing is in the engine yet.
- **Supersedes**: v2 (commit `a192337`) and v1 (`bc83131`).
- **Evidence**: `benchmarks/experiments/RESULTS.md`, rounds 1-3. Every number here is measured there
  or cited; extrapolations are labelled.

## 0. In five lines

1. ANNEX answers vector queries **exactly, with a checkable proof**, by reading a few progressive bits
   per vector and only touching full vectors for the handful that bounds cannot rule out.
2. Measured end to end in Rust: SIFT 1M in **4.4 ms p50** on 4 cores; under filters 0.4-2.4 ms; 10M
   vectors in 87 ms; 1536-d OpenAI embeddings (154k) in 36 ms. **0 wrong answers in 1,490 independently
   verified queries; 0 invalid bounds in 8.2M checked.**
3. Proofs are affordable for scoped, filtered, write-heavy memory (per user, tenant or agent: up to about
   1-2M vectors at d ≤ 128, about 0.1-0.2M at d = 1536 on 4 cores). Beyond that, the contract routes to
   a calibrated mode. It is never silent about which it used.
4. The proof idea itself is prior art (VA-file 1998, EAHR 2026). Ours: progressive, data-adaptive
   resolution that reads **~4x fewer bytes** than the closest prior art, contracts with partial
   certificates, representation independence, memory semantics, and a verification-first build discipline.
5. Relevance, abstention and evidence selection are **not** the engine's to promise (rounds 2-3); they
   are measured hooks.

## 1. What round 3 changed

| Belief after v2 | Test | Result | Change in v3 |
|---|---|---|---|
| "0 violations" proves correctness | Zero-trust audit: independent float64 verifier; 8 deliberate faults × 7 adversarial datasets × 11 masks | Correct code: 0 / 2,630. But a 1% bound bug was **never caught on real data**, and float32 arithmetic gave **wrong exact answers on real text** | Release gates = adversarial suites + fault injection + bound-level checks (R2, R7); canonical float64 |
| Answer-level checks are enough | 1% fault injected into the Rust bounds | Answer check passed (redundant exact evaluations masked it); bound self-check reported thousands of violations | Bound-level self-checks in tests, sampled in production |
| H5: 1M vectors per 0.87 ms | Real data through the real kernel | 8-bit tables collapse under PCA concentration (68% survive); 16-bit tables work but run at ~3.4 GB/s | Representation and kernel are co-designed (R5); kernel speed reopened |
| Best-first refinement is the algorithm | Prototype | Minimal refinements, ~1 s per query | Batched passes over survivor lists (R4) |
| Filters make scans faster | Prototype with 8 masks | Only after removing O(n) per-query bookkeeping (4 ms → 0.4 ms at 7 eligible) | Work ∝ eligible scope (R3) |
| One bit budget fits all | OpenAI-3-large 1536-d | 1 bit/dim kept 59-95% (254 ms); 3 bits kept 1.2% (36 ms) | Per-segment autotuned schedule from a proof cost model |
| Proofs scale to 10M interactively | Deep 9.99M | 87 ms p50, 492 ms p99; anti-correlated filter 66 ms | Proof-scope ceiling made explicit; calibrated mode above it |
| Our verified search is novel | Read EAHR and SAQ in full | EAHR (2026) already ranks exactly with deterministic int8 intervals and float32 refinement inside Qdrant; SAQ (SIGMOD 2026) already does PCA + bit allocation | Novelty restated and quantified (section 7) |
| Centroid screening defends Black-Hole poisoning | H7 | Flags 100% of naive injections at 0.01% false positives, but the naive attack itself barely worked (0-1.8% vs the paper's 94.4%) | Inconclusive; open |

## 2. Design rules (each one bought by a measured failure)

| Rule | Statement | Evidence |
|---|---|---|
| R1 | **Representation independence.** An answer depends only on snapshot, scope, query, k, filter and metric, never on codes, schedules, replicas or hardware. Exact distance is canonical: float32 inputs, float64 sums in fixed order, no FMA, ties broken by id | f32 arithmetic broke exactness (A1); replicas may then build different indexes and still answer identically |
| R2 | **Every bound is checked.** Build-time schema assertions; bound self-checks in every test run; a sampled self-check in production | A 1% fault was invisible to answer checks (A2); the 5-bit packing bug was caught by an assertion |
| R3 | **Work is proportional to the eligible scope**, in bytes and in bookkeeping | 4 ms → 0.4 ms (A3.4) |
| R4 | **Batched, SIMD-shaped algorithms** over per-item optimal ones | 1 s → 4.4 ms (A3.3) |
| R5 | **Representation and kernel are co-designed** with the data | 8-bit tables vs PCA (A3.1); contrast decides bits (A3.5) |
| R6 | **Proof when affordable, calibrated otherwise, never silent** | Ceiling measured (section 4) |
| R7 | **Adversarial and fault-injection gates before any claim** | Real data missed a 1% bug (A1) |
| R8 | **Claim only what the engine controls** | H3, H6 failed (round 2) |
| R9 | **Usefulness is tested, not only validity** | A guard bug made bounds valid but useless (A3.2); pruning ratio vs the float model is a regression test |

## 3. Architecture

```
 contract {scope from auth, guarantee, latency, tokens}  ── native API, HTTP, MCP tool
        │
        ▼
 O  Planner: predicted proof cost = scope bytes × first-pass bits + contrast-predicted survivors
        │                     ├─ affordable ──► V-proof path
        │                     └─ not affordable / contract allows ──► V-calibrated path
        ▼
 V-proof:  tau0 from a fixed sample ──► one SIMD pass over eligible blocks (16-bit tables, rounded down,
           saturating) ──► exact for the M lowest bounds → tau1 ──► batched refinement passes ──►
           canonical exact ──► certificate (scope, bytes, survivors per level, tau, self-check sample)
 V-calibrated: graph or IVF with conformal guarantee (ConANN, DARTH) ──► certificate states the guarantee
        │
 P  per segment: PCA rotation (shared per collection epoch), autotuned bit schedule, dyadic quantile cells
    with open outer edges, level-1 groups ≤ 4 bits, finer levels as slices, float32 originals cold
 R  two clocks, provenance, groups, supersession, erasure, several embedding spaces per document
 E  AVX-512 / AVX2 / NEON / WASM kernels; batched queries; io_uring cold tier; object storage; GPU later
```

**P, revised.**
- The **schedule is autotuned per segment** from a proof cost model. Sample pseudo-queries (logged
  queries, or held-out data points), measure the pruning curve per bit budget, and pick the schedule
  minimising first-pass bytes plus refinement cost. Measured optimum: 2 bits/dim for SIFT and Deep,
  3 for OpenAI-3-large.
- **Relative contrast** (10th-neighbour distance over median distance) is recorded per collection and
  reported as a *proof difficulty index*. It predicts cost before any query runs.
- **One rotation per collection epoch**, refitted at major compaction, so a query rotates once (d² work:
  ~1 ms at d = 1536), not once per segment.
- **Small scopes skip codes**: below a few thousand vectors, a canonical exact scan is cheaper and
  trivially proven.
- **Open outer cells always.** Drift is tested by the adversarial suite.

**V, revised.** Certificates carry the self-check sample: for a few thousand already-computed exact
distances per query, the bounds used are re-verified, so production continuously audits its own proofs.

**Everything else from v2 stands**: R (retention semantics), O (contracts and partial certificates),
quality hooks, isolation by construction, the learning loop (exact-repeat proven cache, standing queries).

## 4. Measured envelope (4 vCPU, AVX-512, shared VM)

| d | n | Mode | p50 | Bytes per query | Status |
|---|---|---|---|---|---|
| 128 | 1M | proof | 4.4 ms | 32 MB (vs 512) | measured, verified |
| 128 | 1M, ≤ 10% filter | proof | 0.4-2.4 ms | ≤ 31 MB | measured, verified |
| 96 | 10M | proof | 87 ms (p99 492) | 241 MB (vs 3.8 GB) | measured, verified |
| 96 | 10M, 0.1-1% filter | proof | 2.4-11.5 ms | 8-66 MB | measured; 1% verified |
| 96 | 10M, anti-correlated 1% filter | proof | 66 ms | 67 MB | measured, verified |
| 1536 | 154k | proof | 36 ms | 104 MB (vs 944) | measured, verified |
| 256 (Matryoshka) | 154k | proof | 7.9 ms | 18 MB | measured, verified |
| 1536 | 1M | proof | ~230 ms | ~680 MB | **extrapolated**; needs the faster kernel |

The first pass is currently compute-bound (~3.4 GB/s against ~20 GB/s of memory bandwidth). Closing
that gap is the single largest lever (open problem 1).

## 5. Use cases: where proofs fit

| Use case | Typical scope | Fit | Mode |
|---|---|---|---|
| Agent long-term memory (per user or agent) | 1k-100k, write-heavy, time filters | **Excellent**: O(d) writes, exact, time and provenance | proof |
| Multi-tenant SaaS RAG | 10k-2M per tenant, ACL filters | **Strong**: isolation by construction, filters cheapen proofs | proof; calibrated for the largest tenants |
| Compliance, legal, medical retrieval | any; audit matters | **Strong**: reproducible answers, erasure, provenance | proof |
| Near-duplicate and threshold queries ("all within ε") | any | **Strong**: bounds prune range queries the same way | proof (range contract) |
| On-device and edge memory | 1k-100k | **Strong** once compiled to WASM | proof |
| Code search per repository | 10k-1M | Good | proof |
| Enterprise search, 10M-1B unified corpus | huge | Partial: proofs only for filtered subsets | calibrated |
| Recommendations, ads, high-QPS single index | huge, approximate is fine | **Poor**: graphs win | not targeted |
| Retrieval inside attention (KV caches) | per token, microseconds, GPU | Research only | research |

## 6. Factor review: loophole register

| Factor | Risk | Status | Resolution |
|---|---|---|---|
| Floating-point rounding in bounds | A bound above the true distance | **Tested** | Widen finite endpoints, relative guard, canonical float64 exact; bound self-checks: 0 / 8.2M |
| float32 exact distances | Wrong exact answers at near-ties | **Tested** (11 cases) | Canonical float64 (R1) |
| Drift outside fitted cells | Invalid bounds | **Tested** | Open outer cells; adversarial drift suite |
| Ties and duplicates | Non-deterministic answers | **Tested** | Tie-break by id; duplicate suites |
| Lookup-table precision | Bounds valid but useless | **Found and fixed** | 16-bit tables; pruning-ratio regression tests (R9) |
| u16 sum overflow at high d | Wrapped sums would be invalid bounds | **Designed out** | Saturating adds (only lower a bound); tested at d = 1536 |
| Variance concentration vs packing | Level-1 bits > 4 overflow a group | **Found and fixed** | Build-time assertion; cap level 1 at 4 bits |
| Per-query O(n) work | Filters do not speed up | **Fixed** | R3 |
| High-dimensional, low-contrast embeddings | Proofs cost more | **Measured** | Autotuned schedule; difficulty index; ceiling routed to calibrated mode |
| Anti-correlated filters | Up to 77% of eligible vectors refined | **Measured** | Contract latency cap → partial certificate; planner predicts from contrast |
| Adversarial queries (cost DoS) | Worst case = scan everything exactly | Designed | Latency cap and partial certificates; per-tenant budgets |
| Many segments | Rotation and table setup per segment | Designed | One rotation per epoch; tables per query, not per segment |
| Replica divergence | Different indexes on replicas | **Turned into a property** | Exact answers are identical anyway (R1) |
| Upstream embedding non-determinism | The "same" text embeds slightly differently | Out of scope, stated | Exactness is relative to stored vectors |
| Chunks vs documents | Top-k chunks are not top-k documents | Designed | Document bound = minimum chunk bound; still provable |
| Large k (100-1000) | Larger tau, more survivors | **Open** | Measure |
| Inner product (unnormalised MIPS) | Not yet exercised | **Open** | Interval bounds hold mathematically; must be tested like L2 |
| Erasure and derived models | Rotations and cell edges are fitted on data that may later be erased | Designed | Refit at compaction after erasure; documented timeline incl. WAL |
| Black-Hole and hubness poisoning | Planted vectors dominate results | **Open** (H7 inconclusive) | Reproduce the published attack with its code; then test screening |
| Embedding inversion | Stored vectors reveal text | Designed | Per-tenant encryption at rest; codes treated as sensitive |
| Calibrated mode correctness | Guarantees are marginal over queries | Adopted, cited | State "marginal" in every certificate |

## 7. Prior art, verified, and what remains ours

| Element | Prior art (read in full or at source) | Ours, quantified |
|---|---|---|
| Filter-and-refine kNN, optimal refinement | VA-file (VLDB 1998); Seidl and Kriegel (SIGMOD 1998): provably fewest candidates | Batched, SIMD-shaped refinement (R4) |
| Exact dense ranking from deterministic intervals | **EAHR** (arXiv 2608.07152, 2026): per-vector int8 + Cauchy-Schwarz residual, float32 refinement, Qdrant path, finite-precision guard | Progressive multi-level, per-dimension intervals: **24-48 B vs 104-388 B first pass; 32 MB vs 132 MB per query at SIFT 1M**. EAHR's single level is tighter (0.02-0.03% refined) |
| PCA + bit allocation | **SAQ** (SIGMOD 2026): dynamic-programming allocation for *estimates* | Allocation for *bounds*, nested dyadic levels, autotuned per segment |
| Conformal recall | ConANN (PVLDB 19(1), 2025): IVF, distribution-free false-negative control; DARTH (SIGMOD 2026) | Used as the calibrated contract level |
| Exact hybrid fusion | EAHR, WAND/MaxScore, Threshold Algorithm | Integrated with progressive dense proofs |
| Fast-scan lookup kernels | Quicker ADC, FAISS fastscan, Elastic simdvec | 16-bit tables required by variance-concentrated codes; bound-preserving rounding |
| Memory semantics, provenance trust | SQL:2011; Zep; Nous (preprint, 2026); SAGE-Mem (ICML 2026) | Inside the engine, under snapshots and proofs |
| Embedding migration | Drift-Adapter (EMNLP 2025) | Several spaces per document |
| **Not found in prior art** | | Contracts with partial certificates; representation independence as a design property; production bound self-auditing; the verification methodology (adversarial suites + fault injection + bound-level checks) |

## 8. Open problems, ranked

1. **First-pass kernel speed with 16-bit tables** (3.4 → ≥ 15 GB/s): split byte tables with paired `pshufb`,
   `vpermi2w` over two groups, batching several queries per pass. Decides the proof-scope ceiling.
2. **Autotuner and proof cost model**: predict survivors from contrast and spectrum; choose schedules
   per segment; validate the predictions.
3. **High-dimensional cost**: 1536-d at 1M is extrapolated at ~230 ms. Test Matryoshka-aware schedules
   (exact over truncated prefixes as a first level).
4. **Large k, inner product, range queries**: untested.
5. **Anti-correlated filters**: predict them and route early.
6. **Poisoning**: reproduce Black-Hole with the authors' code; re-test screening.
7. **End-to-end quality**: LongMemEval and a QA set with a fixed LLM, with hooks measured against baselines.

## 9. Phases

| Phase | Work | Exit criterion |
|---|---|---|
| A2 (next) | Open problems 1-4 inside the prototype | 1M × 128 ≤ 2 ms p50; 1M × 1536 ≤ 50 ms; autotuner within 20% of the best schedule; k = 100, MIPS and range verified |
| B | Port the prototype into the engine behind `Collection` | Release gates: adversarial suites, fault injection caught, 0 bound violations |
| C | Contracts, planner, partial certificates, calibrated mode, EXPLAIN, MCP server | Every query meets its contract or reports why |
| D | Retention semantics | Temporal and erasure suites |
| E | Hybrid, quality hooks, prompt-cache-aware packing | Each hook beats its recorded baseline |
| F | Isolation, encryption, poisoning defences | Security suites, including the reproduced attack |
| G | Sharding, object-storage tier, GPU, WASM | Linear scaling; edge demo |

## 10. Scorecard

| Metric | Target | Now |
|---|---|---|
| Wrong answers (independent verifier) | 0 | 0 / 1,490 queries (SIFT, Deep, OpenAI, adversarial) |
| Invalid bounds (self-check) | 0 | 0 / 8.2M |
| Deliberate faults caught by the gates | 100% | 8/8 (reference), 1/1 (Rust, bound level) |
| Proven top-10, 1M × 128, 4 cores | ≤ 2 ms | 4.4 ms |
| Proven top-10, 1M × 1536, 4 cores | ≤ 50 ms | ~230 ms (extrapolated) |
| Bytes vs closest prior art (EAHR int8) | ≤ 1/3 | ~1/4 (SIFT 1M) |
| Filtered, ≤ 1% selectivity, 1M | ≤ 1 ms | 0.4-0.7 ms |
| Insert latency | ≤ 50 µs | not yet in the engine |

## Sources (checked at source this round)

- Seidl and Kriegel, *Optimal Multi-Step k-Nearest Neighbor Search*, SIGMOD 1998 ([PDF](https://www.dbs.ifi.lmu.de/Publikationen/Papers/SIGMOD98.pdf)). Weber, Schek and Blott, VA-file, VLDB 1998.
- [EAHR: Exact Adaptive Hybrid Retrieval Without Fixed Top-L Cutoffs](https://arxiv.org/abs/2608.07152), arXiv, Aug 2026.
- [SAQ](https://arxiv.org/abs/2509.12086), accepted at SIGMOD.
- [ConANN](https://www.vldb.org/pvldb/vol19/p29-horchidan.pdf), PVLDB 19(1), 2025. [DARTH](https://arxiv.org/abs/2505.19001), SIGMOD 2026.
- [ANN Search: Recall What Matters](https://arxiv.org/abs/2606.04522), arXiv 2026.
- [Drift-Adapter](https://arxiv.org/abs/2509.23471), EMNLP 2025. [Nous](https://arxiv.org/abs/2606.22030), preprint 2026. [RAGCache](https://arxiv.org/abs/2404.12457), arXiv 2024.
- [ALGEN](https://arxiv.org/abs/2502.11308), 2025. [Adversarial Hubness Detector](https://arxiv.org/abs/2602.22427), 2026. [Black-Hole attack](https://arxiv.org/abs/2604.05480), accepted at VLDB 2027.
- Data: ann-benchmarks SIFT-128, GloVe-100, Deep-image-96 (with publisher ground truth); BEIR SciFact, NFCorpus, Quora; [Qdrant DBpedia OpenAI text-embedding-3-large 1536](https://huggingface.co/datasets/Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M).
