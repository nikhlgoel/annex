# PROVE v4: a proof-carrying memory engine for AI systems

- **Status**: Proposed, fourth revision (2026-10-27). Core prototype in `benchmarks/experiments/proofscan/`;
  nothing is in the engine yet.
- **Supersedes**: v3 (`5d3b6ff`), v2 (`a192337`), v1 (`bc83131`).
- **Evidence**: `benchmarks/experiments/RESULTS.md`, rounds 1-4. Numbers are measured there or cited;
  extrapolations are labelled.
- **How this version was made**: by attacking the framework from five sides (mathematics, generated
  stress scenarios, the AI client, the semantics under concurrency, and deployment hazards) and changing
  the design wherever an attack succeeded.

## 0. In six lines

1. ANNEX returns the **exact** nearest vectors with a **certificate**: proof that nothing excluded could be closer.
2. Two proof strategies, both exact: a **plain canonical scan** (every distance computed) for small scopes, and
   a **progressive scan** (a few bits per vector, full vectors only where bounds cannot decide) for large ones.
   Measured crossover: ~30-100k vectors, depending on data and schedule; beyond it, up to 7x faster (SIFT 1M).
3. Soundness rests on **derived** floating-point margins (round 4 broke the guessed ones) and is checked
   per query in production, not assumed.
4. Every silent failure an AI client can trigger is made **loud**: wrong embedding model, unknown filter field,
   type mismatch, budget overrun, redacted snapshot.
5. Rules that contradict each other are **ranked explicitly**: legal erasure outranks snapshot repeatability,
   and the certificate says so.
6. The engine promises only what it controls: exactness, filters, freshness, cost, audit, memory semantics.

## 1. What round 4 found, and what changed

| Attack | Finding | Design change |
|---|---|---|
| Derive the floating-point error of every step | v3's guard was a guess; rotation error scales with the vector's norm, not the cell edge | Guard derived: (d+1)u x max norm deviation x column norm, plus summation and orthogonality factors (§4) |
| Cancellation, duplicates, distance-zero queries | **Up to 1,190 invalid bounds** with the v3 guard; 0 with the derived one; answers correct only by luck (ties, redundancy) | Certificates are sound by derivation; bound self-check covers the nearest vectors, not a far sample |
| 400 generated scenarios (16 families, d 1-2,048, n 1-20k) | 0 wrong answers after fixes; model fitting crashed on n = 1 and d = 1 | Degenerate scopes are a defined case: plain scan, no model |
| Progressive vs plain canonical scan | **Progressive loses below ~30-100k vectors** (up to 7x slower at 10k); wins up to 7x at 1M | Plain scan is a first-class proof strategy; the planner picks by measured cost |
| Bit schedules | The schedule alone moves bge-384 at 100k by 8x, from slower than plain to 2x faster | Autotuning is mandatory, not an optimisation |
| Queries embedded by a different model | Detectable with AUROC 1.000 from statistics the engine already keeps | **Embedding-space guard** in every certificate |
| Malformed filters from an agent | Today's ANNEX returns 0 hits silently for a typo, a wrong type, a wrong case | **Filter diagnostics**; strict mode turns them into errors |
| Exhaustive exploration of the semantics | Snapshot repeatability and immediate erasure cannot both hold; caches and fitted models retain erased data unless purged; standing queries must run at commit | **Erasure outranks snapshots** with redaction markers; cache keyed by snapshot; purge and refit on erasure |
| Harness hygiene | A scripted edit matched nothing silently; the verifier passed a stale result file after an engine crash | Every tool in the verification chain fails loudly (rule R15) |

## 2. Design rules

Each rule exists because a measured failure required it.

| Rule | Statement |
|---|---|
| R1 | **Representation independence.** An answer depends only on snapshot, scope, query, k, filter and metric. Exact distance is canonical: float32 inputs, float64 sums in fixed order, no FMA, ties by id |
| R2 | **Every bound is checked**: build-time assertions, self-checks in every test, a sampled self-check in production that includes the nearest vectors |
| R3 | **Work is proportional to the eligible scope**, in bytes and in bookkeeping |
| R4 | **Batched, SIMD-shaped algorithms** over per-item optimal ones |
| R5 | **Representation and kernel are co-designed** with the data (8-bit tables failed under PCA concentration) |
| R6 | **Proof when affordable, calibrated otherwise, never silent** |
| R7 | **Adversarial suites and fault injection gate every claim**; real data is necessary, not sufficient |
| R8 | **Claim only what the engine controls** |
| R9 | **Test usefulness, not only validity** (pruning ratio against the float model) |
| R10 | **Safety margins are derived, never guessed**, and stated with their assumptions |
| R11 | **The cheapest proof wins**: plain scan and progressive scan are both proofs; the planner chooses by measured cost |
| R12 | **Detect the wrong client**: embedding-space guard, schema-aware filter diagnostics |
| R13 | **Rank conflicting guarantees explicitly**: legal erasure > snapshot repeatability > cache reuse; the certificate reports which applied |
| R14 | **Time is never read from a clock for correctness**: transaction time is the log position; valid time comes from the client |
| R15 | **The verification chain must fail loudly**: no stale outputs, asserted edits, independent verifiers |

## 3. Architecture

```
 client (agent, app, MCP tool) ── contract {scope from auth, guarantee, consistency, latency, tokens, strict}
        │
        ▼
 O  Planner ── space guard (is this query from the collection's embedding space?)
        │     ── filter diagnostics (unknown fields, type and case mismatches, empty selections)
        │     ── cost model: plain scan vs progressive proof vs calibrated, from scope size, schedule, contrast
        ▼
 V  proof strategies:   plain canonical scan  |  progressive scan (P)   →  certificate
    calibrated strategy: graph / IVF with conformal guarantee (ConANN, DARTH)  →  certificate
        │
 P  per segment: PCA rotation (shared per epoch), AUTOTUNED schedule, dyadic quantile cells with open
    outer edges, level 1 ≤ 4 bits per group, 16-bit tables, derived guard constants stored with the segment
 R  two clocks, provenance, groups, supersession, erasure-with-redaction, several embedding spaces
 E  SIMD kernels (AVX-512 / AVX2 / NEON / WASM), batching, io_uring cold tier, object storage
```

**The certificate** (returned with every answer): strategy; guarantee met (proof / calibrated with
its level / partial with coverage); scope size and bytes read; self-check sample result; space-guard score;
filter diagnostics; consistency level and log position read; redactions applied since the snapshot opened.

**Contract terms added in v4**:
- `consistency`: linearizable (leader read), `snapshot s`, or bounded staleness; partitions and replicas
  report which they delivered.
- `strict`: unknown fields, type mismatches and space-guard failures become errors instead of warnings.

## 4. Numerical soundness, derived

Inputs are float32 vectors x and a query q. Let u = 2^-53 and g_m = m·u / (1 − m·u).

1. **Canonical distance.** Ď = fl64(Σ(x_i − q_i)²) in fixed order satisfies |Ď − D| ≤ g_(d+2) · D, where D is
   the real distance of the float32 inputs.
2. **Rotation.** The stored R̂ is not exactly orthogonal. With δ ≥ ‖R̂ᵀR̂ − I‖ stored per segment, the rotated
   distance satisfies ‖R̂ᵀ(x − q)‖² ≤ (1 + δ) · D.
3. **Rotated coordinates** computed by any BLAS (any order, with or without FMA) lie within
   w_x = g_(d+1) · ‖x − μ‖ · max_j ‖R̂_:,j‖ of the exact value. A segment stores max ‖x − μ‖; a query
   computes its own term.
4. **Bound.** Widening every cell by w_data + w_q makes each interval contain the exact rotated coordinate,
   so the f64 sum of squared gaps, times (1 − g_(d+2))² / (1 + δ), is ≤ Ď.
5. **Tables.** Entries are floored and sums saturate, so both only lower a bound; the final scale
   multiplication carries a (1 − 4ε) factor.

Assumptions, stated: IEEE-754 binary64 arithmetic in the bound code; no denormal flush in that code;
ECC memory (a bit flip in stored codes would invalidate bounds, which the production self-check is meant
to catch, not prevent).

## 5. Where proofs fit, corrected

| Scope size (vectors in scope after filters) | Strategy | Measured |
|---|---|---|
| ≤ ~30k (most agent memories, per-user stores) | **plain canonical scan** | 0.45 ms at 10k × 128; 4.4 ms at 10k × 1536 |
| ~30k to ~1-2M at d ≤ 384; ~50k to ~200k at d = 1536 | **progressive scan**, autotuned | 3.1-5.0 ms at 100k-1M × 128; 4.5-5.5 ms at 100-200k × 384; 27-29 ms at 100-150k × 1536 |
| larger | calibrated graph or IVF, or sharded progressive scans | 87 ms at 10M × 96 (progressive, 4 cores) |

v3 called agent memory the best fit for progressive proofs. **That was wrong**: most agent memories are
small, and the plain scan already proves them. What agent memory gains from ANNEX is exactness by default,
O(d) writes, memory semantics, the space guard and filter diagnostics. The progressive representation
earns its place in large tenants, enterprise subsets and anything above the crossover.

## 6. Hazard register

These are the conditions a deployed system meets. Each row names the hazard, its source, what v4 does,
and its status (**T**: tested, **D**: designed, **O**: open).

| Area | Hazard | Source | v4 response | Status |
|---|---|---|---|---|
| Numerics | Invalid bounds from rounding | Round 4 N1 | Derived guard (§4) | T |
| Numerics | Exactness broken by float32 | Round 3 A1 | Canonical float64 | T |
| Data | Degenerate scopes (n = 1, d = 1, constant, low rank) | N2 | Plain scan, no model | T |
| Data | Drift outside fitted cells | A1 | Open outer cells; refit at compaction | T |
| Data | Low-contrast and high-dimensional embeddings | A3 | Autotuned schedules; contrast index; plain or calibrated by cost | T |
| AI client | Query from a different embedding model or version | N4 | Space guard; strict mode | T |
| AI client | Typo'd field, wrong type, wrong case in a filter → silent empty answer | N5 | Filter diagnostics; strict mode | T (gap confirmed) |
| AI client | Metric or normalisation mismatch (dot vs cosine; unnormalised query) | reasoning | Metric fixed per collection; cosine normalises at ingest and query; certificate states the metric | D |
| AI client | Token budget measured with the wrong tokenizer | reasoning | Contract carries tokenizer id; counts are per tokenizer | D |
| AI client | Agent requests huge k or floods queries | reasoning | Per-tenant budgets; partial certificates | D |
| AI client | Agent re-ingests its own outputs (memory pollution loops) | reasoning | Provenance marks model-generated writes; duplicate groups; caps per source in output | D |
| AI client | Memory injection through ordinary queries (MINJA) | [MINJA, NeurIPS 2025](https://arxiv.org/abs/2503.03704) | Per-user isolation, write authorisation separate from read, provenance trust caps | D |
| AI client | Many agents writing the same memory (silent overwrites) | [S-Bus, 2026](https://arxiv.org/pdf/2605.17076) | Optimistic transactions with conflict errors (exist in ANNEX); isolation level in the contract | D |
| Protocol | MCP tool poisoning, descriptor changes after approval | [arXiv 2512.06556](https://arxiv.org/html/2512.06556v1), [2603.22489](https://arxiv.org/abs/2603.22489) | Static, versioned tool descriptors; least privilege; no server-initiated sampling | D |
| Security | Embedding inversion | ALGEN | Per-tenant encryption at rest | D |
| Security | Black-Hole and hubness poisoning | VLDB 2027 paper | Write-time screening; reproduce the real attack first | O |
| Network | Partition, high latency, lossy links | reasoning | Consistency level in the contract; Raft; certificates state what was delivered | D |
| Network | Clock skew | reasoning | R14: no wall clock in correctness | D |
| Network | Offline edge memory syncing with a server | reasoning | **Open**: merge semantics for two memories that diverged | O |
| Hardware | No AVX-512 (older x86, ARM, WASM) | R1 | Kernel fallbacks with identical answers; cross-architecture differential CI | D |
| Hardware | Bit flips in stored codes | reasoning | Block checksums; production self-check sample | D |
| Hardware | Thermal throttling, noisy neighbours | reasoning | Latency budgets → partial certificates | D |
| Lifecycle | Embedding-model upgrade | Drift-Adapter | Several spaces per document; space guard catches mixed use | D |
| Lifecycle | Index format upgrade | R1 | Differential replay: old vs new format must answer identically | D |
| Lifecycle | Silent data loss after crash recovery (seen in ZVec) | [postmortem](https://community.temporal.io/t/postmortem-silent-data-loss-in-an-in-process-vector-store-and-the-case-for-durable-execution/19749) | WAL plus recovery tests that compare against a write log, not a count | D (ANNEX has torn-write tests) |
| Semantics | Erasure vs snapshot repeatability | N6 | Erasure outranks; redaction markers | T (model) |
| Semantics | Stale caches, erased data in caches and fitted models | N6 | Snapshot-keyed cache; purge and refit on erasure | T (model) |
| Operations | Wrong metric or dimension at collection creation | reasoning | Validation at creation and at every write; space guard | D |
| Operations | Proof cost regressions from a bad schedule | N3 | Autotuner with pruning-ratio regression tests | D |
| Legal | Data residency, audit | reasoning | Tenant placement; certificates and provenance as the audit record | D |
| Quality | No relevant document exists (RAG failure point 1) | [Barnett et al., 2024](https://arxiv.org/abs/2401.05856); H3 | Signals and hooks, not verdicts | T (signals weak) |

## 7. Verification program (what every future change must pass)

1. **Mathematics**: §4's derivation is kept with the code; any change to bound code updates it.
2. **Adversarial suites**: duplicates, snapped values, drift, cancellation, distance-zero queries, degenerate scopes.
3. **Fault injection**: every new bound path ships with a deliberate fault the gates must catch.
4. **Generative scenarios**: the 400-scenario generator (and growing) runs on every change; any failure is
   kept as a replayable seed.
5. **Model checking**: the semantics model grows with each new feature (transactions, sync, replication);
   a TLA+ specification follows for the replicated case.
6. **Cross-architecture determinism**: x86 AVX-512, AVX2, ARM NEON and WASM must return bit-identical answers.
7. **Red team**: reproduce published attacks (Black-Hole, MINJA, MCP tool poisoning) before claiming defences.
8. **Real workloads**: agent-memory benchmarks (LongMemEval), MCP clients, multi-agent concurrency.

## 8. Prior art, verified, and what remains ours

Unchanged from v3, with one correction. The plain scan is not new; what is ours is **choosing between proof
strategies by measured cost**, the derived guard, the space guard and filter diagnostics as engine
features, and erasure semantics ranked against snapshots. Prior art covers the rest:
- exact filter-and-refine: VA-file, Seidl and Kriegel;
- deterministic-interval exact ranking: EAHR (we read ~4x fewer bytes in the first pass);
- PCA bit allocation: SAQ (we use it for bounds, not estimates);
- conformal recall: ConANN, DARTH.

## 9. Open problems, ranked

1. **Autotuner and cost model.** It decides plain vs progressive and the schedule. Being wrong costs up to 8x.
2. **First-pass kernel speed** with 16-bit tables (~3.4 GB/s now). It moves the crossover and the ceiling.
3. **Offline edge sync semantics**: two memories that diverged must merge without violating erasure or provenance.
4. **Reproduce Black-Hole and MINJA** against the system; then test defences.
5. **Large k, inner product, range queries**: untested.
6. **Cross-architecture determinism**: untested (x86 only so far).
7. **End-to-end quality**: LongMemEval and QA with a fixed LLM.

## 10. Phases

| Phase | Work | Exit |
|---|---|---|
| A3 (next) | Autotuner + cost model; faster 16-bit kernel; k/MIPS/range; ARM and WASM determinism | Planner picks the faster strategy in ≥ 95% of the crossover sweep; gates pass on every architecture |
| B | Port into the engine behind `Collection`, with space guard and filter diagnostics | All verification-program gates |
| C | Contracts, certificates, consistency levels, strict mode, MCP server with static descriptors | Every query meets its contract or reports why |
| D | Retention semantics incl. erasure-with-redaction | Model-checked semantics; temporal and erasure suites |
| E | Hybrid, quality hooks, packing | Each hook beats its baseline |
| F | Security: isolation, encryption, reproduced attacks | Red-team results |
| G | Scale-out, object storage, GPU, WASM edge, sync | Linear scaling; sync semantics model-checked |

## Sources

All v3 sources (checked at source), plus:
- Barnett et al., [Seven Failure Points When Engineering a RAG System](https://arxiv.org/abs/2401.05856), CAIN 2024.
- Dong et al., [Memory Injection Attacks on LLM Agents via Query-Only Interaction (MINJA)](https://arxiv.org/abs/2503.03704), NeurIPS 2025.
- [Securing the Model Context Protocol](https://arxiv.org/html/2512.06556v1); [MCP threat modelling](https://arxiv.org/abs/2603.22489); [MCP protocol-level weaknesses](https://arxiv.org/abs/2601.17549).
- [S-Bus: multi-agent state coordination](https://arxiv.org/pdf/2605.17076) (preprint).
- [ZVec silent data loss postmortem](https://community.temporal.io/t/postmortem-silent-data-loss-in-an-in-process-vector-store-and-the-case-for-durable-execution/19749); [Pinecone March 2023 incident](https://www.pinecone.io/blog/march-1-2023-incident/).
- Higham, *Accuracy and Stability of Numerical Algorithms* (2nd ed.), ch. 3, for the g_m dot-product error bound.
