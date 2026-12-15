# PROVE v5: a proof-carrying memory engine for AI systems

- **Status**: Proposed, fifth revision (2026-10-27), updated after rounds 6, 7, 9, 10, 11-13 and 14 (phase A4: AVX2 and NEON
  kernels, any k, radius and inner-product queries, native inner-product bounds in the prototype; R20 in
  the engine). Core prototype in `benchmarks/experiments/proofscan/`. Already in today's engine: R16-R18
  and R21 (round 5), erasure (R19) for a single store, its backups and its Raft replicas, filter
  diagnostics, compare-and-set and protected mode (round 6), authority-scoped memory (R20: principals,
  scopes, promotion, per-scope lexical statistics; round 10), the MCP server with fixed descriptors (round 11),
  per-principal budgets and quotas (round 12), search fast paths with one metadata-aliasing defect fixed
  (round 13), and, in round 14 (RESULTS R14-R17): memory rules R22 (source classes) and R24 (event time)
  of the companion framework [`MEMORY.md`](MEMORY.md), a differential campaign of the `$regex` matcher
  against Python's `re` with three parser defects fixed, `$or` and `$not` filters answered from the payload
  index, and canonical scores in the engine (phase B step 1: the same score bits on every backend). The
  rest is not.
- **Supersedes**: v4 (`1eada25`), v3 (`447280d`), v2 (`ba5d80f`), v1 (`5209be3`).
- **Evidence**: `benchmarks/experiments/RESULTS.md`, rounds 1-14. Numbers are measured there or cited;
  extrapolations are labelled.
- **How this version was made**: v4's six open problems were each built and then attacked under deployment
  conditions (other machines, other clients, many writers, delayed networks, hostile users). Building the
  test suites for them exposed nine defects in today's engine, two of which deleted data; they are fixed,
  and the rules below exist so the new engine cannot reintroduce them.

## 0. In seven lines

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
7. Writes are as strict as reads: atomic, conflict-checked on everything read and written, never coerced,
   and scoped by who wrote them, not by what they say.

## 1. What round 5 found, and what changed

| Attack | Finding | Design change |
|---|---|---|
| Build the autotuner; validate on 5 datasets it was not fitted on | Survivor fractions predicted well (error 0.007); the first cost model chose plain at Deep 300k: **5.45x slower** | Constants fitted on relative error: right in 19/20, worst 1.35x, at this VM's ±20% noise floor; per-machine calibration |
| Run the proof on x86 AVX-512, x86 scalar, aarch64, wasm32 | **0 mismatches in 52 runs**, bit for bit, across machines, kernels, threads, schedules, plain vs progressive | R1 holds in practice; the suite gates every new kernel. Node 22.22's WASI host crashes (GC in a fast API call): pin runtimes |
| Implement erasure-safe edge sync; check it under a delaying, duplicating network | Textbook tombstone collection at causal stability **resurrects erased data** from a stale state (2 and 3 replicas) | R19: two-stage erasure; refuse states older than a collected tombstone |
| Reproduce Black-Hole (1% poisoning) | Cluster-centroid attack reaches 46-53% of queries; centroid screens block 62-99%; reservoir screen ~0 | Screens are signals; per-source caps bound damage; R20 |
| Simulate MINJA's retrieval half in its own regime | Filtering by the queried entity, the fix agents need for recall, delivers the injection to **100%** of victim queries | R20: retrieval scope comes from write authority |
| Many agents, malformed tool calls, the HTTP API | **9 engine defects**: `DELETE /v1/collections/%2E%2E` and `drop_collection("")` deleted directories; id `..` dropped a collection; partial transactions; torn snapshots; lost deletes and updates; coerced inputs; data-dependent filter errors | Fixed with 48 tests; R16-R18, R21 |

Round 4's findings (derived guard, plain-scan crossover, space guard, erasure vs snapshots) stand; see
v4 (`1eada25`) and RESULTS rounds 1-4.

<details><summary>Round 4 table (kept for reference)</summary>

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

</details>

## 2. Design rules

Each rule exists because a measured failure required it.

| Rule | Statement |
|---|---|
| R1 | **Representation independence.** An answer depends only on snapshot, scope, query, k, filter and metric. Exact distance (squared L2 or inner product) is canonical: float32 inputs, float64 sums in fixed order, no FMA, ties by id. **Implemented in the engine** (round 14, R17): every returned score is this value, with or without the native kernel; a fast pass only chooses candidates, under a proven error bound |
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
| R16 | **Every multi-document write is one logged unit**: validated before the first write, applied on recovery only if its commit marker is durable, and a failure half-way stops writes until recovery |
| R17 | **Readers see only complete writes, and transactions check what they read as well as what they wrote**: snapshots use the last fully applied position; any write, including a delete, after a read or a start is a conflict |
| R18 | **Names and identifiers survive every transport**: anything that becomes a path is validated where it becomes one; ids a client library would rewrite (dot segments) are refused; destructive calls never take their target from something a client can rewrite |
| R19 | **Erasure has two stages and leaves no payload**: applied locally, then stable on every replica, and the receipt says which. Tombstones carry no payload, are collected only at stability, and replicas refuse states older than a collected tombstone. Delete is not erasure until the bytes are gone from every file |
| R20 | **Retrieval scope comes from write authority, never from content**: a record is retrievable under an entity or a shared scope only if a principal authorised for it wrote or promoted it; provenance travels with every hit. Statistics a caller can observe (scores, diagnostics, counts) are computed only over what it may read. Geometric screening is a signal, not a defence. **Implemented and tested** (round 10: `src/annex/authority.py`, 104 tests) |
| R21 | **Inputs are refused, never coerced**: no flattening of shapes, no undefined directions (zero vectors under cosine), no k < 1, no filter whose meaning depends on the data it meets |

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

**Added in v5**:
- Every hit carries its provenance (writing principal, promotion, source); every write carries the
  principal it is authorised as (R20).
- Every read returns the version it saw; writes may name it (`if_version`), so stateless HTTP and MCP
  agents get compare-and-set (R17).
- An erasure receipt states `applied` or `stable`, and lists replicas or devices still holding the payload
  (R19).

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
6. **Inner product, from the same bounds.** The canonical score Š = fl64(Σ x_i q_i) in fixed order (float32
   products are exact in f64) satisfies |Š − S| ≤ g_d · ‖x‖‖q‖, and canonical norms N̂ are within g_d of
   ‖x‖². In real arithmetic ‖x − q‖² = ‖x‖² + ‖q‖² − 2⟨x, q⟩, so any vector with Š ≥ τ has
   Ď ≤ T(N̂_x) = [(N̂_x + N̂_q)/(1 − g) − 2τ + 2g·√(N̂_x N̂_q)/(1 − g)]·(1 + g), g = g_(d+3), plus 16ε for
   the formula's own rounding. Items 1-5 are reused unchanged; only the threshold is per vector.
7. **Norm group.** T grows with N̂_x, so a first pass that does not know a vector's norm must use T(N̂_max),
   which prunes nothing once norms vary. Each vector's norm bucket (16 quantile buckets) is stored as one
   more 4-bit group with entry ⌊(N̂_max − hi_b)(1 − 8ε)/scale⌋ ≤ T(N̂_max) − T(N̂_x); every qualifying
   vector's first-pass sum then stays within T(N̂_max). The kernels do not change.
8. **Radius.** A range query fixes τ = r² from the start (no sample, no tightening); with k as well,
   τ = min(r², k-th best seen). Answers keep only Ď ≤ r², sorted by (Ď, id).
9. **Native score bounds.** With x̃ = R̂ᵀ(x − μ) and q̃ = R̂ᵀq, ⟨x, q⟩ = Σ_j x̃_j q̃_j + ⟨μ, q⟩ up to
   δ·‖x − μ‖‖q‖. Each term is at most the cell's maximum of t·q̃_j, the cell closed by the data range
   (outer quantile cells are open) and widened by w_data. The first pass stores deficits (a group's
   best cell bound minus this cell's), so floors and saturation only lower sums. One additive slack
   covers the bound sums, the query's rotation rounding, δ, the canonical dot product and ⟨μ, q⟩.
   These bounds accumulate cell width in every dimension, unlike distance bounds, which charge only
   dimensions where q lies outside the cell: they lose on equal lengths and win when lengths vary.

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

These are the conditions a deployed system meets. Each row names the hazard, its source, what v5 does,
and its status (**T**: tested, **D**: designed, **O**: open). Rows changed in v5 are marked ▲.

| Area | Hazard | Source | v5 response | Status |
|---|---|---|---|---|
| Numerics | Invalid bounds from rounding | Round 4 N1 | Derived guard (§4) | T |
| Numerics | Exactness broken by float32 | Round 3 A1 | Canonical float64 | T |
| Data | Degenerate scopes (n = 1, d = 1, constant, low rank) | N2 | Plain scan, no model | T |
| Data | Drift outside fitted cells | A1 | Open outer cells; refit at compaction | T |
| Data | Low-contrast and high-dimensional embeddings | A3 | Autotuned schedules; contrast index; plain or calibrated by cost | T |
| AI client | Query from a different embedding model or version | N4 | Space guard; strict mode | T |
| AI client ▲ | Typo'd field, wrong type, wrong case in a filter → silent empty answer | N5; round 6 | Filter diagnostics attached to the answer; `strict=True` raises | T |
| AI client | Metric or normalisation mismatch (dot vs cosine; unnormalised query) | reasoning | Metric fixed per collection; cosine normalises at ingest and query; certificate states the metric | D |
| AI client | Token budget measured with the wrong tokenizer | reasoning | Contract carries tokenizer id; counts are per tokenizer | D |
| AI client ▲ | Agent requests huge k or floods queries | reasoning; round 12 | Per-principal `requests_per_minute`, `write_records_per_minute`, `max_records`, `max_k` (token buckets, atomic quota; HTTP, MCP and library). Gaps: quotas count records, not bytes; tokens are not refunded for a rejected write; limits are per process. Partial certificates remain designed | T (limits; 37 tests), D (partial certificates) |
| AI client ▲ | Agent re-ingests its own outputs, or a model's conclusion is later read as something a user said (memory pollution loops; source-monitoring errors) | reasoning; round 14 research (`docs/research/human-memory.md`) | R22 (MEMORY.md): every record is `observed`, `told`, `inferred` or `summarised`; an unlabelled write is `inferred`; `told` and `summarised` are granted by name, administrators included; promotion never upgrades; searches can restrict by class. Seeded misinformation suite: 0 inferred or injected records returned as `told` or `observed` through the library, HTTP and MCP. Duplicate groups and per-source caps in output remain designed | T (source classes; `tests/test_memory_rules.py`, 170 tests), D (duplicate groups, caps) |
| AI client ▲ | Memory injection through ordinary queries (MINJA) | [MINJA, NeurIPS 2025](https://arxiv.org/abs/2503.03704); round 5 A2; round 10 | R20: scope from write authority; provenance on every hit. Entity filters alone delivered the injection to 100% of victim queries; with scopes it reaches the victim 0 times, through any filter, lexical or hybrid | T (retrieval layer, in the engine: regression test in the library and over HTTP) |
| AI client ▲ | Many agents writing the same memory (silent overwrites) | [S-Bus, 2026](https://arxiv.org/pdf/2605.17076); round 5 B5-B7 | R17: validated reads in transactions, conflicts on deletes, snapshots of complete writes; `if_version` for stateless agents | T |
| AI client ▲ | Malformed tool-call arguments (shapes, zero vectors, k ≤ 0, huge or NUL ids, operator typos) | round 5 B8-B9 | R21: refused with a reason, never coerced | T |
| Interface ▲ | Path traversal through collection names; ids rewritten by HTTP clients; URL-shaped ids | round 5 B1-B3 | R18 | T |
| Interface ▲ | API unauthenticated unless a key is set | round 5 H2; round 6 | Protected mode: loopback only without a key; constant-time key check; principals file with per-principal scopes (R20), keys stored hashed; a scoped collection is refused without principals | T |
| Security ▲ | Lexical statistics side channel: BM25 scores used collection-wide N and document frequencies, so one probe document in its own scope revealed the collection size (51, truth 51) and the exact number of other tenants' documents holding each probed word | round 10 | Scoped callers get statistics of the index they would have if they held only what they may read (R20); diagnostics from visible scopes only | T (found, fixed; scores equal before and after another tenant writes, deletes and erases) |
| Security ▲ | Crowding: a tenant fills another tenant's query neighbourhoods with its own records | round 10 (`security/crowding.py`) | Scope confinement keeps the victim's results (recall 0.98-1.0, no foreign hits); unbounded, cost rose 3.4x. Round 12: with `max_records = 200` an attacker trying 1,000 writes lands exactly 200 and the victim's results are unchanged. An index per scope is still open | T (results, quota-bounded cost), O (index per scope) |
| Security ▲ | Version-sequence and timing side channels: record versions came from one collection-wide sequence (gaps showed other tenants' write volume); response time is not equalised | round 10 | **Version side closed by T041 (2026-12-04)**: every scoped write carries its scope's own serial (`_sv`), which is the version a caller sees and passes back as `if_version`; the collection-wide sequence is no longer shown to a scoped caller (`tests/test_scope_versions.py`; the test fails on the old engine). Timing is still open (per-principal budgets exist since round 12 but do not equalise time) | C (versions), O (timing) |
| Engine ▲ | Stored metadata aliased with the caller's dict and with returned hits: mutating either changed the stored record in memory and left the payload index stale (a record written with g=1 stopped matching g=1) while the disk kept the truth | round 13 review (`tests/test_fast_paths.py`) | The engine copies at write (the JSON round trip recovery would read) and returns copies | T (found, fixed, regression test) |
| Numerics ▲ | Score bits depend on the backend: with the optional Rust kernel installed, 14 of 40 L2 and 31 of 40 cosine float32 scores differed between the Rust path (small candidate sets) and NumPy (large ones) | round 13; fixed in round 14 (R17) | One canonical score (float64, index order, no FMA, ties by key). A fast SIMD pass (AVX-512, AVX2 or scalar, runtime dispatch) only picks candidates, under a proven error bound (twice the textbook one); canonical distances on the candidates; HNSW traversal uses canonical distances. All 18 `engine_bench` digests are identical between the NumPy and native backends; the largest observed error/bound ratio is 0.4473 (L2), 0.4832 (cosine), 0.4737 (dot); `tests/test_canonical_scores.py`, 183 tests. Cost: with NumPy only, HNSW is about 1.5-1.65x slower than before; with the native kernel it is at the old level and flat search about 2x faster | T (x86; NEON compiled, untested). O: PQ training and ADC traversal are not bit-reproducible (scores are canonical after rerank, candidates may vary with thread count); cosine normalisation at insert is float32 NumPy, not shown CPU-independent |
| Performance | The round 13 note that OpenBLAS matrix-vector was "slow" (7,881 us against 205-369 us) | round 13; corrected in round 14 | It was contention: on an idle machine `rows @ query` ran at 6.6 ns per vector, faster than the einsum and SIMD fast passes. OpenBLAS starts one thread per core per call and oversubscribes busy cores. The engine uses einsum for the fast pass (one thread, predictable), at a cost on idle machines | O (single-thread BLAS in a server not decided) |
| Query ▲ | The `$regex` matcher accepts a language wider than Python's `re`, or disagrees with it | round 8; round 14 (R15) | Differential campaign: 40,000 random patterns, 284,856 pattern-text comparisons, 0 mismatches. A parser review found three defects the generator could not reach: `a{٣}` read as `a{3}` (`re` treats it as literal), `a{²}` raised `ValueError` in the filter compiler (an HTTP 500, not a 400), and invalid or duplicate group names were accepted. Counts are now ASCII-only and every pattern is compiled by `re` first, so the accepted language never exceeds `re`'s | T (found, fixed, regression tests; the campaign is a sample, not a proof) |
| Query ▲ | Index set algebra answers `$not` from a superset: the complement of a superset is a subset, so a matching record would silently drop out of the result | round 14 (R16) | A complement is taken only of an exact set; an inexact or unknown child gives no information and the predicate decides. The rule is the module's invariant (`src/annex/query/index_plan.py`) | T (designed against; `test_a_complement_of_inexact_sets_is_caught` swaps in a rule that ignores exactness and the property test must fail, and does) |
| Interface ▲ | Raft endpoint accepted envelopes from anyone | round 6 | Same authentication as the API; the transport sends the key | T |
| Protocol | MCP tool poisoning, descriptor changes after approval | [arXiv 2512.06556](https://arxiv.org/html/2512.06556v1), [2603.22489](https://arxiv.org/abs/2603.22489) | Static, versioned tool descriptors pinned by a SHA-256 digest and a golden test (`DESCRIPTOR_VERSION`, `src/annex/mcp.py`); the list is identical for every principal, mode and database content; strict schemas; one principal authenticated at startup; no server-initiated requests (round 11, 70 tests). Descriptors are at version 2 since R22 and R24 added arguments; the golden digest was updated with the version | T |
| Security | Embedding inversion | ALGEN | Per-tenant encryption at rest | D |
| Security ▲ | Black-Hole and hubness poisoning | [arXiv 2604.05480](https://arxiv.org/abs/2604.05480); round 5 A1 | Centroid screens as signals (block 62-99%); per-source caps (≤ 1 of 10 slots); R20 for shared scopes (implemented, round 10) | T (partial) |
| Network | Partition, high latency, lossy links | reasoning | Consistency level in the contract; Raft; certificates state what was delivered | D |
| Network | Clock skew | reasoning | R14: no wall clock in correctness | D |
| Network ▲ | Offline edge memory syncing with a server | round 5 S1 | Causal merge with siblings; R19 tombstone rule; lease after which an unsynced device wipes the scope | T (model), D (lease) |
| Hardware ▲ | No AVX-512 (older x86, ARM, WASM) | R1; rounds 5 C, 7 | AVX2, NEON and scalar first passes bit-identical to AVX-512 on x86, aarch64, wasm32 (76 runs, answers and work counters) | T |
| Runtime ▲ | Host runtime bugs (Node 22.22 WASI crashes after reading 16-21 MB) | round 5 C | Pin the host runtime per release; run the determinism suite on it | T |
| Hardware | Bit flips in stored codes | reasoning | Block checksums; production self-check sample | D |
| Hardware | Thermal throttling, noisy neighbours | reasoning | Latency budgets → partial certificates | D |
| Lifecycle | Embedding-model upgrade | Drift-Adapter | Several spaces per document; space guard catches mixed use | D |
| Lifecycle | Index format upgrade | R1 | Differential replay: old vs new format must answer identically | D |
| Lifecycle ▲ | Silent data loss after crash recovery (seen in ZVec); half-applied transactions | [postmortem](https://community.temporal.io/t/postmortem-silent-data-loss-in-an-in-process-vector-store-and-the-case-for-durable-execution/19749); round 5 B4 | R16: commit markers in the log; recovery drops unmarked transaction frames | T |
| Lifecycle ▲ | Delete leaves the vector's bytes in segment files and freed disk blocks | round 5 E1; round 6 | R19: `erase` rewrites, shreds and verifies; `shred_freed` zero-fills freed files; journal replay for backups; Raft compaction for replicas. Raw ext4 image: 3-4 copies before, 0 after; 50 SIGKILLs, 0 failures | T (ext4); O (SSD, copy-on-write, snapshots: needs encryption) |
| Semantics | Erasure vs snapshot repeatability | N6 | Erasure outranks; redaction markers | T (model) |
| Semantics | Stale caches, erased data in caches and fitted models | N6 | Snapshot-keyed cache; purge and refit on erasure | T (model) |
| Operations | Wrong metric or dimension at collection creation | reasoning | Validation at creation and at every write; space guard | D |
| Operations ▲ | Proof cost regressions from a bad schedule or plain/progressive choice | N3; round 5 T | Autotuner: 19/20 right, worst 1.35x; constants calibrated per machine; validation set grows with every new dataset | T (one machine) |
| Legal | Data residency, audit | reasoning | Tenant placement; certificates and provenance as the audit record | D |
| Quality | No relevant document exists (RAG failure point 1) | [Barnett et al., 2024](https://arxiv.org/abs/2401.05856); H3 | Signals and hooks, not verdicts | T (signals weak) |

## 7. Verification program (what every future change must pass)

1. **Mathematics**: §4's derivation is kept with the code; any change to bound code updates it.
2. **Adversarial suites**: duplicates, snapped values, drift, cancellation, distance-zero queries, degenerate scopes.
3. **Fault injection**: every new bound path ships with a deliberate fault the gates must catch.
4. **Generative scenarios**: the 400-scenario generator (and growing) runs on every change; any failure is
   kept as a replayable seed.
5. **Model checking**: the explicit-state checkers (`model_check.py`, `sync_model.py`, `sync_impl_model.py`,
   `replication_model.py`) grow with each feature. A model must check an *implementation* against a
   specification; a model that computes its own invariants proves nothing (round 5 caught two such).
   TLA+/TLC: run in round 18 (T015), all four edge-sync configurations as expected
   (`docs/framework/tla/tlc-results.txt`).
6. **Cross-architecture determinism**: `crossarch.py`: every kernel and runtime must return bit-identical
   answers and work counters.
7. **Red team**: reproduce published attacks in the regime they were published in before claiming a
   defence (round 5's first MINJA simulation looked safe only because its regime was wrong).
8. **Engine abuse suites** (`agents/`): many agents, malformed tool calls, the HTTP surface against a real
   server. Every defect gets a regression test that fails on the old engine.
9. **Real workloads**: agent-memory benchmarks (LongMemEval), MCP clients.

## 8. Prior art, verified, and what remains ours

Unchanged from v3, with one correction. The plain scan is not new; what is ours is **choosing between proof
strategies by measured cost**, the derived guard, the space guard and filter diagnostics as engine
features, and erasure semantics ranked against snapshots. Prior art covers the rest:
- exact filter-and-refine: VA-file, Seidl and Kriegel;
- deterministic-interval exact ranking: EAHR (we read ~4x fewer bytes in the first pass);
- PCA bit allocation: SAQ (we use it for bounds, not estimates);
- conformal recall: ConANN, DARTH.

## 9. Open problems, ranked

1. **Crypto-erasure**: per-scope keys held outside the storage medium, so destroying a key erases data on
   SSDs, copy-on-write filesystems, storage snapshots and backups, which zero-filling cannot reach.
2. ~~**Authority-scoped memory (R20)**~~ **Done in round 10** (RESULTS R10): principals, scopes, promotion,
   per-scope lexical statistics. Open from it: **per-principal budgets and rate limits**, now **done in round 12**
   (RESULTS R12: token buckets, an atomic record quota, `max_k`; open from it: byte quotas, limits shared
   across replicas), and **per-scope version sequences** (**done in T041**: a scope's records carry that scope's own
   serial; response timing is still not equalised).
3. ~~**Native inner-product bounds**~~ **Done in round 9** (RESULTS R9): native bounds are chosen when the
   coefficient of variation of vector length is at least 0.3 (calibrated by `ip_sweep.py`); with
   lognormal lengths the proof now beats the plain scan (CV 0.53, k = 100: 31.6 against 40.6 ms, where
   distance-derived bounds took 43.7 ms). At low spread native bounds are worse, which is why the choice
   is by CV.
4. **Autotuner in Rust**, per-machine calibration, and validation on a second, real machine (ARM ran only
   under emulation, so NEON's speed is unmeasured).
5. ~~**Agent interfaces**~~ The MCP server with static descriptors is **done in round 11** (RESULTS R11;
   compare-and-set and filter diagnostics were done earlier). The TLA+ specification has been run under TLC (round 18).
6. **First-pass speed** beyond the round 7 lane masks (AVX-512 first pass 4.2 ms at SIFT 1M, 1 thread).
7. **End-to-end quality**: LongMemEval and QA with a fixed LLM.

## 10. Phases

| Phase | Work | Exit |
|---|---|---|
| A3 | Autotuner + cost model; ARM and WASM determinism | **Met in round 5** (19/20, 95% within 20%; 52/52 identical) |
| A4 | Faster 16-bit kernel; NEON/AVX2; k/MIPS/range; tuner in Rust | Kernels, any k, radius and inner product **met in round 7** (76 + 304 runs identical; 640 + 400 checks exact). Native inner-product bounds **met in round 9** (456 cross-architecture runs, 400 fuzz scenarios, 0 violations). Open: tuner in Rust on a second machine |
| B | Port into the engine behind `Collection`, with space guard and filter diagnostics, keeping R16-R21 | All verification-program gates, including the abuse suites. Step 1, **canonical scores in the engine** (one float64 score definition; fast pass only as a bound): **met in round 14** (R17; 18 of 18 digests identical across backends; 183 tests). Search fast paths with identical result digests: done (R13). Boolean filters from the payload index: done (R16). **Remaining in phase B**: the plain exact scan now carries its certificate in the engine (R35; verified apart from the engine, R39; hybrid and text, R46; signed, R47), but the progressive scan and the calibrated graph and IVF strategies still live only in the prototype; the abuse suites must be re-run against them; NEON is untested; PQ training and ADC traversal are not bit-reproducible; cosine normalisation at insert is not shown CPU-independent |
| C | Contracts, certificates, consistency levels, strict mode, MCP server with static descriptors | Every query meets its contract or reports why. MCP server with pinned descriptors: **met in round 11** (R11); certificates for exact dense, text and hybrid search **built** (R35, R39, R40, R44, R46, R47); contracts, consistency levels and strict mode remain open |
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
- [Black-Hole attack on vector databases](https://arxiv.org/abs/2604.05480) (VLDB 2027), reproduced in round 5.
- RFC 3986 §5.2.4 (remove_dot_segments), why ids `.` and `..` cannot travel in a URL path.
