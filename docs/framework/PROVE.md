# PROVE: a retrieval framework built for AI systems

- **Status**: Proposed (2026-10-27). Nothing here is implemented yet.
- **Replaces**: the graph-first direction in `docs/plans/0002-upgrade-roadmap.md` (stages 2 to 5).
- **Evidence so far**: `benchmarks/experiments/RESULTS.md` (measured, not assumed).

---

## 1. The problem, restated

A vector database used by an AI system is not asked "which stored vectors are nearest?". It is asked
"give the model what it needs to answer, cheaply, and do not mislead it". The conventional pipeline
(embed, build a graph, return top-k by similarity) optimises a proxy of that question, and misses it
in six ways:

| # | Conventional behaviour | Why it fails an AI system |
|---|---|---|
| 1 | Approximate top-k, recall unknown per query | Silent misses. Nobody, including the engine, knows when an answer is incomplete |
| 2 | Fixed k, always returns something | No notion of "nothing relevant", so the model is fed noise and hallucinates around it |
| 3 | Near-duplicates ranked side by side | Tokens spent on repetition; the real cost of retrieval is the model's tokens, not the search |
| 4 | Fixed effort per query | Easy queries overpay; hard ones are underserved; nothing adapts to a budget |
| 5 | Graph indexes: slow inserts, filters degrade them, rebuilds | Agent memory is write-heavy, filtered and per-tenant, which is the worst case for a graph |
| 6 | Floats kept forever, isolation by filter | Memory cost grows unchecked; one bad filter or one poisoned document leaks or misleads |

Measured in this repository already: a Python HNSW insert costs 6.5 ms (130 s for 20k vectors); a
filtered query was 10-15x slower than an unfiltered one before Stage 1; and in more than 100
dimensions, region-level bounds cannot prune at all (H2).

## 2. The objective

For a query `q` under a **contract** `C`, return an **evidence set** `E` and a **certificate** `cert`:

```
maximise   U(E) = coverage(E, q) × calibrated relevance − redundancy(E)
subject to tokens(E) ≤ C.tokens,  latency ≤ C.latency,  E ⊆ visible(C.scope, C.snapshot)
           cert satisfies C.guarantee       (or the answer says, precisely, how it falls short)
minimise   bytes read
```

The engine is never silently wrong: an answer is exact and proven, statistically guaranteed, or
labelled best-effort, with the numbers behind the label.

## 3. Seven bets (each against the convention)

| Bet | Convention | PROVE | Why we believe it |
|---|---|---|---|
| B1 | Graph-first | **Scan-first, proof-carrying.** The graph is an optional accelerator | H1: per-vector bit-plane bounds prove the exact top-10 at ~1/10 of brute-force traffic. H2: regions cannot be pruned in high dimensions, so nothing else can give a proof |
| B2 | Cost = distance computations | **Cost = bytes read** | Scans are memory-bandwidth bound; the progressive format reads 15x fewer bytes |
| B3 | Results are a best guess | **Results carry a certificate** (proof, statistical bound, or none, stated) | Answers become auditable and reproducible |
| B4 | Output = top-k list | **Output = evidence under a token budget**, with an abstain signal | Tokens and hallucinations cost more than the search |
| B5 | Store float32 forever | **Retention = tiered precision + consolidation** | 2 bits per dimension in RAM is enough to decide for 90% of vectors |
| B6 | Isolation by filter | **Isolation by construction**, integrity checked at write time | Filters can be wrong or injected; partitions cannot be crossed |
| B7 | Static index | **Learns from use, never at the cost of a guarantee** | A cache whose hits are proven, not guessed |

**Where we deliberately do not compete:** one 100M+ vector index needing sub-millisecond latency
without filters. Graph engines win there. We target what agents and multi-tenant RAG actually run:
many scoped collections of thousands to tens of millions of vectors, written constantly, filtered
always, feeding a model whose call takes hundreds of milliseconds. A few milliseconds of exact,
proven retrieval is invisible there; a wrong or bloated context is not.

## 4. The framework: P · R · O · V · E

```
            contract (scope, guarantee, latency, tokens)
                              │
                 ┌────────────▼─────────────┐
                 │ O  Objective planner     │  chooses the cheapest plan that meets the contract
                 └────────────┬─────────────┘
     ┌────────────────────────▼──────────────────────────┐
     │ V  Verified search over P  Progressive vectors     │  bounds → refine → proof
     │    (bit planes in RAM, float32 on disk, bitmaps)   │
     └────────────────────────┬──────────────────────────┘
                 ┌────────────▼─────────────┐
                 │ R  Relevance calibration │  "how much closer than chance", abstain
                 └────────────┬─────────────┘
                 ┌────────────▼─────────────┐
                 │ E  Evidence assembly     │  coverage, de-duplication, token budget, provenance
                 └────────────┬─────────────┘
                              ▼
        evidence + certificate + EXPLAIN        ──► feedback (used / cited) ──► learning loop
```

### P: Progressive vectors (how data is retained)

- Each dimension is cut into 32 cells at the data's quantiles (5 bits). A vector is stored as **bit
  planes**: plane 1 holds the top bit of every dimension, plane 2 the next, and so on. Reading `p`
  planes places every coordinate in a known interval, which yields a **guaranteed lower and upper
  bound** on its distance to any query.
- Planes are laid out in SIMD blocks (32 vectors at a time) so a bound costs table lookups, and lower
  bounds are rounded *down* when packed into 8-bit tables, so the packed bound stays a valid bound.
- **Tiers**: planes 1-2 always in RAM (32 bytes per vector at d=128), planes 3-5 in RAM or memory-mapped,
  float32 originals in the existing LSM store on disk. About 64-80 bytes of RAM per vector against
  ~640 for float32 plus graph links.
- **Writes are O(d)**: quantise and append. No graph to repair, so inserts drop from milliseconds to
  microseconds. Deletes and MVCC versions become **visibility bitmaps** evaluated in the scan.
- **Cells live per segment**: each LSM segment carries its own cell edges, so bounds stay valid as data
  drifts, and compaction re-fits the edges.
- **Consolidation**: on write, a near-duplicate (bounds prove it within ε of an existing vector) becomes
  an alias with its own provenance rather than a second vector.

### V: Verified search (how it finds)

- **Proof mode** (multi-step kNN; Seidl and Kriegel, 1998): compute lower bounds from planes 1-2 for
  every vector in scope; visit candidates in lower-bound order, read further planes only while a
  candidate's bound still straddles the current k-th best, read float32 only for the last few; stop
  when the k-th exact distance is below the next lower bound. This performs the provably minimal
  number of refinements for the bounds available.
- **Filters are masks.** The payload index (Stage 1) emits a bitmap that is ANDed into the scan. A
  filter makes the scan *smaller*, so it can only get faster, at every selectivity. The whole
  ACORN-versus-traverse problem of Stage 1 disappears.
- **τ seeding**: a good k-th distance early means fewer refinements. Seeds come from the certified
  cache, a standing query, or the optional graph accelerator. A seed never weakens the proof.
- **Anytime**: if the latency budget expires, return the best so far with a **partial certificate**:
  "proven against 83% of the collection; 17% not yet examined".
- **Calibrated mode**: graph-accelerated or early-stopped search whose per-query effort is set by a
  conformal calibration on held-out queries, so recall ≥ r holds for at least 1 − α of queries drawn
  from the same distribution. It is a guarantee about the query population, stated as such, not a
  per-query proof.
- **Embarrassingly parallel**: a scan splits across cores and shards with no coordination; a graph does not.

### R: Relevance calibration (knowing when nothing is relevant)

- For every query, distances to a fixed random **background sample** (256 vectors, from planes 1-2,
  nearly free) form that query's own null distribution. Each hit is reported as how much closer it is
  than chance *for this query*: a background percentile and a gap statistic.
- When labels or feedback exist, an isotonic map turns that into a calibrated probability of relevance.
- **Abstain** when the best hit is not significantly closer than the background. The engine says
  "nothing relevant", instead of the model receiving ten unrelated chunks.

### O: Objective contracts (the API is a contract)

```
search(q, contract = {scope: tenant, snapshot: s,
                      guarantee: "proof" | {"recall": 0.98, "alpha": 0.05} | "fast",
                      latency_ms: 20, tokens: 1500, k_max: 50})
→ evidence, certificate, explain
```

The planner (today's EXPLAIN planner, extended) picks the cheapest execution that meets the contract,
and if none can, it degrades explicitly and reports which term was not met and why.

### E: Evidence assembly (what is returned)

- From up to `k_max` verified candidates, greedily choose a set that maximises coverage of the query
  minus redundancy, per token (budgeted facility location / MMR with chunk lengths known at write
  time). Stop when the marginal gain falls below a threshold: **k is chosen, not fixed**.
- Collapse aliases and near-duplicates into one item with all provenances.
- Cap any single source's share of the set (limits a poisoned or dominant source).
- Order for the model (strongest at the edges, against "lost in the middle"), with provenance:
  document, version, snapshot sequence and writer, so every answer can be reproduced and audited.

### Cross-cutting 1: the learning loop

- **Feedback API**: `feedback(query_id, used=[...], cited=[...])` updates per-document utility (Beta
  counts). Utility steers evidence selection and retention tiering, never correctness.
- **Certified semantic cache.** Cache a proven query `q` with its exact top-(k+m) set S and τ_S, the
  (k+m)-th distance; the proof guarantees every other vector is at least τ_S away. For a new query `q'`
  with δ = d(q, q'), the triangle inequality puts every other vector at least τ_S − δ from `q'`. Compute
  the exact distances from `q'` to the k+m vectors of S; if the k-th smallest is ≤ τ_S − δ, **the cached
  set provably contains the exact answer for q'**. Cost: k+m+1 distances instead of a search. (Needs a
  true metric: L2, or L2 on normalised vectors for cosine.) Our literature search found heuristic
  semantic caches with fallbacks, but no proof-carrying one.
- **Standing queries**: an agent registers "tell me when anything closer than τ arrives"; each write is
  checked against registered bounds. Retrieval becomes reactive, and cached proofs are invalidated
  precisely, rather than by time-to-live.

### Cross-cutting 2: isolation and integrity

- **Scope comes from authentication, never from the client's filter.** Each tenant is a physical
  partition with its own planes, cell edges and bitmaps; a query cannot read another tenant's bytes.
- **Write-time hub screening**: a new vector is compared with a reservoir of recent queries. If it
  would enter the top-k of an anomalous share of them (adversarial hubness), it is flagged before it is
  served. Prior work does this offline, as a scanner over a finished index; doing it on write, inside
  the engine, is ours.
- **Signed provenance** on every write, and snapshot-pinned answers for audit.

## 5. What is known, and what is ours

| Element | Prior art | Our contribution |
|---|---|---|
| Lower-bound filter-and-refine kNN | VA-file (Weber et al., 1998); optimal multi-step kNN (Seidl and Kriegel, 1998) | Applied as the default execution of a modern engine, with bit-plane tiers and per-segment cells |
| Progressive bounds from quantised codes | E-RaBitQ; SAQ/CAQ (2025); ANSMET (ISCA 2025) | Exposed to the caller as a certificate, including partial certificates under a deadline |
| Calibrated retrieval budget, abstention | "Know Before You Fetch" (2026), on the model side | Engine-side and model-free: a per-query background null computed from bit planes |
| Hubness poisoning detection | Adversarial Hubness Detector (2026), an offline scanner | Write-time screening against the live query reservoir |
| Semantic caching | Heuristic thresholds with fallbacks (ReTopK, practitioner write-ups) | **Proof-carrying cache** via the triangle inequality: none found |
| Contract API with guarantee levels | Not found in a vector database | The contract, planner and degradation reporting |

The novelty is the composition: an engine whose every component returns a bound, so the whole answer
can carry one. Individually, most mechanisms are known, and we say so.

## 6. Measured so far

From `benchmarks/experiments/RESULTS.md` (NumPy models; SIFT and GloVe from ann-benchmarks):

- **H1 holds.** Reading 4 bits per dimension, only 0.07% (SIFT 1M), 0.28% (SIFT 100k) and 0.93% (GloVe
  100k) of vectors cannot be excluded from the exact top-10. A progressive read costs 3.5 MB per query
  on SIFT 100k against 51 MB for a float32 scan (15x less) and 11x less on GloVe, for an **exact,
  proven** answer.
- **H2 fails, and that shapes the design.** Partition bounds cannot rule out regions in 100+
  dimensions (61-100% of vectors remain), so proofs come from per-vector bounds and proven search is
  linear in the vectors in scope. Its speed must come from bytes per vector and SIMD, which is why B1
  and B2 go together, and why scoping (tenants, filters) is a feature rather than a cost.

## 7. Scorecard: how PROVE is judged

| Axis | Metric | Target | Kill or amend if |
|---|---|---|---|
| Correctness | Proof-mode violations against brute force | 0 in 10,000 queries per dataset | any violation (a bug, by definition) |
| Correctness | Calibrated mode: achieved recall ≥ r | in ≥ 1 − α of trials | coverage below 1 − α |
| Efficiency | Bytes read per proven query vs float32 scan | ≤ 1/10 | > 1/5 |
| Efficiency | Proven top-10, 1M × 128-d, 4 cores | ≤ 5 ms | > 20 ms: proof mode limited to scopes ≤ 1M |
| Efficiency | Insert latency | ≤ 20 µs (today 6.5 ms) | > 200 µs |
| Efficiency | RAM per vector, d = 128 | ≤ 80 B (today ~640) | > 160 B |
| Output | Tokens at equal nDCG@10 vs top-k (BEIR) | ≥ 30% fewer | < 10% fewer |
| Output | Abstention AUROC on queries with no relevant document | ≥ 0.80 | < 0.65 |
| Learning | Certified-cache hit rate on near-duplicate query logs; violations | report; 0 | any violation |
| Security | Cross-tenant leakage under an adversarial filter suite | 0 | any |
| Security | Crafted-hub detection recall at ≤ 1% false positives | ≥ 0.8 | < 0.5 |
| Retention | Write → visible | ≤ 1 ms | > 10 ms |

## 8. What we keep, rebuild and park

| Part | Decision | Reason |
|---|---|---|
| WAL, LSM segments, recovery | **Keep**; segments also store bit planes and cell edges | Proven, tested, already the cold tier |
| MVCC | **Keep the model**, re-implement visibility as bitmaps | Per-key Python checks were the Stage 1 bottleneck |
| Payload index | **Keep**; emit bitmaps | Becomes the filter-mask producer |
| Planner and EXPLAIN | **Keep and extend** into the contract planner | Already the right idea |
| BM25, fusion, Raft, server, site, book | **Keep** | Orthogonal to the change |
| Vector data plane | **Rebuild in Rust**: plane layout, SIMD bound kernels, multi-step refinement, bitmaps | It is the hot path; Python was 20x slower than C++ at Stage 0 |
| HNSW (Python) | **Park** as an optional τ seeder | Not needed for proofs; may return as a Rust accelerator for very large scopes |
| PQ, ACORN | **Park** | Superseded by bit planes and by filter masks |

Python stays the control plane: contracts, planning, evidence assembly, API. Rust becomes the data plane.

## 9. Phases

| Phase | Work | Exit criterion |
|---|---|---|
| A. Prove the remaining bets | H3: relevance calibration and abstention on BEIR (SciFact, NFCorpus, FiQA) with an open embedding model. H4: certified-cache hit rate on a near-duplicate query log. H5: Rust SIMD bound-kernel throughput. H6: evidence selection, tokens vs nDCG | Each passes its scorecard line, or the framework is amended in writing |
| B. Progressive storage and proof mode | Bit planes and cell edges in segments, visibility and filter bitmaps, multi-step proof search in Rust, Python API | 0 proof violations; ≤ 1/10 bytes; insert ≤ 20 µs |
| C. Contracts | Contract planner, anytime partial certificates, calibrated mode | Contract met or degradation reported, on every query of the suite |
| D. Relevance and evidence | Background-null calibration, abstention, budgeted evidence selection, provenance | Output scorecard lines |
| E. Retention and learning | Alias consolidation, tiering, feedback utility, certified cache, standing queries | Cache: 0 violations; tier RAM target |
| F. Isolation and integrity | Physical tenant partitions, write-time hub screening, signed provenance | Security scorecard lines |
| G. Scale-out | Sharded scans over Raft groups; graph accelerator only if a measured scope needs it | Linear scaling across shards |

Every phase follows the existing protocol: research note, plan, tests first, measured before and
after, logged results, book chapter.

## 10. Risks

- **The SIMD kernel may not reach the latency target.** H5 tests it before Phase B; the fallback limits
  proof mode to smaller scopes and leans on calibrated mode.
- **Bounds loosen on harder embeddings** (GloVe needed quantile cells; 3-bit refinement rose to 11.6%).
  Mitigation: adaptive cells per segment; measure on modern text-embedding models in Phase A.
- **Calibration needs labels.** The background null works without them; isotonic calibration needs
  feedback or a labelled set.
- **Scope of the rebuild.** The data plane is rewritten; the rest of the system is kept. Phase A is cheap
  and decides whether Phase B is worth it.

## Sources

- Seidl and Kriegel, *Optimal multi-step k-nearest neighbor search*, SIGMOD 1998.
- Weber, Schek and Blott, *A quantitative analysis and performance study for similarity-search methods in high-dimensional spaces* (VA-file), VLDB 1998.
- [SAQ: Pushing the Limits of Vector Quantization](https://arxiv.org/html/2509.12086) (summarises E-RaBitQ and CAQ progressive estimators).
- [ANSMET: ANN search with near-memory processing](https://people.iiis.tsinghua.edu.cn/~huanchen/publications/ansmet-isca25.pdf), ISCA 2025.
- [Know Before You Fetch: Calibrated Retrieval-Budget Allocation for RAG](https://arxiv.org/abs/2606.29959), 2026.
- [Adversarial Hubness Detector](https://arxiv.org/abs/2602.22427), 2026; [Black-Hole Attack from Embedding Space Defects](https://arxiv.org/pdf/2604.05480), 2026.
- [ReTopK: similarity-guided top-k reuse](https://arxiv.org/pdf/2607.27692), 2026; [KGCache](https://arxiv.org/pdf/2608.07954), 2026.
- [Qdrant: filtered vector search and ACORN](https://qdrant.tech/blog/filtered-vector-search-acorn/).
