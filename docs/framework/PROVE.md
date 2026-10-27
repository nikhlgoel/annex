# PROVE v2: a proof-carrying memory engine for AI systems

- **Status**: Proposed, revised (2026-10-27). Nothing here is implemented in the engine yet.
- **Supersedes**: PROVE v1 (commit `bc83131`), which this version audits in section 1.
- **Evidence**: `benchmarks/experiments/RESULTS.md`: 9 experiments, every number below comes from them
  or from a cited source.

---

## 1. Audit of v1: what was tested, and what was wrong

v1 was written after two experiments. It was then attacked with seven more, on two vector benchmarks
and three text-retrieval datasets embedded with a modern model.

| v1 claim | Test | Result | Change in v2 |
|---|---|---|---|
| Bit-plane bounds prove the exact top-k at ~1/10 of brute-force bytes | E1: run the real algorithm, check every answer | **Confirmed**: 0 violations in 250 queries; 11-15x fewer bytes | Kept; now the core |
| "15x fewer bytes" shows the approach is efficient | Compare with the real alternatives | **Framing was flattering**: a graph reads fewer bytes at 1M+, and binary + rerank reads ~1.2x fewer on text embeddings (with no guarantee) | Compare against the strongest alternative, state the guarantee being bought |
| Speed must come from bytes per vector and SIMD | H5: Rust AVX2/AVX-512 kernel | **Confirmed**: 1M vectors in 0.87 ms (4 cores), 0.44 ms per query batched | Execution becomes a pillar (E) |
| Uniform cells, random rotation | E2: PCA + variance-based bit allocation | **v1 missed a 10x gain**: undecided vectors 23% → 2.3% (text), 13.5% → 1.6% (SIFT) | Representation is data-adaptive per segment |
| R: "closer than chance" detects that nothing relevant was found | H3 on SciFact and NFCorpus | **Wrong**: AUROC 0.53-0.73; 92% of unanswerable queries still look highly significant; a small cross-encoder does not fix it | The engine no longer claims relevance verdicts; it exposes signals and hooks |
| E: evidence selection saves ≥30% of tokens | H6 under word budgets | **Not supported**: MMR hurt, de-duplication found nothing to remove, only 11-39% of budget words were relevant under any policy | Demoted to measured packing features; quality depends on models, not on the engine |
| A proven semantic cache is a major feature | H4 on 2,000 real paraphrase pairs | **Sound but rarely applicable**: 0 wrong hits, but 0.2-4% reuse at practical sizes (paraphrases move 100x further than neighbour gaps) | Downgraded to exact repeats plus write-driven invalidation |
| Calibrated-recall mode is our contribution | Literature | **Prior art**: ConANN (VLDB 2025), DARTH (SIGMOD 2026) | Adopted and cited, not claimed |
| Exact hybrid fusion is open | Literature | **Prior art**: EAHR (2026 preprint), WAND/MaxScore, Threshold Algorithm | Adopted and cited |
| Exactness improves answers | Literature | **Unproven**: recall@k tracks answer quality poorly ("ANN Search: Recall What Matters", 2026) | The proof is sold as correctness, filter safety, determinism and audit, not as better answers |
| Missing | Research on the surrounding stack | v1 ignored time, provenance, erasure, embedding-model migration, inner product, encryption, and the LLM's prompt cache | Added: Retention pillar (R), stack map (section 5) |

**The lesson.** v1's strongest ideas were the ones closest to the machine; its weakest were claims about
relevance, which embeddings and models decide, not the engine. v2 keeps the engine to what it can
guarantee and measure.

## 2. What the engine controls, and what it does not

| The engine controls (and v2 guarantees or measures) | The engine does not control (v2 provides hooks, not claims) |
|---|---|
| Fidelity to the embedding: the exact answer, with a proof | Whether the embedding ranks the right document first |
| Filters and tenants: never silently wrong at any selectivity | Whether a document is relevant to the user's need |
| Freshness: write → visible in microseconds | Whether the model uses the context well |
| Cost: RAM per vector, bytes per query, CPU per query | The embedding model's quality |
| Determinism and audit: snapshot, provenance, reproducibility | |
| Memory semantics: time, provenance, consolidation, erasure | |

**Objective.** For a query under a contract, return the exact (or contractually bounded) answer within
scope, as cheaply as the hardware allows, with a certificate and provenance, and never be silently
wrong. Quality improvements (hybrid lexical, rerankers, feedback) plug in on top, and are measured
before they are claimed.

## 3. The framework: P · R · O · V · E

```
 agent / app ──► contract {scope from auth, guarantee, latency, tokens}  (native API, or an MCP tool)
                         │
                ┌────────▼─────────┐
                │ O  Objective     │  plans the cheapest execution meeting the contract
                └────────┬─────────┘
      ┌──────────────────▼───────────────────┐       ┌──────────────────────────────┐
      │ V  Verified search                   │◄─────►│ R  Retention semantics       │
      │    bounds → refine → proof           │       │    time, provenance, groups, │
      └──────────────────┬───────────────────┘       │    erasure, model migration  │
      ┌──────────────────▼───────────────────┐       └──────────────────────────────┘
      │ P  Progressive representation        │
      │    adaptive bit slices per segment   │
      └──────────────────┬───────────────────┘
      ┌──────────────────▼───────────────────┐
      │ E  Execution on hardware             │  SIMD · batching · NUMA · NVMe · GPU · WASM
      └──────────────────────────────────────┘
   cross-cutting: quality interface (hybrid, rerank hooks, signals) · isolation and integrity · learning loop
```

### P: Progressive representation

- **Per segment**, fit a PCA rotation on a sample and give each component
  `round(0.5 log2(variance / θ))` bits (reverse water-filling) for a schedule of budgets, e.g. 1, 1.5, 2,
  2.5, 3 and 4 bits per dimension on average. Quantile cell grids are dyadic, so each level refines the
  previous one, and the levels are stored as **slices**: slice 1 holds level 1, slice 2 only the extra
  bits, and so on. The rotation is orthogonal, so distances and therefore bounds are exact. *(E2: 10x
  fewer undecided vectors on text and SIFT; on a flat spectrum, as in GloVe, the allocation falls back
  to near-uniform by itself.)*
- **RAM**: slice 1 (48 bytes per vector at d = 384, 16 at d = 128) is always hot; slices 2-4 hot or warm;
  float32 originals cold in the LSM store. Against float32 that is 25-32x less hot memory per vector.
- **Writes**: rotate (d² multiply-adds, about 20 µs at d = 384, batched), quantise, append. No graph to
  repair. Deletes and versions are bits in a visibility bitmap.
- **Drift**: each segment carries its own rotation and cells; compaction refits them; bounds stay valid
  throughout.
- **Models**: Matryoshka models already order dimensions by importance; native binary or int8
  embeddings are accepted, but float input is kept when available because it gives tighter cells.

### R: Retention semantics (what is kept, and what it means)

The original goal, "retaining and finding the proper output", lives here. Agent memory is not a bag of
vectors:

- **Two clocks.** Transaction time (when we learned it: the existing MVCC sequence) and valid time (when
  it was true). "What did the agent know on Tuesday?" and "what was true on Tuesday?" are different
  queries. (Prior art: SQL:2011 temporal tables; Zep's bi-temporal graph.)
- **Provenance on every version**: source, writer, trust tier, and signature. Output caps any single
  source's share, and trust is bounded by provenance rather than by confident-sounding content
  (after the min(provenance, content) rule of Nous, 2026).
- **Group, never merge.** Near-duplicates (proven within ε by bounds) form a group that keeps every member
  and provenance. They are shown once, never deleted: templated documents that differ only in a number
  must stay distinct.
- **Supersession, not overwrite.** A newer fact links to the one it supersedes; both remain queryable in
  time.
- **Erasure.** A legal delete purges every version past the snapshot horizon, plus caches and standing
  queries that reference it, and leaves an auditable tombstone.
- **Embedding-model migration.** One document can hold several embedding spaces: dual-write, background
  re-embed, evaluate, cut over, with an adapter bridge (Drift-Adapter, EMNLP 2025) while it runs. Today,
  every vector database forces a full re-index.

### O: Objective contracts

```
search(q, contract = {snapshot | as_of_valid_time,
                      guarantee: "proof" | {"recall": 0.98, "alpha": 0.05} | "fast",
                      latency_ms, tokens, k_max})          # scope comes from authentication
→ results, certificate, provenance, explain
```

- `proof`: exact answer with a certificate (V). `calibrated`: conformal guarantee over the query
  distribution, adopted from ConANN and DARTH. `fast`: best effort, labelled as such.
- If the deadline arrives first: a **partial certificate**, "proven against 83% of the scope".
- If no plan can meet the contract: an explicit degradation saying which term failed and why. Never silent.
- Exposed natively (Python, HTTP) and as an **MCP tool server**, so any agent framework can use the
  engine as memory without glue code.

### V: Verified search

- **Best-first multi-level refinement**: pop the smallest current bound; refine that vector one slice;
  an exact pop is final. Refinements are minimal for the bounds available (Seidl and Kriegel, 1998).
  *(E1: 0 violations.)*
- **Filters, tenants and visibility are bitmaps** ANDed into each SIMD block, so a filter makes the scan
  smaller at any selectivity. This removes the filtered-graph dilemma measured in Stage 1: walking only
  matching nodes dropped recall to 0.06 at 0.1% selectivity, and walking everything kept recall but visited
  the whole graph.
- **Inner product** as well as L2: interval arithmetic bounds `q·x` just as it bounds `|q − x|`.
- **Exact hybrid**: rank-safe BM25 bounds (MaxScore/WAND) plus bound-based rank fusion (EAHR), so the
  fused top-k is exact too.
- **Composable proofs**: shards scan independently, share the running k-th distance, and the global
  certificate is the conjunction of shard certificates.
- **Scope ceiling (honest)**: a proof is linear in the vectors in scope. At d = 128 one 4-core pass covers
  1M vectors in about 1 ms; at d = 768 and 10M vectors it is tens of milliseconds. Above that, contracts
  route to `calibrated`, or to a graph accelerator for huge, unfiltered scopes.

### E: Execution on hardware

| Layer | Design rule | Evidence or source |
|---|---|---|
| CPU SIMD | Lookup-table kernels with runtime dispatch: AVX2 (`pshufb`), AVX-512 (`vpermb`: 64-entry tables), NEON/SVE2 (`tbl`), WASM SIMD128 (`i8x16.swizzle`) | H5: 0.87 ms per 1M vectors; Quicker ADC; Elastic simdvec |
| Batching | Several queries per pass over the codes; agents' multi-query fan-outs are natural batches | H5: 2x throughput at 4-8 queries per pass |
| Memory | Huge pages for slices, NUMA-local partitions, prefetch; the scan is bandwidth-bound (~19 GB/s on this VM) | H5 |
| Exact stage | Few vectors; FMA, or AMX/VNNI matrix units when refining batches | H5 CPU flags; Elastic's 7-bit VNNI note |
| Storage | Cold slices and originals via `io_uring` and an explicit buffer pool, not `mmap` | Crotty et al., CIDR 2022; DiskANN-family I/O studies |
| Object storage | Cold segments in S3-class storage (~$0.02/GB against ~$5/GB of RAM); slices are sequential, so range reads suit them | turbopuffer's architecture |
| GPU | The same scan at 1-3 TB/s; batch offload; CAGRA only for huge unfiltered scopes | cuVS guidance: brute force when exact results are required |
| Edge | The kernel compiled to WASM: private, on-device agent memory in a browser | EdgeVec, WebANNS show the demand |

### Cross-cutting: the quality interface (honest)

- The engine reports **signals** (score gaps, rank stability) without calling them relevance, because
  H3 shows embedding-only signals reach AUROC 0.53-0.73 at best.
- **Hooks**: a reranker stage (cross-encoder or LLM judge) under the same contract budget; per-tenant
  isotonic calibration learned from `feedback(used, cited)`. Each must beat measured baselines before it
  is enabled by default.
- **Prompt-cache-aware packing**: deterministic ordering and stable chunk boundaries raise the provider's
  prefix-cache hit rate. Cached input tokens cost roughly a tenth of uncached ones (RAGCache, Cache-Craft;
  verify current provider prices). This replaces v1's "best evidence at the edges" heuristic, which
  scatters the cache.

### Cross-cutting: isolation and integrity

- **Tenants are physical partitions** with their own slices, rotation and bitmaps; scope comes from
  authentication, never from a client filter.
- **Encryption at rest per tenant.** Embeddings can be inverted back to text (ALGEN, 2025), and lossy
  codes still leak.
- **Write-time hub screening** against a reservoir of recent queries: flag and cap rather than block.
  Detection is known to be partial against targeted hubs (Black-Hole attack, 2026).
- Provenance caps in output; signed writes; snapshot-pinned answers for audit.

### Cross-cutting: the learning loop (the three further pieces, after testing)

| Piece | Finding | Role in v2 |
|---|---|---|
| Proven semantic cache | H4: never wrong, but reusable for only 0.2-4% of paraphrases (23% when caching the top-1000) | Exact-repeat cache whose entries are invalidated precisely by writes; the large-neighbourhood mode is optional for topic-repetitive workloads |
| Standing queries | Each write is checked against registered `(q, τ)` with slice-1 bounds, cheap per write | Reactive memory ("tell me when"), plus precise cache invalidation. Continuous queries are known from streaming databases; combining them with proofs is ours |
| Poisoning screening | Offline detectors exist and are partial | Write-time flagging, provenance caps, and audit, without overclaiming |

## 4. Where ANNEX fits

| Product | Approach | What ANNEX does differently |
|---|---|---|
| Pinecone, Qdrant, Milvus, Weaviate | Graph or partition indexes, approximate | Exact with a proof; filters cannot degrade recall; O(d) writes; 25-32x less hot RAM |
| turbopuffer | Object-storage-first, centroid index, approximate | Same cost thinking for the cold tier, with proofs and memory semantics |
| LanceDB, sqlite-vec, Chroma | Embedded stores | Embedded *and* server *and* WASM from one kernel, with proofs and time |
| Zep, Mem0, Letta | Memory layers built on top of databases | Memory semantics (time, provenance, erasure) inside the engine, under its guarantees |

**Where it should not compete:** a single 100M+ vector unfiltered index at sub-millisecond latency.

## 5. The stack, layer by layer

| Layer | What ANNEX meets there | Rule |
|---|---|---|
| Hardware | SIMD units, cache and DRAM bandwidth, NUMA, NVMe, GPU, matrix units | Spend bytes, not pointer chases; batch |
| OS | Page cache, huge pages, `io_uring`, threads | Own the buffer pool; pin hot slices |
| Language | Rust data plane, Python control plane (PyO3), C ABI, WASM | Unsafe SIMD only behind tested safe interfaces, with scalar references |
| Engine | WAL, LSM segments, MVCC, payload bitmaps, planner | Keep what Stages 0-1 proved; rebuild the vector data plane |
| Embedding models | Dimensions, Matryoshka ordering, binary/int8 outputs, versions | Adapt per segment; support several spaces per document |
| Rankers | BM25, cross-encoders, LLM judges | Hooks under contract budgets; measured before default |
| LLM | Context window, prefix cache, token price | Deterministic packing; provenance travels with each chunk |
| Agent / protocol | MCP tools, multi-query fan-out, memory writes | Contracts as tool arguments; fan-outs as batches |

## 6. Other ways considered

| Approach | Strength | Why it is not the core |
|---|---|---|
| Graphs (HNSW, DiskANN, CAGRA) | Sublinear search at huge scale | No proof; slow writes; under filters either recall collapses or the walk visits the whole graph (Stage 1: 0.06 recall, or 20k of 20k nodes, at 0.1% selectivity); kept as an optional accelerator |
| Partitions (IVF, SPANN, SPFresh) | Disk-friendly, cheap | Region bounds fail in high dimensions (H2); used only for routing in calibrated mode |
| Trees, LSH | Classical guarantees | Collapse in high dimensions (same effect as H2) |
| Binary or RaBitQ + rerank | Very cheap first pass | Estimates, not bounds; our slice 1 plays the same role and adds the proof |
| Learned sparse (SPLADE, Seismic) | Strong quality, interpretable | A ranker to plug in; WAND-style bounds make it compatible with proofs |
| Late interaction (ColBERT, PLAID) | Best single-stage quality | Storage-heavy; **research track**: MaxSim has interval bounds, so a proof-carrying late-interaction engine is plausible |
| Generative retrieval (DSI) | No index | Cannot absorb writes; no guarantees |
| Long context instead of retrieval | Simple | Token cost; retrieval still decides what goes in |
| Retrieval inside attention (KV caches) | Same top-k mathematics | Future market for the inner-product kernel |
| Knowledge graphs (Graphiti) | Relations and time | Time and provenance adopted into R; graph traversal is not the core |

## 7. What is known, and what is ours

| Element | Prior art | Ours |
|---|---|---|
| Lower-bound filter-and-refine; optimal multi-step kNN | VA-file and Seidl-Kriegel (1998) | Bounds from data-adaptive (PCA + rate-allocated) progressive slices, per segment |
| Progressive bounds from codes | E-RaBitQ, SAQ/CAQ, ANSMET | Certificates surfaced to callers, including partial ones under a deadline |
| Fast-scan SIMD lookup kernels | Quicker ADC, FAISS fastscan, Elastic simdvec | Bound-preserving rounding; the same kernel from AVX-512 down to WASM |
| Conformal or declarative recall | ConANN, DARTH | Used as the `calibrated` contract level |
| Exact hybrid fusion | WAND/MaxScore, TA, EAHR | Integrated with dense proofs |
| Bi-temporal memory, provenance trust | SQL:2011, Zep, Nous, SAGE-Mem | Inside the engine, under its snapshot and proof machinery |
| Embedding migration | Drift-Adapter; blue-green re-index | Several spaces per document as a storage feature |
| Prompt-cache-aware RAG | RAGCache, Cache-Craft | Deterministic packing as an engine output mode |
| Proof-carrying cache, standing queries with proofs | Heuristic semantic caches; continuous kNN | Proven reuse and precise invalidation (measured: niche but exact) |
| A contract API with guarantee levels and partial certificates | Not found | Ours |

The contribution is an engine in which every component returns a bound, so the whole answer carries
one, and which treats agent memory semantics as first-class. Most mechanisms individually are known,
and are cited.

## 8. Scorecard

| Axis | Metric | Target | Measured so far |
|---|---|---|---|
| Correctness | Proof violations against brute force | 0 | 0 / 250 (E1) |
| Correctness | Filtered recall at 0.1% selectivity, without visiting every node | 1.000 by construction | Graph today: 0.06 (acorn) or a whole-graph walk (traverse) |
| Cost | Bytes per proven query vs float32 scan | ≤ 1/10 | 1/11 to 1/15 measured (E1); ~1/25 estimated with allocation (E2) |
| Cost | Bytes vs binary + rerank at recall 1.0 | ≤ 1.5x, with a guarantee | 0.26-0.46x on SIFT/GloVe; ~1.2x on text (estimated from E2, E7) |
| Speed | First pass, 1M × 128-d, 4 cores | ≤ 1 ms | 0.87 ms; 0.44 ms per query batched (H5) |
| Speed | Proven top-10 end to end, 1M × 384-d | ≤ 5 ms | To measure (Phase B) |
| Writes | Insert → visible | ≤ 50 µs | Python HNSW today: 6.5 ms |
| Memory | Hot RAM per vector, d = 384 | ≤ 64 B | Design: 48 B for slice 1 |
| Memory semantics | Bi-temporal and erasure test suites | 100% pass | To build |
| Isolation | Cross-tenant leakage, adversarial suite | 0 | To build |
| Quality hooks | Each hook beats its baseline before it is a default | Yes | H3, H6 baselines recorded |
| End to end | LongMemEval and a QA set with a fixed LLM: accuracy and tokens | Report, with audit caveats | To run |

## 9. Keep, rebuild, park

| Part | Decision |
|---|---|
| WAL, LSM, recovery, MVCC model, payload index, planner/EXPLAIN, BM25, Raft, server, site, book | **Keep.** MVCC visibility and payload filters become bitmaps |
| Vector data plane | **Rebuild in Rust**: slices, per-segment PCA allocation, bitmaps, best-first proof search, batched SIMD kernels with runtime dispatch |
| Python HNSW, PQ, ACORN | **Park.** The graph may return as a Rust accelerator for huge unfiltered scopes |

## 10. Phases

| Phase | Work | Exit |
|---|---|---|
| A (mostly done) | 9 experiments. Remaining: Rust end-to-end proof prototype at 1M/10M with filters; 768/1024-d and Matryoshka models; a GPU run if hardware is available | Section 8 rows that are "to measure" in Phase A |
| B | Rust data plane and Python API; replaces the vector path behind the existing `Collection` | 0 violations; latency and memory targets |
| C | Contracts, partial certificates, calibrated level, EXPLAIN certificates, MCP server | Every query meets its contract or reports precisely why not |
| D | Retention semantics: two clocks, provenance, groups, supersession, erasure, multiple spaces | Temporal and erasure suites |
| E | Exact hybrid, quality hooks, cache-aware packing, feedback calibration | Each hook beats its recorded baseline |
| F | Tenant partitions, encryption, hub screening, provenance caps | Security suites |
| G | Sharded proofs, object-storage tier, GPU path, WASM build | Linear scaling; edge demo |
| Research | Proof-carrying late interaction; learned relevance calibration from feedback | Paper-grade results or dropped |

## 11. Risks and open questions

- **Numbers come from a shared 4-vCPU VM** and NumPy models; Phase B must reproduce them in the engine.
- **High-dimensional models** (768-1536-d): slice-1 bytes grow linearly with d, so the proof-scope ceiling
  drops. Matryoshka ordering and allocation should offset part of it; measure in Phase A.
- **Flat spectra** (GloVe-like) gain nothing from allocation; there the bounds rely on more bits.
- **Quality is mostly outside the engine.** v2 commits to measuring hooks, not to promising answers.
- **Scope**: Phases B-D are a large rebuild of the data plane. Phase A's remaining checks are cheap and
  come first.

## Sources

- Seidl and Kriegel, *Optimal multi-step k-nearest neighbor search*, SIGMOD 1998. Weber, Schek and Blott (VA-file), VLDB 1998.
- [SAQ (E-RaBitQ, CAQ)](https://arxiv.org/html/2509.12086); [ANSMET, ISCA 2025](https://people.iiis.tsinghua.edu.cn/~huanchen/publications/ansmet-isca25.pdf); [Quicker ADC](https://arxiv.org/pdf/1812.09162); [Elastic simdvec](https://www.elastic.co/search-labs/blog/vector-search-simd-optimization-simdvec); [Elastic BBQ SIMD](https://www.elastic.co/search-labs/blog/bbq-vector-comparison-simd-instructions).
- [ConANN, VLDB 2025](https://www.vldb.org/pvldb/vol19/p29-horchidan.pdf); [DARTH, SIGMOD 2026](https://arxiv.org/pdf/2505.19001).
- [EAHR: exact adaptive hybrid retrieval](https://arxiv.org/pdf/2608.07152).
- [ANN Search: Recall What Matters](https://arxiv.org/html/2606.04522v1).
- [RAGCache](https://arxiv.org/pdf/2404.12457); [Cache-Craft](https://arxiv.org/html/2502.15734v1); [Fusion RAG Cache](https://arxiv.org/pdf/2601.12904).
- [Drift-Adapter, EMNLP 2025](https://arxiv.org/pdf/2509.23471).
- [Nous: provenance-capped memory](https://arxiv.org/pdf/2606.22030); [SAGE-Mem, ICML 2026](https://icml.cc/virtual/2026/67447); [Mem0 benchmark survey](https://mem0.ai/library/agent-memory/ai-memory-benchmarks-in-2026).
- [Adversarial Hubness Detector](https://arxiv.org/abs/2602.22427); [Black-Hole attack](https://arxiv.org/pdf/2604.05480); [ALGEN embedding inversion](https://arxiv.org/pdf/2502.11308).
- [turbopuffer architecture](https://jxnl.co/writing/2025/09/11/turbopuffer-object-storage-first-vector-database-architecture/); [cuVS CAGRA guide](https://docs.nvidia.com/cuvs/user-guide/api-guides/indexing-guide/cagra); [I/O optimisations for disk ANN](https://arxiv.org/pdf/2602.21514); [FreshDiskANN](https://arxiv.org/pdf/2105.09613).
- [WebANNS](https://arxiv.org/html/2507.00521v2); [EdgeVec](https://docs.rs/crate/edgevec/0.9.0).
- Crotty, Leis and Pavlo, *Are You Sure You Want to Use MMAP in Your Database Management System?*, CIDR 2022.
- [Qdrant on filtered search](https://qdrant.tech/blog/filtered-vector-search-acorn/); [Matryoshka Representation Learning](https://arxiv.org/pdf/2205.13147).
