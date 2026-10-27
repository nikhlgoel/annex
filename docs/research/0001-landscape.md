# Research 0001: what the field says ANNEX should add, fix or verify

Dated 2026-10-27. Sources are blogs, vendor pages and arXiv papers; vendor numbers are
directional only. Each item says what to do and how it will be measured.

| # | Finding | Source | Action for ANNEX | Metric |
|---|---|---|---|---|
| 1 | HNSW is still the strong baseline on SIFT/GloVe; no independent 2026 leaderboard was retrieved | [ANN-Benchmarks](https://arxiv.org/pdf/1807.05614) | Run SIFT1M and GloVe against hnswlib and FAISS in `benchmarks/` | recall@10 vs QPS curve |
| 2 | Strict recall@k targets cost many more distance computations than looser targets | [arXiv 2606.04522](https://arxiv.org/html/2606.04522v1) | Report recall@10 and distance-computation count per query | distance calls/query |
| 3 | RaBitQ needs no codebook training and gives tighter estimates than PQ at equal bits; extended B-bit variants trade bits for recall | [LanceDB](https://lancedb.com/blog/feature-rabitq-quantization), [Zvec](https://zvec.org/en/blog/2026-09-08-zvec-rabitq/), [VLDB](https://www.vldb.org/pvldb/vol19/p3454-shi.pdf) | Prototype RaBitQ beside PQ in the Rust kernel | recall vs bytes/vector, build time |
| 4 | Semi-restrictive filters are the hard case for HNSW; fixes are ACORN-style expansion, extra edges, or scan fallback | [Qdrant](https://qdrant.tech/blog/filtered-vector-search-acorn/), [Elastic](https://www.elastic.co/search-labs/blog/filtered-hnsw-knn-search) | Add neighbour-of-neighbour expansion; benchmark across 0.1% to 50% selectivity | recall at fixed latency per selectivity |
| 5 | BEIR: simple score averaging was the most robust hybrid fusion; RRF is the vendor default | [BEIR reference](https://arxiv.org/pdf/2306.07471) | Re-test ADR-0005 (RRF) against convex combination on a BEIR subset | nDCG@10 |
| 6 | Learned sparse (SPLADE) rivals cross-encoders but costs far more to encode | [SPLADE-v3 / BEIR](https://arxiv.org/pdf/2306.07471) | Out of scope for the engine; document as an extension point | n/a |
| 7 | Cross-tenant leakage and corpus poisoning are the named vector-store risks (OWASP LLM08) | [Mend](https://www.mend.io/blog/vector-and-embedding-weaknesses-in-ai-systems/) | Audit the filter DSL: a caller-supplied filter must not override a server-enforced tenant filter. Add tests | adversarial filter test count |
| 8 | Filter injection is under-documented in the literature | same | Treat as our own research gap and write it up | n/a |
| 9 | Deterministic simulation with a seed, pluggable clock/IO and always-on assertions reproduces any failure exactly | [TigerBeetle](https://docs.tigerbeetle.com/about/vopr), [protocol-aware DST](https://tigerbeetle.com/blog/2026-08-20-protocol-aware-dst) | Extend `ClusterSimulator` with seeded fault schedules, per-step invariant checks and a linearizability check of client histories | seeds run, invariants checked |
| 10 | Embedded rivals are sqlite-vec (single file, WASM) and LanceDB (disk-native); concurrent writes are their weak point | [Actian](https://www.actian.com/blog/developer/comparing-embedded-vector-databases/), [aloa](https://aloa.co/ai/comparisons/vector-database-comparison/best-embedded-vector-databases) | Document and test our concurrent-write story (one writer, snapshot readers) | concurrent read/write throughput |

## Not found, so not claimed
- A current independent leaderboard for hnswlib vs FAISS (check ann-benchmarks.com directly).
- A Raft-specific simulation case study (TigerBeetle uses Viewstamped Replication).
- Any head-to-head of RRF vs SPLADE vs reranked pipelines on one dataset.
