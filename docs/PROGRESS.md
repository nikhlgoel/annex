# Progress log

A dated record of what was built, what it cost, and what was learned. The
[roadmap](ROADMAP.md) says where this is going; this file says where it has
been. Entries are appended, never rewritten.

Status of the eight-phase plan:

| Phase | Scope | Status |
|---|---|---|
| P0 | Design and scope | Complete |
| P1 | Storage core — WAL, segments, LSM, recovery | Complete |
| P2 | Vector indexes — HNSW, product quantisation, spaces | Complete |
| P3 | Query and concurrency — filters, BM25, fusion, planner, MVCC | Complete |
| P4 | Surfaces and measurement — HTTP, CLI, Docker, CI, benchmarks | Complete |
| P5 | Distribution — Raft, compaction, membership, transports | Complete |
| P6 | Performance — native kernels, mmap segments, filter-aware entry points | **In progress** |
| P7 | Productisation — multi-tenancy, ingestion, evaluation surface | Not started |

---


## Stage 1: filtered search (2026-10-27)

Plan: [`docs/plans/0003-filtered-search.md`](plans/0003-filtered-search.md). Results:
[BENCHMARKS.md](BENCHMARKS.md#stage-1-filtered-search).

Filtered queries through `Collection.search` on 20k SIFT vectors went from 20-48 ms to 0.5-3.7 ms
(7-56x) with recall 1.000, except a 1.9x gain on the one filter no index can narrow.

**Learned, the hard way:** the planned work (an ACORN-style graph walk) was not where the time was going.
Measuring the whole path showed a filtered query cost 22-31 ms against 1.9 ms unfiltered, because the filter
predicate ran in Python over every version before each exact scan, and because selectivity was a fixed guess.
The graph change cut distance computations 35x at 2% selectivity and moved wall-clock by 1.1x; the payload
index and measured selectivity moved it 8-56x. Profile the path the user runs, not the component you were
asked about.

**Setback:** the first acorn cost model fitted time to predicate calls and underpriced the walk by 2.5x
once the real, dearer predicate was in the loop; it was refitted against the end-to-end numbers.

---

## Stage 0: real-data baselines (2026-10-27)

First comparison against established engines on a standard dataset: SIFT
(128-d, L2) from the ann-benchmarks HDF5, first 20,000 vectors, 1,000 queries,
recall@10 against exact ground truth, one thread, M=16, efConstruction=200.
Harness: `benchmarks/baseline_sift.py`; results: `benchmarks/baseline-sift-n20000.json`.

At matched recall, hnswlib and FAISS-HNSW are about 16-25x faster per query and
build about 35x faster. See [BENCHMARKS.md](BENCHMARKS.md#stage-0-sift-baseline).

**Learned:** at the *same `ef`* ANNEX reports higher recall than both C++ engines
(0.987 vs 0.978 at ef=32). That is not a win until explained: the engines may
define `ef` differently, so only the recall-vs-QPS curve is comparable. Open item.

---

## P6 — Performance (in progress)

**Done: the native kernel.** Shipped `annex-kernel`, a Rust crate exposed
through PyO3, and routed two operations to it.

The interesting part is what the measurement said *before* any code was routed.
The plan had been "rewrite distances in Rust and get an order of magnitude". The
numbers refused:

| Operation | NumPy | Rust | Speedup |
|---|---:|---:|---:|
| gather 8 rows | 3.4 µs | 1.6 µs | **2.16×** |
| gather 16 rows | 3.7 µs | 2.2 µs | **1.68×** |
| gather 64 rows | 5.3 µs | 5.8 µs | 0.92× |
| gather 256 rows | 13.3 µs | 19.4 µs | 0.69× |
| scan 50,000 rows | 311 µs | 3,881 µs | **0.08×** |
| top-10 of 50,000 | 96.2 µs | 40.3 µs | **2.38×** |

NumPy's dense scan is a BLAS `sgemv` and is not beatable with a scalar loop. But
the gather of 16–32 neighbours that an HNSW expansion actually performs spends
most of its time allocating a temporary the Rust kernel never creates. So the
kernel took the small gather and the top-k, and left the scan alone. Recorded as
[ADR-0007](adr/0007-rust-kernel-scope.md).

End to end, with recall identical to three decimal places:

| | NumPy | Rust kernel | Change |
|---|---:|---:|---:|
| queries/sec at `ef=32` | 1,568 | 1,796 | **+15%** |
| queries/sec at `ef=128` | 437 | 597 | **+37%** |
| recall@10 at `ef=32` | 0.977 | 0.977 | unchanged |
| recall@10 at `ef=128` | 0.994 | 0.994 | unchanged |

**Learned:** "rewrite it in a fast language" is not a plan, it is a hypothesis.
Two of the six operations got slower. Had the whole distance layer been ported
on faith, the result would have been a large diff and a net regression.

**Still open in P6:** index *construction* is untouched — 119 s for 20,000
inserts, dominated by the Python neighbour-selection heuristic rather than by
distance computation. Moving it across the FFI boundary means moving the graph
itself, which is the next substantial piece. Also open: `mmap`-backed segments,
filter-aware graph entry points, and histogram statistics for the planner.

---

## P5 — Distribution (complete)

Built Raft as a pure state machine: `tick(now)` and `handle(message, now)`
return the envelopes to send, with no threads, no sockets and no clock inside
the node. A `ClusterSimulator` supplies a virtual network with latency, loss and
partitions.

The payoff was concrete. Once the protocol was tested that way, the HTTP
transport was added **without changing a line of protocol code** — a wire codec,
two transport implementations and a service shell, all strictly outside the
state machine. Log compaction (`InstallSnapshot`) and one-server-at-a-time
membership changes landed the same way.

Verified as ordinary unit tests, not integration flakes: a minority partition
cannot advance `commit_index`; logs reconverge byte-for-byte after healing; a
follower that has fallen past the retained log is caught up by snapshot.

**Learned:** the discipline of keeping time as a parameter is what made the
failure modes testable at all. Every consensus bug worth having is a bug that
only appears under a partition.

---

## P4 — Surfaces and measurement (complete)

HTTP API, CLI, Dockerfile, CI matrix, and the benchmark harness that scores
recall against exact brute-force ground truth.

**Learned:** building the benchmark *before* tuning anything was the right
order. It immediately produced the result that shaped the whole query layer —
below a few thousand vectors, a flat BLAS scan beats the graph outright. That
one measurement is why the planner exists.

---

## P3 — Query and concurrency (complete)

MVCC versions, snapshot reads, horizon-based vacuum, optimistic transactions,
the filter DSL compiled to closures, incremental BM25, reciprocal rank fusion,
and the cost-based planner.

**Learned:** making visibility a two-integer comparison
(`born <= snapshot < dead`) is what allows the filter to run *inside* the graph
traversal. An earlier sketch applied filters after retrieval and lost most of
the top-k under a selective filter.

---

## P2 — Vector indexes (complete)

HNSW with the Algorithm-4 neighbour heuristic, product quantisation with
k-means++ codebooks and exact reranking, and the `VectorSpace` abstraction that
lets one graph implementation run over `float32` or over compressed codes.

**Learned, the hard way:** the first PQ configuration shipped at recall 0.46.
The cause was sub-space granularity, not the algorithm — 8 sub-vectors over 128
dimensions quantises 16-dimensional blocks far too coarsely. Moving to 32
sub-vectors and raising the rerank factor took recall to 0.986 at effectively
the same memory. A benchmark that had not measured recall would have shipped
this.

---

## P1 — Storage core (complete)

Write-ahead log with CRC32-framed records, immutable segments installed by
atomic rename, memtable flush, full compaction, manifest-driven recovery.

**Learned:** covering the frame *header* in the CRC, not just the payload, is
what makes a corrupted length field detectable instead of catastrophic. The test
that appends garbage to a live WAL and reopens it is the single most valuable
test in the suite.
