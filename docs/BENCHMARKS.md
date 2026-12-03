# Benchmarks

## Running

```bash
make bench
# or
python -m annex.bench --n 50000 --dim 128 --queries 500 --out results.json
annex bench --n 20000 --dim 128
```

## What is measured

* **recall@k** against exact brute-force ground truth on the same data
* **latency** p50 / p95 / p99, single-threaded, per query
* **throughput** queries per second
* **build time** and resident index memory

## Method

* Data is a **mixture of Gaussians** (`clustered_dataset`), not uniform noise.
  Uniform vectors are the easy case for ANN and flatter the graph; real
  embeddings are clustered, which is precisely where a naive neighbour-selection
  heuristic collapses.
* Queries are drawn near existing points with small jitter — the realistic
  retrieval regime, rather than random points in a space where nothing is close.
* Ground truth is exact k-NN under the same metric; recall@k is
  `|found ∩ true| / k` averaged over the query set.
* One process, one thread, no warm-up tricks. Numbers are from pure Python +
  NumPy, so treat them as *relative* comparisons between strategies, not as
  competition with a SIMD C++ engine.

## Measured results

`n=20,000`, `dim=128`, 200 queries, `k=10`, clustered data, single thread,
Python 3.11 + NumPy on one container vCPU, **with the native kernel enabled**.
Raw output: [`benchmarks/results-n20000-d128.txt`](../benchmarks/results-n20000-d128.txt),
machine-readable JSON alongside it.

| Configuration | recall@10 | QPS | p50 | p95 | vector memory |
|---|---:|---:|---:|---:|---:|
| `flat (exact)` | **1.000** | 398 | 2.47 ms | 2.70 ms | 10.2 MB |
| `hnsw ef=32` | 0.977 | **1825** | 0.50 ms | 0.74 ms | 10.2 MB |
| `hnsw ef=64` | 0.987 | 1180 | 0.82 ms | 1.06 ms | 10.2 MB |
| `hnsw ef=128` | 0.994 | 636 | 1.54 ms | 1.84 ms | 10.2 MB |
| `hnsw ef=256` | 0.997 | 329 | 3.02 ms | 3.48 ms | 10.2 MB |
| `hnsw+pq ef=128` (rerank on originals) | 0.986 | 114 | 8.69 ms | 9.68 ms | 10.9 MB |
| `hnsw+pq ef=128` (codes only) | 0.636 | 108 | 8.93 ms | 11.06 ms | **0.6 MB** |

Index build time for the 20,000-vector graph: **120 s**. That is the number this
project is least proud of, and it is tracked as
[issue #1](https://github.com/nikhlgoel/annex/issues/1) rather than omitted.

### What these numbers say

1. **`ef` is a clean recall/latency dial.** 0.977 → 0.997 recall costs 5.5x the
   latency. Recall saturates long before latency does, which is why `ef` is
   exposed per query and not just per collection.
2. **HNSW at `ef=32` is 4.6x the throughput of an exact scan at 97.7% recall** —
   and the crossover is real: at `n=4,000` the exact scan *wins outright*. That
   crossover is the entire justification for the query planner and for
   `small_collection_threshold = 2000`.
3. **PQ buys 17x less vector memory (10.2 MB → 0.6 MB) at 0.64 recall on codes
   alone; keeping originals for the rerank stage restores 0.986.** That is the
   honest PQ trade-off: the codes are for *navigation*, and exactness has to come
   from somewhere. The middle ground — codes in RAM, originals on disk, fetched
   only for the `k x rerank_factor` finalists — is the production shape and is on
   the [roadmap](ROADMAP.md).
4. **Sub-space granularity dominates PQ recall.** With `dim=128`, moving from
   8 sub-vectors (16 dims each) to 32 (4 dims each) took recall from 0.61 to
   0.97 at essentially the same memory. The default is `dim // 4`
   ([issue #8](https://github.com/nikhlgoel/annex/issues/8)).

Query time is vectorised and healthy; build time is the pure-Python tax, since
construction runs the neighbour-selection heuristic in Python for every insert.
The native kernel did not change it — see the next section for why.

## Reproducibility

Every dataset and index is seeded (`--seed`). The same command on the same
machine produces the same recall to the digit; latency varies with the host.

## Backend comparison

`python benchmarks/backend_compare.py --n 50000 --dim 128` measures the NumPy
and Rust paths per operation. Committed output:
[`benchmarks/backend-compare-n50000-d128.txt`](../benchmarks/backend-compare-n50000-d128.txt).

| Operation | NumPy | Rust | Speedup | Routed to |
|---|---:|---:|---:|---|
| gather 8 rows | 3.4 µs | 1.6 µs | 2.16× | **Rust** |
| gather 16 rows | 3.7 µs | 2.2 µs | 1.68× | **Rust** |
| gather 32 rows | 4.4 µs | 3.4 µs | 1.28× | **Rust** |
| gather 64 rows | 5.3 µs | 5.8 µs | 0.92× | NumPy |
| gather 256 rows | 13.3 µs | 19.4 µs | 0.69× | NumPy |
| scan 50,000 rows | 311 µs | 3,881 µs | 0.08× | NumPy |
| top-10 of 50,000 | 96.2 µs | 40.3 µs | 2.38× | **Rust** |
| top-100 of 50,000 | 99.2 µs | 66.4 µs | 1.49× | **Rust** |

The crossover at ~48 keys is why `annex.kernel.NATIVE_GATHER_MAX` exists. The
reasoning, and why the dense scan was left on BLAS, is
[ADR-0007](adr/0007-rust-kernel-scope.md).

End to end on the same 20,000 × 128 corpus, recall unchanged to three decimals:

| | NumPy | Rust kernel | Change |
|---|---:|---:|---:|
| q/s at `ef=32` | 1,568 | 1,796 | +15% |
| q/s at `ef=128` | 437 | 597 | +37% |

Index construction is *not* accelerated — it is dominated by the Python
neighbour-selection heuristic, and moving it means moving the graph itself.

## Stage 0: SIFT baseline

Real data, real competitors. SIFT-128 (Euclidean) from
[ann-benchmarks](http://ann-benchmarks.com/sift-128-euclidean.hdf5), first
20,000 vectors, first 1,000 queries, k=10, recall against exact search on that
subsample. All engines: M=16, efConstruction=200, one thread, one query at a
time, each in its own process. Raw data:
[`benchmarks/baseline-sift-n20000.json`](../benchmarks/baseline-sift-n20000.json),
also appended to `logs/bench.jsonl`.

Matched recall (nearest ef setting of each engine):

| Recall@10 | ANNEX q/s | hnswlib q/s | FAISS q/s | hnswlib / ANNEX |
|---|---|---|---|---|
| ~0.98 | 1,182 (ef 32, 0.987) | 28,021 (ef 32, 0.978) | 18,478 (ef 32, 0.980) | 24x |
| ~0.997 | 747 (ef 64, 0.999) | 16,584 (ef 64, 0.997) | 15,371 (ef 64, 0.997) | 22x |
| ~0.9999 | 360 (ef 128) | 9,112 (ef 128, 0.9997) | 8,425 (ef 128, 0.9996) | 25x |

| | ANNEX | hnswlib | FAISS |
|---|---|---|---|
| Build, 20k vectors | 130 s | 3.5 s | 3.9 s |
| Index RSS growth | 27.5 MB | 17.2 MB | 35.7 MB |
| p99 latency at ~0.997 recall | 2.1 ms | 0.11 ms | 0.14 ms |

### What this says
- ANNEX is correct: it reaches the same recall ceiling as the C++ engines.
- It is 16-25x slower per query and ~35x slower to build. That is the cost of a
  pure-Python graph walk and is the honest baseline every later stage is measured against.
- Memory is in the same range, so memory is not where the gap is.
- At the same `ef`, ANNEX shows *higher* recall than the C++ engines. This is
  unexplained and not claimed as an advantage: `ef` may not mean the same thing
  in each implementation. Compare curves, not single `ef` values.

### Limits
20k of the 1M vectors (ANNEX cannot yet build 1M in reasonable time); one
dataset; one machine, four cores, one thread used. GloVe is not yet run.

Reproduce: `pip install -e ".[bench]"`, download the HDF5, `make bench-baseline SIFT=path`.

## Stage 1: filtered search

SIFT-128, first 20,000 vectors, k=10, ef=64, 100 queries per case, each case's recall measured
against exact search over the matching documents. "Before" is commit `a31b995`, the last commit
before Stage 1; "after" is the current tree; same script, same machine.
Raw: [`filtered-e2e-before-n20000.json`](../benchmarks/filtered-e2e-before-n20000.json),
[`filtered-e2e-n20000.json`](../benchmarks/filtered-e2e-n20000.json), and `logs/bench.jsonl`.

Through `Collection.search` (what a caller sees):

| Filter | Before ms | After ms | Speed-up | Recall | Plan now |
|---|---|---|---|---|---|
| none | 1.74 | 1.78 | 1.0x | 0.999 | ann_graph |
| half = 0 (s=0.5, equality) | 26.11 | 3.32 | 7.9x | 1.000 | ann_graph/traverse |
| bucket < 50 (s=0.5, range) | 27.65 | 3.67 | 7.5x | 1.000 | ann_graph/traverse |
| bucket < 10 (s=0.1, range) | 22.92 | 3.07 | 7.5x | 1.000 | exact_scan |
| bucket < 2 (s=0.02, range) | 19.83 | 0.74 | 26.8x | 1.000 | exact_scan |
| bucket = 3 (s=0.01, equality) | 19.61 | 0.47 | 41.7x | 1.000 | exact_scan |
| bucket = 3 and half = 0 (s=0.005) | 28.76 | 0.51 | 56.4x | 1.000 | exact_scan |
| bucket < 5 or > 97 (s=0.07, $or) | 47.98 | 24.97 | 1.9x | 1.000 | ann_graph/acorn |

What changed, in order of effect:
1. **The predicate no longer runs on every version.** Before, every filtered exact scan evaluated the
   Python filter on all 20,000 versions (about 20 ms) whatever the filter. Equality and range filters
   now narrow candidates through the payload index first.
2. **Selectivity is measured.** The old prior said 0.1 for filters whose true selectivity was 0.5 and
   0.01, so the planner chose the exact scan for every case above. It now picks the graph at 0.5.
3. **`acorn`** helps only where no index can narrow the filter (`$or`, `$not`, near-unique fields):
   1.9x on the `$or` case. It is a niche tool here, not a headline.

In isolation (`benchmarks/filtered-sift-n20000.json`, ef=64): `acorn` computes 5x fewer distances than
walking-and-filtering at selectivity 0.1 and 35x fewer at 0.02, with recall 1.000 and 0.991. Below about 0.02
it strands (recall 0.51 at 0.005, 0.06 at 0.001), which is why the planner withholds it there and the
collection falls back to the exact scan on a short answer.

### Limits and honest caveats
- 20k vectors, one dataset, one machine. At this size a pre-masked exact scan beats every graph mode below
  selectivity 0.5, so the planner's crossover points will move at 1M vectors; the cost constants are
  fitted here and are public attributes to be re-fitted elsewhere.
- Wall-clock gains are smaller than the distance savings because the Python filter call, not the distance,
  dominates a filtered walk.
- Metadata is uniform random (`bucket`) or parity (`half`), so these filters are uncorrelated with the
  vectors. The isolated benchmark adds a regional filter, where `acorn` strands earlier (recall 0.60 at 0.02).
- The unfiltered path is unchanged (1.7 to 1.8 ms).

## Compared with hnswlib and FAISS

Since kernel 0.3.0 the HNSW graph runs in Rust, and its canonical distance in AVX2 where the machine has it. On the same
clustered data (20,000 x 128, cosine, m = 16, ef_construction = 200, one thread, one query at a time), at about 0.97
recall, in the second of two runs one after the other: hnswlib 35,772 queries/s and a 2.2 s build, FAISS `IndexHNSWFlat`
23,704 and 3.3 s, Annex 18,609 and 6.3 s (the Python graph: 3,156 and 48 s). Annex is 1.9 times slower to query and 2.8
times slower to build than hnswlib, with equal recall; the first run gave 1.8 and 2.8. One machine; it drifts between
runs (hnswlib's own figure moved 35% between two days with the same code), so read ratios inside a run. See RESULTS R23,
R24 and R25 and `benchmarks/experiments/perf/compare-hnsw-libs-avx2-2026-12-04.txt`. The figures above this section are
from before the native graph.
