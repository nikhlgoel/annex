# Annex against hnswlib and FAISS

Measured on 2026-12-04. Every figure here is in a committed file under `benchmarks/experiments/perf/` (named under each table), and the
caveats come first because they decide how far the numbers go.

**Update, 2026-12-09:** the build times in this page predate the bulk build. ANNEX now builds 20,000 SIFT vectors in 0.57 s on sixteen threads (3.9 s one vector at a time, 4.7 s when this page was written), at the same recall, with a graph that is identical for every thread count; against equally threaded hnswlib and FAISS it is still 2.3x and 1.5x slower to build. Figures, files and caveats: RESULTS R50 and R51, `perf/build-compare-bulk-sift-2026-12-09.txt`.

**Read this first**

- One machine (13th Gen Intel Core i5-13450HX under WSL2, AVX2, no AVX-512), one thread per engine, one query at a time through each
  library's Python binding. The machine's speed drifts between runs (hnswlib's own figure moved by up to 35% across days with identical
  code), so the tables give medians of several runs and the text gives ratios *within* a run.
- One data family: 20,000 clustered 128-d vectors, cosine, `m` = 16, `ef_construction` = 200, k = 10. No SIFT or GloVe here, no
  million-vector scale, no multi-threaded or disk-resident case.
- hnswlib 0.8.0 (built from source for this CPU) and FAISS 1.16.0 (the PyPI wheel, `IndexHNSWFlat`) are bare index libraries. Annex's
  figures for filtered and exact search go through its database API (`Collection.search`: visibility, transactions, ids and metadata
  returned), so they do more work per query than the libraries do. The unfiltered graph comparison is at the index level, for all
  three.
- Annex is not trying to be a faster copy of either. Its goals are different (below), and this page measures the price and the gains
  on a few axes, not a ranking.

## 1. Graph search, no filter

Equal-recall point (recall@10 about 0.97), median of three runs; `perf/compare-hnsw-libs-final-2026-12-04.txt` (a fourth run was
dropped by a stated rule: the machine was visibly busy in it; its raw output is in the file).

| | recall@10 | queries/s | p50 | build |
|---|---|---|---|---|
| hnswlib, `ef` = 32 | 0.967 | 37,751 | 0.025 ms | 2.2 s |
| FAISS `IndexHNSWFlat`, `ef` = 32 | 0.966 | 24,819 | 0.036 ms | 3.3 s |
| **Annex, native graph, `ef` = 32** | 0.970 | 22,460 | 0.041 ms | 5.3 s |
| Annex, Python graph (the reference), `ef` = 32 | 0.970 | 3,143 | 0.300 ms | 50.5 s |

Across the whole recall curve (queries/s, median; recall in brackets):

| `ef` | hnswlib | FAISS | Annex native |
|---|---|---|---|
| 16 | 55,529 (0.924) | 31,602 (0.908) | 37,589 (0.936) |
| 32 | 37,751 (0.967) | 24,819 (0.966) | 22,460 (0.970) |
| 64 | 23,991 (0.982) | 13,052 (0.987) | 15,442 (0.984) |
| 128 | 10,943 (0.991) | 8,279 (0.993) | 7,761 (0.992) |
| 256 | 6,418 (0.997) | 4,241 (0.998) | 4,486 (0.997) |

Ratios inside each of the three runs: Annex's queries are **1.45x to 1.69x slower than hnswlib's** at `ef` = 32 (1.24x to 1.61x at
`ef` = 64) and **0.95x to 1.21x of FAISS's** (level, within the run-to-run noise); its build takes **2.15x to 2.60x hnswlib's time** and
1.5x to 1.75x FAISS's. Annex's recall is higher than hnswlib's at every beam width but the last (equal at `ef` = 256) and within 0.003 of FAISS's from `ef` = 64 up. The native graph is about 7x faster than the
Python graph to query and 10x to build. Sources of the figures that changed the picture during this work: RESULTS R22 to R27.

## 2. Filtered search

A field `g` = i mod 100; the filter keeps `g < s`. Recall against the exact filtered answer; p50 in ms; two runs, shown as a range
(`perf/compare-filtered-2026-12-04.txt`). hnswlib gets the filter as a Python callable, FAISS as an `IDSelectorBatch`.

| filter | engine | recall@10 | p50 |
|---|---|---|---|
| 50% | hnswlib, `ef` 64 / 256 | 0.983 / 0.998 | 0.105-0.113 / 0.391-0.414 ms |
| | FAISS HNSW, `ef` 64 / 256 | 0.975 / 0.998 | 0.066-0.069 / 0.232-0.241 ms |
| | **Annex** (planner: graph walk), with the mask of T064 | 0.984 | **0.192-0.205 ms** (0.436-0.454 before it, 0.59 before T063) |
| 10% | hnswlib, `ef` 64 / 256 | 0.991 / 1.000 | 0.469-0.485 / 1.60-1.63 ms |
| | FAISS HNSW, `ef` 64 / 256 | **0.899 / 0.977** | 0.056-0.062 / 0.203-0.229 ms |
| | **Annex** (planner: exact scan) | **1.000** | **0.303 ms** |
| 1% | hnswlib, `ef` 64 / 256 | 1.000 / 1.000 | 3.04-3.33 / 6.01-6.33 ms |
| | FAISS HNSW, `ef` 64 / 256 | **0.412 / 0.683** | 0.055 / 0.191-0.206 ms |
| | **Annex** (planner: exact scan) | **1.000** | **0.142 ms** |

What it says. When the filter is selective, the fast library path is wrong or slow: FAISS's HNSW with a selector returns 0.41 recall at
a 1% filter (the graph strands before it finds allowed nodes), and hnswlib is exact but needs 3 ms for the callable. Annex's planner
measures the filter's selectivity, sees that a pre-filtered exact scan is cheaper than a graph walk, and returns the exact answer in
0.14 ms at 1% and 0.30 ms at 10%. **At a 50% filter Annex was the slowest** (0.59 ms against 0.07-0.11 ms), and this comparison is where that
was found: the graph search called back into a Python predicate for every node it visited. Two fixes are in (the planner's selectivity
estimate for a broad range is now exact, RESULTS R31; and a broad single range is answered with a boolean mask, so the search makes no
call into Python, RESULTS R32). It is now 0.19-0.21 ms: inside the run that took these numbers, 1.6x to 1.7x of hnswlib's time at
`ef` = 64 (0.118-0.122 ms) and 2.1x to 2.6x of FAISS's (0.079-0.090 ms), at recall 0.984 against their 0.983 and 0.975. The other
rows of this table are from the earlier runs (hnswlib 0.105-0.113 ms at 50%); the machine was slightly slower on the day of the
mask runs, which is why ratios inside a run are the figure to read (`perf/compare-filtered-mask-2026-12-04.txt`).

## 3. Exact search, no filter

Top-10 over all 20,000 vectors, one query at a time, BLAS threads pinned to 1 (`perf/compare-filtered-2026-12-04.txt`):
FAISS `IndexFlatIP` 0.21-0.25 ms, NumPy (matrix-vector product and a partial sort) 0.24-0.28 ms, **Annex flat 0.47-0.49 ms**, all with
recall 1.000. Annex is about twice as slow because its exact search is two-stage by design: a fast float32 pass, a rigorous error
bound, then canonical float64 re-scoring of the survivors with ties broken by key, so that **every score is the same bits on every
machine, instruction set and thread count** (PROVE rules R1 to R21; `docs/framework/PROVE.md`). The libraries' flat scans return float32
scores whose last bits depend on the CPU.

## 4. What Annex is for

The speed of a bare graph index is not the project's goal; the comparison above is the price paid for the following, none of
which those two index libraries set out to do (each item points to where it is specified or measured):

- **Identical results everywhere.** One canonical score definition; the graph built from it is the same graph on every backend and CPU
  (a graph digest equal under the AVX2 and the scalar kernel, RESULTS R25); the Python graph is the specification the native graph must
  match neighbour list for neighbour list (ADR 0009, 22 differential tests).
- **A planner that explains itself.** Each search chooses between an exact scan and a graph walk from measured selectivity, and returns
  the plan and the reason (`SearchResult.plan`); it was refitted on a measured grid and is right in 20 of 20 probed cases
  (RESULTS R30).
- **A database around the index.** Transactions and snapshots (MVCC), a write-ahead log and LSM storage, hybrid dense-and-lexical
  search with reciprocal rank fusion, real erasure, an HTTP and MCP server, and a memory layer for agents with provenance classes
  (`docs/ARCHITECTURE.md`, `docs/framework/MEMORY.md`).
- **Measured, with the failures kept.** Every number traces to a committed file; the rejected experiments (a prefetch that did
  nothing, FMA that did not help, an early exit that would save 7%) are recorded beside the successes.

Where Annex is behind, as measured here: unfiltered graph queries 1.5x to 1.7x slower than hnswlib and about level with FAISS, a build
2x to 2.6x slower than hnswlib, a broad filter 1.6x to 1.7x slower than hnswlib's and 2.1x to 2.6x slower than FAISS's filtered search (it was 4x to 7x before the mask), and an exact scan twice as slow
as FAISS's. Not measured here, and so not claimed: scale (millions of vectors), SIFT or GloVe, memory use, multi-threaded throughput,
recall at the very high end, the product-quantised index against FAISS's.

## Reproduce

```bash
pip install hnswlib faiss-cpu            # in a Python 3.12 environment with the annex-kernel wheel for that Python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python benchmarks/experiments/perf/compare_hnsw_libs.py 20000 128 500     # section 1, run it several times
python benchmarks/experiments/perf/compare_aggregate.py run1.txt run2.txt run3.txt   # medians, drops a busy run
python benchmarks/experiments/perf/compare_filtered.py 20000              # sections 2 and 3
```
