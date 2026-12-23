# Speed programme

Why this page exists: ANNEX answers about 6,000 searches per second through the whole engine on one thread and does not get
faster with more threads (`benchmarks/experiments/RESULTS.md`, R55). The best C++ libraries do about 28,000 per thread at the same
recall and scale across cores. The goal is to be faster than they are, with identical answers and less memory. This page
says what that can mean, what is in the way, and the order of work. Numbers marked *estimate* are reasoning, not
measurements; everything else is in a committed file.

## What can and cannot be sped up

- **A single query cannot take nanoseconds.** A graph search computes about 940 distances at beam width 64 (R34); each reads a
  512-byte row (eight cache lines), and a distance costs 15 to 41 ns because the rows come from cache and memory, not from
  arithmetic (R34, `fixed-lane-f32-micro`). That is about 16 to 40 microseconds of work per query at float32 *(estimate from
  those two figures)*. hnswlib's 35 microseconds per query on the same data (R34) is close to this floor.
- **What can fall is the cost per query once the work is shared out.** Three levers, in the order they pay:
  1. *Use every core* (shared read lock, batch search). Ten physical cores (the committed machine is an i5-13450HX, 16 hardware
     threads) should give several times one thread. Today they give less than one.
  2. *Read fewer bytes per distance.* An 8-bit copy of each vector is 128 bytes (two cache lines) instead of 512: the graph walk
     reads a quarter of the memory. The final answers are then re-scored exactly from the float32 rows (the engine already ranks
     by one canonical float64 score), so the scores do not change; only candidates that the 8-bit pass wrongly drops can cost
     recall, and a wider beam buys them back. A 1-bit pass (16 bytes) is the same idea one step further.
  3. *Spend fewer cycles per byte*: contiguous adjacency (L16), prefetching the next rows while the current one is scored, a
     visited set that does not touch memory per node, AVX-512 where the CPU has it.
- **A realistic aim** *(estimate, to be replaced by measurements)*: per thread, at least hnswlib's rate at equal recall; with
  8-bit traversal and exact re-scoring, two to three times that; across ten cores through batch search, several hundred
  thousand queries per second on 20,000 x 128. That is an amortised cost of a few microseconds per query, not nanoseconds.
  Past that the only levers left are smaller data (quantisation, fewer dimensions) and other hardware.

## The rules that stay fixed

1. Same answers: the neighbours and the f64 scores of every search are bit-identical to today's for the exact and re-scored
   paths; any approximate first pass is followed by exact re-scoring, and recall against exact ground truth is measured and
   committed for every change (never lower at equal beam width, or the loss is stated).
2. Every step is measured alternately old against new, on an idle machine, raw output committed (`benchmarks/experiments/perf/`).
3. A step that does not pay is recorded in `RESULTS.md` as rejected, with the numbers.
4. Correctness first: the lock changes keep writers from starving and never let a reader see a torn graph; the concurrent
   tests of R52 and the kernel tests stay green.

## Order of work

| Step | What | Limit | Measured by |
|---|---|---|---|
| S1 (done, R58) | Shared read lock for searches, writes exclusive, per-search scratch; a waiting writer is never starved | L30 | `benchmarks/read_scaling.py`: searches/s at 1, 2, 4, 8 threads; must rise, not fall |
| S2 (built, R60: behind hnswlib) | `search_many`: one pinned snapshot, one release of the interpreter lock, the batch searched on the kernel's own threads | L41 | queries/s against one thread and against hnswlib `knn_query` with `num_threads` and FAISS, same data and recall |
| S3 | Python above the kernel: one search through the engine within 1.2x of the bare kernel call (today about 1.7x: 184 against 108 microseconds in a diagnostic run of R55) | L42 | `benchmarks/read_path_ab.py` |
| S4 | Kernel per query: contiguous adjacency, prefetch, cheaper visited set | L16 | `perf/` alternating runs on SIFT at ef 32, 64, 128 |
| S5 | 8-bit (and 1-bit) traversal with exact re-scoring; four times less memory read per distance | L43 | recall and queries/s against float32 on SIFT and on the book's embedding sets. Lossless form built and wired in as an opt-in (`ANNEX_S5=1`, T123, R69): same answers, 1.1 to 1.4x at 384 dimensions, nothing at 128; the two named sets are not measured |
| S6 | Memory: store only the 8-bit copy plus a compressed float32 tier for re-scoring; mmap segments (issue 2) | L43, issue 2 | resident memory per million vectors against hnswlib and FAISS |

Status is kept in `PHASES.md` (limits register) and `TASKS.md`; results in `RESULTS.md`.

## Where one engine search spends its time (S3 profile, 2026-12-16)

`cProfile` over 1,300 `Collection.search(q, k=10)` calls on 10,000 x 64 cosine vectors, native kernel, with another job
running on the machine (a test suite)
(`benchmarks/profile_search.py`, output in `benchmarks/experiments/perf/profile-search-2026-12-16.txt`, one run, not idle-gated, so the
shares are indicative): 189 microseconds per call, close to the 184 of an engine search measured in R55 without a profiler.

| Part | Per call (profiled) | Share |
|---|---|---|
| kernel `HnswGraph.search` (the index wrapper around it adds 6 us) | 64 us | 34% |
| `_prepare` (validate, norm check, unit test, normalise: three norm computations) | 36 us | 19% |
| `_to_hit` for 10 hits (metadata copy, version lookup) | 32 us | 17% |
| `_search` body, planner, `_read_once`, wrappers (the rest) | 57 us | 30% |

(Per-call figures are cumulative seconds in the committed file divided by 1,300 calls: 0.246 total, 0.083 kernel, 0.047 `_prepare`,
0.042 `_to_hit`.) 
What follows: a fused `_prepare` (one norm, reused) could save about a tenth of a call and needs a bit-identity test against
today's output (float32 against float64 scalar promotion changes the dtype, so the norm must stay an array); `_to_hit` could
build hits lazily, and `search_many` already skips the per-query wrapper cost. None of these changes the order of magnitude:
the engine sits at roughly three times the kernel call, and the lever for a large gain is the batch path (L41) and the
smaller traversal data (L43), not trimming single calls.
