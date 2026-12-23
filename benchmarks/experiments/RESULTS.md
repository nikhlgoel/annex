# Feasibility experiments for the PROVE framework

Models and microbenchmarks, not engine code. They test what the framework's bets depend on before the
engine is rebuilt. Data: ann-benchmarks HDF5 (SIFT-128, GloVe-100, Deep-96), OpenAI-1536 embeddings of
DBpedia entities (parquet), and BEIR (SciFact, NFCorpus, Quora) encoded with `BAAI/bge-small-en-v1.5`
(384-d) by `encode_beir.py`; none of it is committed.
Machine: 4 vCPU Xeon (AVX-512, VNNI, AMX), shared VM. Run 2026-10-27. k = 10 throughout.

"Refine" means a vector's lower bound does not exclude it, so its next bit plane, or its float32
original, must be read to decide.

## Verdicts at a glance

| # | Bet | Verdict | Key number |
|---|---|---|---|
| H1 | Bit-plane bounds can prove the exact top-10 cheaply | **Holds** | 11-15x fewer bytes than a float32 scan |
| E1 | The real best-first proof search returns exact answers | **Holds** | 0 violations in 250 queries, 3 datasets |
| E2 | PCA + variance-based bit allocation tightens bounds | **Holds where variance is skewed** | 8-10x fewer undecided vectors (SIFT, text); none on GloVe |
| E7 | Compared with 1-bit binary quantisation + rerank | **Mixed** | Proof reads fewer bytes on SIFT/GloVe; ~1.2x more on text embeddings, but proves its answer |
| H5 | A SIMD first pass is fast enough | **Holds** | 1M vectors: 0.87 ms on 4 cores; 0.44 ms per query batched |
| H2 | Partition bounds can skip whole regions | **Fails** | 61-100% of vectors cannot be ruled out |
| H3 | The engine can tell that nothing relevant was found | **Fails** | AUROC 0.53-0.73; a small cross-encoder does not fix it |
| H4 | A proven cache can serve paraphrased queries | **Weak** | 0.2-4% reuse at practical sizes; 0 wrong answers |
| H6 | Evidence selection saves tokens at equal quality | **Fails on BEIR** | MMR hurt; de-duplication had nothing to remove |
| T | A tuner can choose plain vs progressive and the schedule before any query | **Holds, at the noise floor** | 19/20 right, 95% within 20% of best, worst 1.35x (after fixing the fit) |
| C | Answers are bit-identical across machines, kernels, threads, schedules | **Holds** | 52 runs, 0 mismatches (x86 AVX-512/scalar, aarch64, wasm32) |
| S1 | Erasure survives offline sync with bounded metadata | **Holds with a fix** | Textbook tombstone collection resurrects erased data; refusing stale states fixes it |
| A1 | Write-time geometric screening stops Black-Hole poisoning | **Partial** | Blocks 99% on bge, 62% on SIFT; the reservoir screen is evaded by design |
| A2 | The engine can stop MINJA-style injection | **Only by write authority** | Entity-filtered retrieval delivers the injection to 100% of victim queries |

## H1 and E1: proven exact search

`h1_bit_bounds.py`, `h1b_cells_and_bytes.py`, `h1c_scale_1m.py`, `e1_proof_search_check.py`.

Fraction of the collection that must be refined, by bits read per dimension (per-dimension quantile cells):

| Dataset | 2 bits | 3 bits | 4 bits | 5 bits |
|---|---|---|---|---|
| SIFT 100k | 13.1% | 1.95% | 0.28% | 0.07% |
| SIFT 1M | 9.4% | 0.82% | 0.070% | |
| GloVe-100 100k | 74.9% | 11.6% | 0.93% | 0.14% |

E1 runs the actual algorithm (pop the smallest current bound; refine one level at a time; an exact pop
is final) and checks every answer against brute force:

| Dataset | Violations | Bytes per query | float32 scan | Ratio |
|---|---|---|---|---|
| SIFT 100k | 0 / 100 | 3.43 MB | 51.2 MB | 14.9x less |
| GloVe 100k | 0 / 100 | 3.58 MB | 40.0 MB | 11.2x less |
| Quora (bge-small, 384-d) 100k | 0 / 50 | 10.97 MB | 153.6 MB | 14.0x less |

A random rotation made uniform-cell bounds looser on SIFT (4 bits: 0.87% vs 0.23%).

## E2: where the bits go matters

`e2_pca_bit_allocation.py`, `e2b_low_bit_allocation.py`. Rotate to principal components, then give each
dimension `round(0.5 log2(variance / theta))` bits (reverse water-filling) at the same total budget.
Bounds stay exact: the rotation is orthogonal. Fraction that must be refined:

| Dataset | Avg bits/dim | Uniform | PCA + allocation |
|---|---|---|---|
| SIFT 100k | 2 / 3 / 4 | 13.48% / 2.06% / 0.30% | **1.60% / 0.28% / 0.08%** |
| GloVe 100k | 2 / 3 / 4 | 77.1% / 11.5% / 0.89% | 75.3% / 11.4% / 0.91% (no gain: flat spectrum) |
| Quora 384-d | 1 / 1.5 / 2 / 2.5 / 3 / 4 | 95.3% / 95.3% / 23.2% / 23.2% / 0.80% / 0.09% | **36.8% / 11.2% / 2.31% / 0.62% / 0.19% / 0.05%** |

On text embeddings a progressive read (1 bit/dim first, then 0.5-bit steps for survivors) costs about
61 bytes per vector, roughly 6.1 MB per query at 100k: 25x less than float32.

## E7: against the industry default

`e7_binary_rerank_depth.py`. 1-bit sign codes, Hamming shortlist, float32 rerank. The shortlist depth
needed so that 99% of queries get all 10 true neighbours, and the bytes that costs (with no guarantee):

| Dataset | Depth (p99, recall 1.0) | Bytes | Proof search bytes |
|---|---|---|---|
| SIFT 100k | 11,478 | 7.48 MB | 3.43 MB (guaranteed) |
| GloVe 100k | 31,095 | 13.69 MB | 3.58 MB (guaranteed) |
| Quora 384-d 100k | 292 | 5.25 MB | ~6.1 MB with E2 allocation (guaranteed) |

Modern text embeddings binarise well, so the proof costs about 1.2x the bytes of binary + rerank there,
and buys a guarantee for every query instead of 99%. A RaBitQ-style estimator would shorten the binary
shortlist further; this comparison uses plain Hamming distance.

## H5: SIMD scan speed

`scanbench/` (Rust, `RUSTFLAGS="-C target-cpu=native"`). First pass at 2 bits/dim, d = 128: 16-entry
lookup tables per pair of dimensions, entries rounded down so the packed bound stays a valid bound.
Checked against a scalar reference.

| Kernel | Threads | 1M vectors | Throughput |
|---|---|---|---|
| AVX2 | 1 | 2.72 ms | 367 M vectors/s |
| AVX2 | 4 | 1.88 ms | 532 M vectors/s (memory bound, ~17 GB/s) |
| AVX-512 | 4 | 0.87 ms | 1.15 G vectors/s |
| AVX-512, 4-8 queries per pass | 4 | 0.44 ms per query | 2.26 G vector-queries/s |
| AVX2 | 4 | 16.6 ms for 10M | 603 M vectors/s (19 GB/s) |

## H2: partition bounds

`h2_partition_bounds.py`. k-means ball and bounding-box lower bounds; share of vectors in partitions
that cannot be ruled out: SIFT 77% (256 partitions) and 61% (1024); GloVe 100% for both. In 100+
dimensions a proof must come from per-vector bounds.

## H3: "nothing relevant" without a language model

`h3_abstention_signals.py`, `h3b_cross_encoder.py`. Each query is run against the full corpus and against
the corpus with its relevant documents removed; signals are scored by AUROC.

| Signal | SciFact | NFCorpus |
|---|---|---|
| Top-1 similarity | 0.689 | 0.595 |
| Query-specific background z-score | 0.683 | 0.647 |
| Gap top-1 minus mean of top-2..10 | 0.729 | 0.590 |
| Logistic regression on all signals | 0.720 | 0.642 |
| Max cross-encoder score (ms-marco-MiniLM-L-6) | 0.704 | 0.652 |

In 92% of the unanswerable queries the best hit was still more than 3 standard deviations closer than
random documents: "closer than chance" says nothing about relevance. The cross-encoder raised nDCG@10 only
from 0.701 to 0.705 (SciFact) and 0.342 to 0.350 (NFCorpus), at ~125 ms per pair on this CPU.

## H4: a cache that proves its hits

`h4_certified_cache.py`. 2,000 Quora duplicate-question pairs (one is the cached query, the other the new
one) over 200k questions. Median query shift 0.350 (unit vectors); median gap between the 10th and 11th
neighbour 0.0035, a hundred times smaller.

| Cached neighbourhood | Proven reuse |
|---|---|
| top-10 | 0.2% |
| top-50 | 4.1% |
| top-200 | 13.3% |
| top-1000 | 23.4% |

Proven hits that were wrong: 0. The proof works; paraphrases simply move too far for it to apply often.

## H6: evidence selection under a word budget

`h6_evidence_selection.py`. Relevant documents included from the top-50 under budgets of 300, 800 and
2,000 words. MMR (lambda 0.7) included fewer relevant documents than plain similarity order everywhere
(NFCorpus at 2,000 words: 2.00 vs 2.34). Near-duplicate collapse changed nothing; BEIR corpora have no
duplicates. Value-per-word ordering helped on NFCorpus (+13% at 800 words) and hurt on SciFact. Under
every policy only 11-39% of the budget's words were relevant.

---

# Round 3: zero-trust audit and an end-to-end prototype (2026-10-27)

Round 2's "0 violations" was re-examined assuming it was wrong. The check had six blind spots: it used
the same float32 arithmetic as the search, compared only sorted distances, fitted cells on the searched
data (no drift), had no filters, deletes, ties or hostile inputs, never exercised high-dimensional
overflow, and was itself never tested.

## A1: an independent verifier, and proof that it catches bugs

`audit/verify.py` never imports search code. In float64 it checks answer size, distinct and eligible
ids, claimed distances, and the kNN property (no eligible vector outside the answer is strictly
closer). `audit/run_audit.py` runs a reference search with eight deliberate faults over seven datasets
(SIFT, GloVe, 384-d text, exact and near duplicates, values snapped onto cell edges, out-of-range drift,
n = 5) x eleven eligibility masks (none, 10%, 0.2%, exactly 0/1/9/10/11, 10% deleted, combined) x
queries including far-away, zero and data-point queries: 2,630 searches per implementation.

| Implementation | Violations | Caught on |
|---|---|---|
| Correct | **0 / 2,630** | |
| Lower bound inflated 1% | 9 | duplicates, cell edges only; **never on SIFT, GloVe or text** |
| float32 arithmetic | 11 | GloVe, text (near-ties) |
| Stop one step early | 1,183 | all |
| Wrong cell at one level | 76 | four datasets |
| Out-of-range values clamped into end cells | 27 | drift only |
| Filter off by one / ignored | 1,937 / 2,208 | all |

Findings: real data alone would not have caught a 1% bound bug; float32 distance arithmetic produces
wrong "exact" answers on real text embeddings; open outer cells are required for drift.

## A2: end-to-end Rust prototype (`proofscan/`)

`prep.py` fits a PCA rotation and a per-dimension bit allocation on a sample, builds dyadic quantile
cells with open outer edges, and packs level 1 into 4-bit SIMD groups. The Rust engine: tau0 from a
fixed sample; one AVX-512 pass over eligible blocks with 16-bit lower-bound tables (entries rounded
down, sums saturating); exact distances for the 640 lowest bounds give tau1 >= tau; batched passes over
survivor lists for the finer levels; canonical exact distances (float64, fixed order, no FMA).
Every result was checked by `verify_run.py` (the independent verifier, plus the publisher's ground truth
where the dataset ships one) and by a bound-level self-check (`PS_CHECK_BOUNDS=1`).

| Dataset | n x d | p50 / p99 (4 threads) | Bytes per query vs float32 scan | Verified |
|---|---|---|---|---|
| SIFT | 1M x 128 | **4.4 / 11.9 ms** (9.8 ms, 1 thread) | 32 MB vs 512 MB | 200/200 + publisher GT |
| SIFT, 8 filter/delete masks | 1M x 128 | 0.4-2.4 ms at <=10% selectivity | down to 15 KB | 800/800 |
| Deep-image | 9.99M x 96 | 87 / 492 ms | 241 MB vs 3.8 GB | 60/60 + publisher GT |
| Deep-image, uniform 1% / 0.1% filter | 9.99M x 96 | 11.5 / 2.4 ms p50 | 66 MB / 8 MB | 25/25 (1%) |
| Deep-image, anti-correlated 1% filter | 9.99M x 96 | **66 ms** p50 | 67 MB | 25/25 |
| OpenAI text-embedding-3-large | 154k x 1536 | 36 / 76 ms | 104 MB vs 944 MB | 100/100 |
| Same, Matryoshka-truncated | 154k x 256 | 7.9 / 30 ms | 18 MB vs 157 MB | 100/100 |
| Adversarial: duplicates, snapped, drift | 18-20k x 128 | | | 180/180 |

Bound self-check: **0 violations in 8.2M bounds** checked across SIFT, Deep, OpenAI and the adversarial
sets. With a 1% fault injected into the Rust bounds, the answer-level check still passed (the 640 exact
evaluations masked it) while the bound-level check reported thousands of violations on every dataset.

## A3: what the prototype revealed that the models hid

1. **8-bit lookup tables collapse under variance concentration.** PCA puts most of the distance into a
   few groups; capping each group at 255 units left 68% of vectors after pass 1 against ~1% for the float
   bound. 16-bit tables (`vpermw`) fixed it, but that kernel runs at ~3.4 GB/s, far below the u8 kernel
   of H5. **H5's 0.87 ms per 1M applies only to 8-bit tables, which cannot be used with this
   representation as built.** Kernel speed is open again.
2. **A rounding guard proportional to |a| + |b|** turned every open outer cell into (-inf, 1e291] and made
   bounds valid but useless. Validity tests cannot catch useless bounds; pruning ratios must be
   regression-tested against the float model.
3. **Best-first refinement** (one heap pop at a time) is optimal in refinement count and slow in
   practice (~1 s per query at 1M). Batched passes over survivor lists replaced it.
4. **Per-query O(n) bookkeeping** dominated filtered queries (4 ms even with 7 eligible vectors). After
   making all work proportional to eligible blocks: 0.4 ms.
5. **The first-pass bit budget must adapt to the data.** Relative contrast (10th-neighbour distance over
   median distance) predicts difficulty: SIFT 0.17-0.25, bge-small text 0.30-0.51, OpenAI-3-large
   0.52-0.62. At 1 bit/dim the OpenAI set kept 59-95% of vectors after pass 1 (254 ms); at 3 bits, 1.2%
   (36 ms).
6. **Anti-correlated filters are expensive for proofs**: when every eligible vector is about equally far
   from the query, 77% survive pass 1 (66 ms at 10M). Graph engines lose recall in the same situation;
   a proof engine pays in time instead.

## E8: against the closest prior art (EAHR's per-vector int8 bound)

`e8_vs_eahr_pvs.py`. EAHR (arXiv 2608.07152) bounds each vector's score from one int8 code and a
Cauchy-Schwarz residual. It is tighter, leaving 0.02-0.03% of vectors to refine, but its first pass reads
104-388 B per vector (SIFT, GloVe, 384-d text) against ours at 24-48 B, plus refinements: measured at
SIFT 1M, 32 MB per query for ours against 132 MB for an int8 first pass.

## H7: write-time centroid screening against Black-Hole poisoning

`h7_centroid_screening.py`. Screening by similarity to the data's centre flags 100% of naive centroid
injections with 0.01% false positives on clean data. **Inconclusive**: the naive injection reached the
top-10 of only 0-1.8% of queries (bge-small, OpenAI, SIFT), far below the paper's 94.4%, so the real
attack was not reproduced and the defence is untested against it.

---

# Round 4: attacking the framework, not just the code (2026-10-27)

## N1: floating-point soundness was guessed, not derived (`fuzz/numeric_attack.py`)

The v3 guard widened each cell by a fixed 1e-9 x (|edge| + 1) and shrank bounds by 1e-7. A derivation
shows the rotation's rounding error per coordinate is up to g x |x - mu| x max_j |R[:, j]|, with
g = (d+1)u / (1 - (d+1)u), u = 2^-53: it scales with the vector's size, not the edge's. Attack: rank-1/3
data at scale 1e6 (so low-variance rotated directions come from cancelling huge terms), every vector
duplicated 10x (cell edges land on data values), and queries that ARE stored vectors (distance 0, so no
relative factor helps).

| Attack | v3 guess | Derived guard |
|---|---|---|
| cancel rank-1, d=256 | 10 invalid bounds | 0 |
| cancel rank-3, d=1024 | 610-1,190 invalid bounds | 0 |
| mixed scales 1e8 / 1e-6, d=512 | 0 | 0 |
| SIFT 1M (normal data): pass-1 survivors | 4,247 | 4,247 (no cost) |

Answers stayed correct only because ties and redundant exact evaluations masked it: the certificate's
claim was false. The bound self-check also had a blind spot (it sampled vectors far from the query); it
now covers every vector whose exact distance the query computes, including the nearest ones.

## N2: generative stress test (`fuzz/fuzz.py`, `fuzz/fuzz-400-summary.json`)

400 scenarios: 16 data families (Gaussian, anisotropic, heavy-tailed, sparse, integer grid, exact and noisy
low rank, tight clusters, duplicates, constant, huge offset, mixed scales, tiny scale, huge-scale
near-duplicate queries, normalised, one-hot), d from 1 to 2,048, n from 1 to 20,000, four bit schedules,
random filters, queries that are data points, near-duplicates, far away or random.

Result: **0 crashes, 0 wrong answers, 0 invalid bounds in 400/400**, after fixing what the first 32 found:
the model fit crashed on n = 1 and d = 1 (degenerate scopes have no model to fit). Two harness defects were
also found and fixed: a scripted edit that silently matched nothing, and a verifier that read a stale result
file after the engine had crashed and reported a pass. Both now fail loudly.

## N3: the progressive proof loses to a plain scan below a crossover (`proofscan/crossover.py`)

`PS_MODE=plain` computes the canonical exact distance for every eligible vector: also a proof, the baseline.
p50 on 4 threads, 100 queries (the plain loop is not SIMD-optimised, so real crossovers sit higher):

| Data | 10k | 30k | 100k | 150-300k | 1M |
|---|---|---|---|---|---|
| SIFT-128, progressive / plain | 1.6 / 0.45 ms | 2.0 / 1.2 | 3.1 / 3.6 | 3.2 / 10.6 (300k) | 5.0 / 36.4 |
| OpenAI-1536 | 19.8 / 4.4 | 23.5 / 13.1 | 26.9 / 47.6 | 28.6 / 70.1 (150k) | |
| bge-384, schedule 1,2,3,4 | 8.2 / 1.2 | 18.1 / 3.3 | 35.5 / 9.0 | 40.1 / 20.6 (200k) | |
| bge-384, schedule 3,4,5,7 | | | 4.5 / 9.0 | 5.5 / 20.6 (200k) | |

In the 400-scenario stress test (all ≤ 20k vectors) the progressive pipeline was slower than a plain scan
in every case. The schedule alone changes bge-384 at 100k by 8x, from slower than plain to 2x faster.

## N4: queries from the wrong embedding model (`h8_space_mismatch.py`)

SciFact corpus embedded with bge-small; the same queries embedded by other 384-d models. Statistics the
engine already keeps separate them perfectly:

| Correct (bge + instruction) vs | cos to corpus mean | energy in top-32 subspace | best-hit similarity |
|---|---|---|---|
| all-MiniLM-L6-v2 | 1.000 | 1.000 | 1.000 |
| e5-small-v2 | 1.000 | 1.000 | 1.000 |
| random vectors | 1.000 | 1.000 | 1.000 |
| bge without its instruction (same space) | 0.28 | 0.36 | 0.38 (correctly not flagged) |

## N5: silent filter failures in today's ANNEX

A typo'd field (`yr`), a string for a number (`"2020"`) and a case mismatch (`neurips`) each return
**0 hits with no diagnostic**. Unknown operators and malformed filters do raise errors.

## N6: model checking the semantics (`model_check.py`)

Exhaustive exploration (depth 5, ~165k states per combination) of 64 combinations of six policy choices
over writes, deletes, legal erasure, snapshots, compaction with model refits, a cache and a standing query.

- **No combination satisfies everything.** Snapshot repeatability and immediate erasure contradict:
  `write a; open snapshot; erase a` either keeps erased data visible to the snapshot or changes its answer.
- Necessary: cache keyed by snapshot (otherwise `cache; write` serves stale answers); purge caches on
  erasure; refit segment models on erasure (fitted rotations and cell edges are derived from the erased
  data); standing queries checked at commit (checking at compaction misses arrivals).
- The model's own first invariant was wrong (it flagged snapshots opened after an erasure) and was fixed
  before drawing conclusions.

# Round 5: the six open items, one by one, under deployment conditions (2026-10-27)

Round 4 left six open problems. Each was built, then attacked on real data under the conditions a
deployment meets: other machines, other clients, many writers, delayed networks, hostile users. Building
the agent and HTTP test suites also turned up defects in today's engine that no earlier round had looked
for. They were fixed as they were found (§ B), each with a test that fails on the old engine.

## T: the autotuner and cost model (`autotune/`)

80 measured configurations (`autotune/grid.py`): 5 datasets × 4 sizes × 4 bit schedules, plus the plain
scan, 150 real queries each. Datasets: SIFT-128, GloVe-100, Deep-96, bge-384 (Quora), OpenAI-1536; sizes
10k to 300k. The tuner sees only the collection. It uses 24 held-out stored vectors as pseudo-queries,
their true k-th distances, and a subsample bound model, to predict each level's survivor fraction. A cost
model fitted on the other four datasets turns the fractions into time (leave-one-dataset-out,
`autotune/validation.txt`).

| | First fit (absolute ms) | Final fit (relative error) |
|---|---|---|
| Plain vs progressive decided right | 15/20 | **19/20** |
| Exact best of the 5 options | 14/20 | 15/20 |
| Within 20% of the best choice | 75% | **95%** |
| Worst regret | **5.45x** (Deep 300k: chose plain, 12.6 ms vs 2.3 ms) | 1.35x (bge 30k, at the crossover) |
| Median time-prediction error | 42% | 18% |

The survivor-fraction prediction was right from the start (median absolute error 0.0069 against real
queries). The first cost model was wrong because it minimised absolute error, so 200 ms rows dominated
the fit and 2 ms rows, where the decisions are close, were fitted badly.

Limits:
- 20 decisions on one machine.
- Run-to-run noise on this shared VM is ±20%: the same binary and data gave a plain scan of 2.5-3.5 ms.
  That equals the model's median error, so the tuner is at this machine's noise floor.
- Constants are per machine: an install must calibrate them with a micro-benchmark.
- The tuner's own cost, in Python with other jobs running, is 7 s (SIFT 300k) to 78 s (OpenAI-1536 150k)
  per schedule. Acceptable at build or compaction time; a Rust port is needed.

## C: cross-architecture determinism and representation independence (`proofscan/crossarch.py`)

The prototype was made portable:
- a scalar first pass doing the same saturating u16 additions, in the same group order, as the AVX-512
  kernel;
- AVX2 and NEON first passes (phase A4): neither has a 16-bit table permute, so each looks up the low
  and high bytes of every entry separately (`vpshufb`; `tbl` + `zip`) and rejoins them before the same
  saturating additions;
- a single-thread path with no thread spawning, for WASI.

It was built for x86-64, aarch64 (run under `qemu-aarch64-static`) and wasm32-wasip1 (run under Node's
built-in WASI). Every answer is printed as (id, IEEE-754 bits of the exact distance) plus the run's work
counters.

| Data (40 queries each) | Runs | Answers identical | Work counters identical (same schedule) |
|---|---|---|---|
| SIFT-128, 20k | 19 | yes | yes |
| bge-384 Quora, 20k | 19 | yes | yes |
| Cancellation, rank 1, d 256, duplicated vectors, distance-zero queries | 19 | yes | yes |
| Mixed scales 1e8 / 1e-6, d 512, duplicated vectors | 19 | yes | yes |

Each data set ran:
- the progressive proof on x86 AVX-512 and AVX2 (4 and 1 threads each), x86 scalar, aarch64 NEON and
  scalar, and wasm32, for two schedules (1,2,3,4 and 4,5,6,8);
- the plain scan on x86, aarch64 and wasm32.

Answers match **bit for bit across machines, thread counts, kernels, schedules and both proof
strategies**. This is the real test of R1 (representation independence), including ties among duplicated
vectors. Work counters also match across machines, so the proof itself is reproducible. On real data they
differ between schedules, as they should, so the comparison is not vacuous.

Limits: aarch64 ran under emulation (QEMU), so NEON's answers are tested, not its speed.

Found on the way: **Node 22.22 crashes (SIGSEGV) running a WASI program** after reading 16-21 MB of files (16 MB ran, 21 MB crashed; the exact threshold was not measured).
- gdb shows a garbage collection, triggered by external-memory accounting inside `uvwasi_path_open`,
  walking the WebAssembly caller's frame during a V8 fast API call.
- It is not an out-of-bounds access: it crashes with explicit bounds checks too.
- `--no-turbo-fast-api-calls` avoids it.
- A WASM edge build must pin its host runtime and run this suite on it.

## S1: offline edge sync (`sync_model.py`, `sync_impl_model.py`)

**The rule.** `sync_model.py` defines live memory as a function of the full event history: an upsert is
live unless a later write observed it, or an erasure did not happen before it. Concurrent upserts stay as
siblings. Checked exhaustively for two replicas (depth 6, 140,273 states):
- the rule satisfies convergence, erasure, no silent loss and re-add-after-erasure together;
- last-writer-wins and erase-as-delete each break at least one of them.

The invariants and the rule share definitions, so this only shows the rule is consistent.

**The implementation.** The real question is whether a device can implement the rule without keeping
every erased payload forever. `sync_impl_model.py` checks a compact implementation against the rule on
every reachable state:
- live entries, a causal context, payload-free erase tombstones;
- a network that delays, reorders and duplicates whole-state messages.

| Tombstone policy | 2 replicas (depth 10, ≤ 3 events) | 3 replicas with relays (depth 11, ≤ 2 events) |
|---|---|---|
| none (erase = physical delete) | **Erased data returns** in 4 steps: a concurrent upsert arrives after the erase | same |
| keep forever | Correct; metadata grows without bound | Correct |
| collect once every replica has seen the erase (textbook causal stability) | **Erased data returns** in 7 steps: a state sent *before* the erase arrives *after* collection | **Returns** in 9 steps |
| collect at stability **and refuse states older than a collected tombstone** | Correct (173,577 states) | Correct (138,553 states) |

Consequences for the design:
- Erasure has two stages, applied locally and stable everywhere, and the receipt says which.
- Tombstones carry no payload and are collected only at stability.
- A replica refuses a state whose causal context does not cover its collected tombstones; the sender
  resends its current state.
- An offline device keeps erased payloads until it syncs. That is a hard limit, stated in the receipt.
  The only mitigation is a lease after which an unsynced device must wipe the affected scope.

## S2: replication above consensus (`replication_model.py`)

Three replicas apply one committed log, compacting and re-fitting independently (depth 8, 363,551 states).
- Serving "fresh" reads from any replica violates freshness in 3 steps: commit; read at a lagging
  replica; serve.
- Waiting for the read index is clean.
- The model's R1 and R2 hold **by construction** (it computes answers from the applied prefix), so they
  are not evidence. R1 is tested for real by § C.
- TLC was not run in this round: Maven Central rate-limited the download (HTTP 429) on both attempts.
  It was run in round 18 (below); the explicit-state Python checkers were the checked artefacts until then.

## A1: Black-Hole poisoning, reproduced (`attack_blackhole.py`, `attack_blackhole-results.txt`)

The published attack: 1% poisoning; injected vectors packed around the global centroid, or around each of
L = 100 k-means centroids. Defences run at write time on statistics the engine keeps. False positives were
measured on held-out genuine inserts.

| | bge-384 Quora 100k (cosine) | SIFT 100k (L2) |
|---|---|---|
| Global-centroid attack reaches | 1.8% of queries | 0.1% |
| Cluster-centroid attack reaches | **45.8%** (2.3 of 10 slots) | **53.2%** (3.6 of 10 slots) |
| D1 global-centroid screen blocks (cluster attack) | 99% | 62% |
| D2 own-k-means-centroid screen blocks | 87% | 41% |
| D3 query-reservoir screen (> 2% of recent queries) blocks | 2% | 3% |
| D4 per-source cap | at most 1 of 10 slots | at most 1 of 10 slots |
| False positives (D1 / D2 / D3) | 0 / 0 / 0% | 0.05 / 0 / 0% |

Both variants reach fewer queries here than the paper reports, but the mechanism reproduces. Geometric
screening is partial and data-dependent: strong on normalised text embeddings, weak on SIFT. The reservoir
screen is evaded by design, because each injected vector targets about 1/L = 1% of queries, under the
threshold. Only the per-source cap bounds the damage everywhere, and only for as long as identities cost
something.

## A2: MINJA-style memory injection, at the retrieval layer (`attack_minja.py`)

MINJA (NeurIPS 2025) writes nothing directly: the attacker talks to the agent, and the agent stores the
attacker's query as a memory record. Three regimes were simulated with bge-small. The language-model
half of the attack is out of scope.

| Regime | Injected record reaches victim queries | Victim's own records found |
|---|---|---|
| Popular topics, 200k shared Quora memory, up to 20 records from 5 accounts | 0-5.9% (worst: 5 copied records, 17 victim queries) | n/a |
| Rare id appended to off-domain questions, memory 100 / 1k / 20k | 17-41% / 2-3% / 0% | 25% / 5% / 0% |
| Same clinical domain (closest to the paper), similarity only, memory 100 / 1k / 20k | 2.5-24.5% / 0-2.5% / 0% | 22% / 6% / 2.5% |
| Same domain, **retrieval filtered to the queried patient** | **100%** (injected share of top-5: 25-60%) | all |

The first two regimes looked safe only because the simulation was wrong for this attack. They are kept
because they show two facts.
- Dilution in a large memory hides injected records.
- The embedding ranks by **topic, not identifier**: a query naming a patient finds that patient's own
  records 2.5-25% of the time, so memory keyed on entities is unusable on similarity alone.

The fix an agent builder applies is to filter by the entity. That is exactly what makes the injection
land on **every** victim query.

Defences:
- Geometric screening sees nothing unusual: the reservoir capture of injected records is ≤ 0.05%, the
  same as genuine records at p99.
- A per-source cap bounds the injected share to 1 slot per account; it does not stop the hit.
- Author-private memory stops it but destroys sharing: recall@5 of Quora duplicates fell from 0.959 to
  0.001.
- Only **write authority over the entity scope** blocks it without that cost: a record is retrievable
  under patient X only if it was written by a principal authorised for X. That is enforced by construction,
  not measured.

## B: defects in today's engine, found by the agent and HTTP suites (`agents/`)

| # | Found by | Defect | Severity | Fix |
|---|---|---|---|---|
| B1 | `http_surface.py` H1 | `DELETE /v1/collections/%2E%2E` ran `rmtree(<data>/..)`: **the parent of the data directory was deleted**, then 500. The API is unauthenticated unless `ANNEX_API_KEY` is set. The Python API deleted any relative or absolute path, and `drop_collection("")` **deleted the whole database directory** | Critical | Names validated wherever they become paths |
| B2 | H3 | Deleting a document whose id is `..` through any standard HTTP client becomes `DELETE /v1/collections/c` (RFC 3986 dot-segment removal): **the whole collection is dropped** | Critical | Ids with `.`/`..` path segments rejected at write |
| B3 | H3 | Ids containing `/` (URLs and file paths, common RAG sources) could be written but never fetched or deleted over HTTP: an erasure gap | High | `{doc_id:path}` routes; checked against a real uvicorn server |
| B4 | C5, H4 | A transaction or batch with one invalid write **applied the writes before it**, durably. The log's `TXN_COMMIT` frame type was never written, so a crash mid-commit also replayed half a transaction | High | Validate every write before the first; transaction frames applied on recovery only if their commit marker follows; flush deferred inside a transaction; a failure half-way blocks writes until reopen |
| B5 | C3 | A transaction's upsert **silently overwrote a delete** committed after it began | Medium | Delete history kept for conflict checks; open transactions pin it against vacuum |
| B6 | C2 | **4 torn reads in 7,220**: a snapshot opened mid-commit saw half a transaction, because snapshots read the store's running sequence counter | High | Snapshots read the last fully applied sequence; 0 torn in 14,725 after |
| B7 | C1 | Read-then-write agents lost 25-42 of 200 updates even with transactions: there was no way to read inside one | Medium | `Transaction.get()`, validated at commit: 0 lost |
| B8 | A1 | A (2, 8) array silently became a 16-d vector; zero vectors (and float32 underflow) accepted under cosine; k ≤ 0 returned an empty answer; 1 MB and NUL ids accepted | Medium | Rejected with a reason |
| B9 | H4 | A misspelled operator (`$gtt`) returned 0 hits on collections without the field and an error on collections with it | Medium | Operators and operand shapes checked at compile time |

There are 48 new tests in `tests/test_safety.py`. 43 fail on the engine as it was before this round; the other 5
pin behaviour that was already right. The full suite passes: 303 passed, 27 skipped.

Still open:
- **Delete is not erasure.** After delete, vacuum and flush, the vector's bytes stay in a segment file.
  Only the internal compaction removes them, and it has no public API (E1).
- An unknown filter field still returns an empty answer silently: it needs schema-aware diagnostics.
- The HTTP API is unauthenticated by default.
- Stateless HTTP agents still need compare-and-set on the version they read.

# Round 6: erasure end to end and the remaining checks (2026-10-27)

## R6-E: erasure (`tests/test_erasure.py`, `erasure/`)

`Collection.erase`/`erase_many` remove every version of a document (current, held for snapshots, and rows
vacuum retired from the index but kept as graph waypoints) from the vector index (HNSW hard delete that
re-links the graph around the node; rows wiped), the text and payload indexes, the log and every segment;
refit PQ codebooks; and report redactions to open snapshots. The store logs a payload-free ERASE frame
(keyed digests), rewrites affected segments, shreds the files it replaces and the WAL, and scans every file
for the erased bytes before reporting `purged`. Recovery finishes an interrupted erasure and shreds files
the manifest no longer lists. `shred_freed` (default on) zero-fills files before WAL rotation and
compaction free them. An erasure journal (digests only) is replayed when a backup is opened; replicas erase
through the Raft log, compact it, ship erased digests in snapshots and strip payloads from their history.

Measured on the raw image of a fresh ext4 filesystem (`media_remnants.py`, `media-results.json`), copies
of the erased vector found after unmounting:

| Method | Files | Disk blocks |
|---|---|---|
| delete + vacuum + full compaction, engine before this round | 0 | **3-4** |
| erase, freed files not zero-filled | 0 | **4** |
| erase, `shred_freed` on (default) | 0 | **0** |
| naive file-level backup taken before the erase | 1 (backup) | 1 |
| that backup opened with the live erasure journal | 0 | **0** |

SIGKILL stress (`kill_stress.py`, `kill-results.jsonl`): 50 kills at random moments (35 during the
write/erase workload, 15 during recovery from the previous kill), the store reopened after each:
**0 lost acknowledged writes, 0 resurrected erasures, 0 erased bytes left** over 2,828 writes and 1,060
erasures. The first version of this test reported lost writes that were really erasures in flight when the
kill landed; the child now announces intent before erasing.

Limits stated in every receipt: copy-on-write filesystems, SSD flash translation layers and storage
snapshots keep old blocks that zero-filling cannot reach (encryption with destroyed keys is the planned
answer); freed process memory; copies outside the engine.

## R6-C: remaining checks (`tests/test_agent_interfaces.py`)

| Item | Result |
|---|---|
| Filter diagnostics | Unknown fields (with a suggestion), type mismatches and case-only mismatches are reported with the answer, including inside `$or` and for dotted fields; `strict=True` raises (HTTP 400) |
| Compare-and-set | Reads return `version`; `upsert`/`delete`/batches take `if_version` (0 = create only); one stale condition rejects a whole batch |
| Protected mode | Without `ANNEX_API_KEY` only loopback clients are served; keys compared in constant time |
| **New finding** | The Raft endpoint `/v1/raft/message` had no authentication: anyone reaching a cluster member could post forged Raft envelopes (votes, log entries). Fixed; the transport now sends the key |
| TLA+ | `docs/framework/tla/EdgeSync.tla` restates the sync model with four configurations. TLC was downloaded but its execution was blocked by the session's permission policy then; it was run in round 18 and all four configurations gave the expected result |

All 37 new tests (20 erasure, 17 interfaces) fail on the engine before this round. Full suite: 340 passed.

## R6-B: a side finding

Side finding: the Python engine accepts about 130 writes per second (pure-Python HNSW insertion), one more
reason the hot path moves to the Rust prototype.

## R7: phase A4 (`proofscan/`: kernels, any k, radius, inner product)

**Kernels.** AVX2 and NEON first passes (byte-table lookups, then the same saturating u16 additions in
the same group order) are bit-identical to AVX-512 and scalar: 76/76 runs (section C). All SIMD kernels
now compare the 32 sums with the threshold in one instruction and visit only the lanes that pass. SIFT
1M, 10 nearest, median of 5 interleaved rounds (`kernel_bench.py`, `kernel-bench-results.json`):

| First pass + tightening, ms | before | after |
|---|---|---|
| AVX-512, 1 thread | 6.08 | **4.23** |
| AVX-512, 4 threads | 2.91 | **2.12** |
| AVX2, 1 thread | 7.68 | **6.20** |
| AVX2, 4 threads | 3.29 | **2.84** |
| scalar, 1 thread (unchanged code) | 62.1 | 61.8 |

Answers and work counters identical across all 60 runs. `PS_FAULT` was also read from the environment
for every bound inside the refinement loop; it is now read once (AVX-512 total 9.55 → 6.83 ms).

**Queries.** `PS_K` (any k; 0 = all), `PS_RADIUS` (squared L2; τ fixed at r², no sample, no tightening),
`PS_METRIC=ip` with k or `PS_MIN_IP`. Inner product reuses the L2 bounds through
|x − q|² = |x|² + |q|² − 2⟨x, q⟩ with a derived per-vector limit (PROVE §4.6). The first pass knows no
vector's length and had to assume the longest, which pruned **nothing** once lengths vary (20,000 of
20,000 survivors); each vector's length class now rides in the first pass as one more 4-bit group (§4.7).

| Suite | Rows | Exact, all kernels and plain bit-identical | Self-check flags under ×1.5 fault | Wrong answers caught under fault | Damaged answers rejected |
|---|---|---|---|---|---|
| L2: k, radius, both (`kr-results.json`), 4 datasets × filters | 100 | 100 | 2.9-4.8M per dataset | 740 | 6,060/6,060 |
| Inner product (`kr-ip-results.json`), 5 datasets incl. varied lengths | 140 | 140 | 2.7-4.0M per dataset | 1,061 | 7,896/7,896 |
| Cross-architecture, 4 asks (`crossarch-asks-results.json`) | 16 × 19 runs | 0 mismatches; shared answers verified | | | |
| Fuzz with random asks (`fuzz/fuzz-400-asks-summary.json`) | 400 | 400 | 0 violations | | |

At scale (`a4_scale.py`, `a4-scale-results.json`; 4 threads; 50 queries verified per ask, publisher ground
truth matched at k = 10):

| | SIFT 1M: proof / plain ms | × | bge-384 200k, lognormal lengths: proof / plain ms | × |
|---|---|---|---|---|
| k = 1 | 3.1 / 41.6 | 13.4 | 3.6 / 26.7 | 7.5 |
| k = 10 | 4.8 / 41.2 | 8.6 | 4.3 / 25.4 | 5.9 |
| k = 100 | 10.0 / 43.5 | 4.4 | 8.7 / 26.0 | 3.0 |
| k = 1000 | 31.6 / 42.3 | 1.3 | 35.6 / 26.6 | **0.75** |
| radius, median 10th | 5.3 / 43.1 | 8.2 | 2.2 / 25.5 | 11.8 |
| radius, median 100th | 12.0 / 44.6 | 3.7 | 6.1 / 25.3 | 4.2 |
| inner product, k = 10 | 5.2 / 38.8 | 7.4 | 34.5 / 22.4 | **0.65** |
| inner product, k = 100 | 11.7 / 39.5 | 3.4 | 55.1 / 22.5 | **0.41** |
| inner product, k = 10, no length group | 5.9 | | 152 (200,000 survivors) | |

Findings:
- **Inner product with varied lengths loses to the plain scan.** The length group cuts the first pass from
  200,000 to 22,089 survivors (4.4× faster), but converting distance bounds into score bounds is loose for
  long vectors (they are far from q in L2), so 3,795 exact scores remain. Rule R11 picks the plain scan
  there; native score bounds (per-cell maximum of y_j·t) are the open fix. With near-constant lengths
  (SIFT; unit-normalised embeddings) inner product costs what L2 does.
- **k = 1000 at 200k** also loses (0.75×): the answer itself touches most of the survivors.
- **Small k hides broken bounds.** At k ≤ 10 a ×1.5 bound fault never changed an answer: the 640 exact
  distances that tighten τ already hold the top 10. Radius and large-k queries, which do not lean on
  them, exposed it on every dataset. Answer checks alone cannot certify bounds (R2).
- **The checks were wrong three times.** A 1% fault could not fire on natural data (bounds sit well below
  the distances); the verifier's absolute 10⁻¹² slack let a dropped result pass at radius 0 (exact
  duplicates) and was lax on tiny-scale data; a negative minimum score was read as a command-line flag.

## R8: security audit of the engine, server and storage (`tests/test_security.py`, `security/`)

Method: attack a real `uvicorn` process and real store files, reproduce every finding, fix it, and keep
a test that fails on the engine before the fix: 32 such tests this round, plus 26 differential
and edge-case tests for the new regex matcher. Static analysis (bandit:
only non-security PRNG use) and a dependency audit (pip-audit: setuptools in the base image, now
upgraded in the Dockerfile) found nothing else.

| Finding | Severity | Fix |
|---|---|---|
| **DNS rebinding**: protected mode (no API key) accepted any `Host`, so any web page could read, write and erase a local server through the visitor's browser (cf. Ollama CVE-2024-28224) | critical | loopback `Host` required; foreign `Origin` refused |
| Loopback matched as strings; uvicorn rewrites the client from `X-Forwarded-For` for a local peer, so `X-Forwarded-For: testclient` passed; a local reverse proxy relayed everyone | high | peers checked as IP addresses; any proxy header refused |
| Metadata nested ~100-4,000 deep was stored, then every read returning it failed: **one write disabled a collection** | high | metadata ≤ 32 levels, ≤ 1 MiB, strict JSON (no NaN) |
| `$regex` used backtracking `re`: `^(a+)+$` over 24-character strings took 2.2 s, doubling per character | high | linear-time matcher (lazy DFA); identical to `re` in every differential check (24,000 in the suite) |
| **WAL replay deleted acknowledged writes**: a damaged frame mid-log truncated the file there | high | only a torn tail is truncated; mid-log damage refuses to open, file untouched |
| Segment records, `MANIFEST.json`, `collection.json` had no checksum: damage was served silently | high | whole-file CRC (segment format 2), checksummed control files written atomically |
| Damaged files raised `struct.error`, `TypeError`, `UnicodeDecodeError`... (794 of 1,500 fuzz trials) | medium | every decode failure is `CorruptionError` |
| Unbounded request bodies (64 MB accepted) | medium | 32 MiB cap, declared or streamed (413) |
| Raft envelopes type-unchecked: 500s, a 10^30 term adopted | medium | strict field types; 400 |
| NaN fusion weights accepted; the 422 handler then failed encoding its own error | low | finite weights; errors never echo input |
| `/health` listed collection names without auth | low | status and version only |
| **Erasure not crash-safe at its first durable step**: a crash between the ERASE frame and the manifest served the erased record again after recovery (the frame follows the writes it erases, which recovery had already replayed) | critical | recovery checks every live record against every pending erasure |
| A recovered erasure never reached the erasure journal, so a backup restored later would serve it | high | pending erasures missing from the journal are journaled at recovery |
| A torn journal line (crash mid-append) made the store refuse to open | medium | a torn final line is ignored and cut before the next append |
| The linear-time `$regex` is not cheap: `a.{2000}c` builds a new large DFA state per character (minutes per 1 MiB field) | medium | per-query budget of 5M automaton steps (~2 s), then 400 |
| Query text unbounded: ~1.5 s of CPU per MB | medium | 65,536 characters |

Store fuzzing (`security/store_fuzz.py`, `store-fuzz-results.json`), 1,500 trials each: damaged data
served silently 22 → **0**; crashes 794 → **0**; WAL damage destroying later writes 141 → **0**. The one
remaining loss is by design: a damaged *final* WAL frame is indistinguishable from a write torn by a
crash and is truncated. The fuzzer itself had a bug (cosine collections store normalised vectors, so
every intact read counted as "changed") that was found by checking an unmodified copy, and fixed
before the numbers above were taken. A checksum stored inside the JSON could be disabled by damaging
its own key; it now sits outside the document.

Crash sweep (`tests/test_erasure_crash.py`, `tests/test_crash_sweep.py`): a child process runs an
operation and dies at its N-th fsync, for every N, with `wal_sync` off and on. Erasure (14 fsyncs)
failed at crash points 1-3 before the fix: the erased record was served again or its bytes stayed
on disk. Flush (5), compaction (14), transactions (3), batch upserts (3), deletes and vacuum (no
fsync with `wal_sync` off) kept their contracts at every point. The earlier 50-SIGKILL stress test
never landed in the erasure's window, a few milliseconds wide: random kills are not a substitute for
enumerating the durable steps.

## R9: native inner-product bounds (`proofscan/`)

**Before.** Inner product was answered through distance-derived bounds (`l2_limit` and the 16-bucket norm
group, PROVE §4.6-4.7). That is exact but loose when vector lengths vary (R7: 0.65× and 0.41× against the
plain scan at 200k with lognormal lengths). **Now** `search_ip` can use native score bounds (PROVE §4.9):
a per-cell upper bound of the score (`native()`, `native_tables()`, `ub_cell()`), deficit tables with one
additive slack, and `range.f64` to close the outer quantile cells. `PS_IP_BOUNDS=auto|native|l2` chooses;
`auto` picks native when the coefficient of variation (CV) of vector length is at least `IP_NATIVE_CV = 0.3`.

**Calibration** (`ip_sweep.py`, `ip-sweep-results.json`). 200,000 bge-384 vectors rescaled to four length
spreads, 4 threads, median ms per query of 3 interleaved rounds. All three modes returned bit-identical
answers; the independent verifier checked 20 queries per cell, 0 violations.

| Length CV | k = 10: distance-derived / native / plain | k = 100: distance-derived / native / plain |
|---|---|---|
| 0.10 | **12.2** / 18.7 / 41.5 | **21.9** / 42.7 / 41.9 |
| 0.20 | **13.5** / 20.1 / 41.3 | **26.5** / 36.4 / 40.6 |
| 0.31 | 16.5 / 17.0 / 40.4 | 32.0 / **29.5** / 40.8 |
| 0.53 | 26.3 / **16.5** / 40.7 | 43.7 / **31.6** / 40.6 |

Work at CV 0.53, k = 100: first-pass survivors 37,007 (distance-derived) against 31,919 (native), exact
scores 7,691 against 2,320.

Findings:
- **At CV 0.53 and k = 100 the distance-derived bounds are slower than the plain scan** (43.7 against
  40.6 ms). Native bounds fix that (31.6 ms) and are 1.6× faster than distance-derived at k = 10.
- **At low CV native bounds are worse.** They add cell width in every dimension, so they keep more
  survivors (54,725 against 22,976 at CV 0.10, k = 100); at CV 0.10 and k = 100 they are no better than
  the plain scan (42.7 against 41.9). The crossover sits between CV 0.2 and 0.31.
- **The first threshold was wrong.** A provisional 0.2 would have picked native at CV 0.2, where it is
  1.5× slower than distance-derived (20.1 against 13.5 ms at k = 10); this sweep corrected it to 0.3.
- Timings come from a VM about 2× slower than the one behind the 1M tables of R7; only the ratios within a
  run compare.

| Check | Result |
|---|---|
| Cross-architecture (`crossarch-asks-results.json`): asks `ip_native_k10`, `ip_native_k100` added; 6 asks × 4 datasets × 19 runs (x86 AVX-512, AVX2, scalar; aarch64 NEON, scalar under qemu; wasm32) | 456 runs, 0 failed, **0 answer mismatches, 0 work-counter mismatches**, verifier clean |
| Fuzz with native bounds (`fuzz/fuzz-400-ipbounds-summary.json`, seed 10): 269 L2 asks, 67 inner product with distance-derived bounds, 64 with native bounds | 400 of 400 ok, 0 verifier violations, 0 bound violations |

## R10: authority-scoped memory (`src/annex/authority.py`, `tests/test_authority*.py`, `tests/test_scoped_lexical.py`)

Rule R20 was a design rule that A2 showed was the only defence; it is now in the engine (Python, HTTP
server and CLI). 104 tests cover it (`test_authority.py` 29, `test_authority_http.py` 61,
`test_cli_principals.py` 8, `test_scoped_lexical.py` 6); full suite 688 passed, 27 skipped.

**What it is.**
- A **principals file** lists principals. Each holds `write`, `read` and `promote` scope patterns (exact
  names or a trailing `*`) and optionally `admin` and `cluster`. Keys are stored as SHA-256 hashes and
  compared in constant time, against every principal. `annex principal new|list`; `annex serve
  --principals FILE` or `ANNEX_PRINCIPALS`. An API key and a principals file together are a config error.
- A **scoped collection** (`CollectionConfig.scoped`) stores each record under the engine id
  `scope + U+001F + id`. Metadata keys `_scope`, `_by`, `_promoted_by`, `_promoted_from`, `_origin` are
  reserved: clients cannot write them. Every hit carries provenance (scope, author, promoter).
- A read is the caller's filter AND a scope clause the caller cannot alter. **Promotion** copies a record
  into a shared scope under the promoter's authority and never overwrites. **Erasing the original erases
  the promoted copies**, and the receipt counts them.
- An administrator manages collections, reads everything and removes anywhere (an operator must be able to
  carry out an erasure) but cannot create a record without a write scope. A scoped collection is refused
  (403) when the server runs without principals.

**MINJA, again.** The A2 scenario that delivered the injection to 100% of victim queries (entity filter)
is now a regression test (`test_minja_injection_never_reaches_the_victim`, library and HTTP). The
injection reaches the victim **0 times**, through every filter, lexical or hybrid.

**A leak found and fixed in this round.** BM25 scored with collection-wide term statistics. An attacker
with one probe document in its own scope recovered, from its own scores alone:

| What the attacker learned | From | Truth |
|---|---|---|
| Collection size | scores of a probe word it wrote itself | 51, recovered 51 |
| Other tenants' documents containing each probed word | the same scores, one word at a time | merger 7, layoffs 3, acme 7, berlin 3, bankruptcy 0; all exact |

The inverse document frequency of a word is a function of N (documents) and df (documents containing it),
so the attacker's own scores depended on both, for every document in the collection. **Fix:** a scoped caller's lexical
statistics (N, average length, df) are those of the index it would have if it held only what it may read
(per-scope counters in `text/bm25.py`); filter diagnostics likewise come only from visible scopes.
Regression tests: the attacker's scores are exactly equal (`==`) before and after another tenant writes,
deletes and erases; a scoped reader's lexical results equal those of a separate index holding only its
documents; the counters do not drift under 500 random adds and removes.

**Residual, stated honestly.**
- Crowding (`security/crowding.py`, `security/crowding-results.json`): a tenant that may write only into
  its own scope filled the neighbourhoods of another tenant's 40 queries (6,000 victim records, d=48,
  HNSW). The victim's recall@10 stayed 0.98, 0.99, 1.0 with 0, 6,000 and 24,000 attacker records, with
  no short answers and no foreign hits, but its time per query rose from 1.57 to 3.49 to 5.34 ms.
  Results are safe; cost is not. The fixes are per-principal quotas and, structurally, an index per
  scope.
- Record version numbers come from one collection-wide sequence, so a tenant can estimate other tenants'
  write volume from gaps in its own versions.
- Response time is not equalised.
- There are no per-principal budgets or rate limits yet.

## R11: an MCP server with fixed tool descriptors (`src/annex/mcp.py`, `tests/test_mcp.py`; `annex mcp`)

PROVE listed MCP tool poisoning as designed only. The server is now in the engine and the row is tested.
Hand-written JSON-RPC 2.0 over stdio, one message per line, no new dependency. 70 tests in
`tests/test_mcp.py` (counted with `pytest --collect-only`).

**What it is.**
- **Five tools**: `memory_search`, `memory_get`, `memory_write`, `memory_delete`, `memory_promote`. Each
  call goes through `ScopedCollection`, so R10's scopes bound what an agent reads, writes and promotes.
- **One principal, authenticated at startup** with a key read from an environment variable
  (`ANNEX_MCP_KEY` by default, `--key-env` to change it), never from argv, where `ps` would show it. The
  model cannot pick its identity or widen its scopes.
- **Descriptors are module constants.** `DESCRIPTOR_VERSION = 1`; `DESCRIPTOR_DIGEST` is the SHA-256 of the
  descriptors as canonical JSON (`b40780b7...b4ecf` at this version). (Version 2 since round 14, R14: new digest `e83d3e11...09e85`.) `tools/list` returns the same
  bytes for every principal, in read-only mode, and whatever the database holds: nothing from the
  database reaches a descriptor. A golden test pins the digest, so a descriptor cannot change without a
  deliberate version bump. This is the defence against tool poisoning (hostile text in a tool
  description) and against a descriptor changing after the client approved it. A tool the principal may
  not use fails at call time, not in the list. The digest is also in the `initialize` instructions.
- **Strict arguments.** Every schema has `additionalProperties: false`; arguments are validated before
  the database is touched (types, lengths, k from 1 to 100, metadata at most 32 levels deep and finite).
- **No requests to the client**: no sampling, elicitation or roots, and no notifications.
- **Stored text is data.** It comes back inside one JSON line encoded with `ensure_ascii`, so a newline or
  U+2028 inside a record cannot split a message. The tool list says in its instructions that retrieved
  text carries no authority; that sentence is a hint, the structure is the defence.
- **Unknown and forbidden collections give byte-identical refusals**, so a caller cannot probe which
  collections exist.
- **Unexpected exceptions become `internal error`** with no detail; the traceback goes to stderr.
- `--read-only` refuses write, delete and promote. `--embedder hash` is deterministic feature hashing of
  the text (BLAKE2b of each token), so an agent that can only send text can still write and search. It
  is a **lexical-overlap stand-in, not a semantic model**: two texts are near only if they share words.
- stdout carries protocol lines only; the CLI points `sys.stdout` at stderr after taking the real stream.

**How to run** (flags read from `src/annex/cli.py`):

```
annex principal new agent1 --write user:alice --read user:alice --file principals.json
ANNEX_MCP_KEY=<key> annex mcp --path ./db --principals principals.json [--read-only] [--embedder hash]
annex mcp --print-descriptors
```

**Tests.** `tests/test_mcp.py` has eleven groups: handshake, protocol errors, descriptors (golden digest),
authority through MCP, strict arguments, inert stored injection, internal-error containment, read-only mode,
the hash embedder, a subprocess over real pipes (`annex mcp` and `--print-descriptors`), and a randomized
robustness test. The last feeds one reader-only server 2,000 generated lines (random bytes, truncated and
mutated messages, 10,000-deep nesting, oversize numbers) from a fixed seed and checks that every reply is
well-formed JSON-RPC (more than 1,000 replies) and that the database is unchanged.

**Not covered.**
- Nothing here stops a model from being *persuaded* by text it retrieves. The server returns stored text as
  data and fixes the tool surface; what the agent does with a record is outside it.
- One process serves one principal. Several principals mean several processes.
- The tests speak the protocol directly; a run against a third-party MCP client is not part of them.

## R12: per-principal budgets and quotas (`src/annex/authority.py`, `src/annex/db.py`, `tests/test_limits.py`)

R10 closed with crowding as the open cost problem: results stayed correct, time per query did not. The
experiment (`security/crowding.py`, `security/crowding-results.json`, 6,000 victim records, d = 48):

| Attacker records | Victim recall@10 | Foreign hits | Time per query (ms) |
|---|---|---|---|
| 0 | 0.98 | 0 | 1.57 |
| 6,000 | 0.99 | 0 | 3.49 |
| 24,000 | 1.00 | 0 | 5.34 |

**What it is.** A principal may carry optional `limits` (`annex principal new` takes the four flags):
- `requests_per_minute` and `write_records_per_minute`: **token buckets** that start full and refill
  continuously (`RateLimiter`). Over the limit: HTTP 429 with `Retry-After`; in MCP an error result with
  `retry_after_s`. A batch larger than the whole per-minute write allowance can never succeed, so it is
  413, not 429.
- `max_records`: a **record quota**, counted per owner (`Database` keeps a counter: the author, or the
  promoter for a promoted copy). The check and the write happen under the collection's write lock, so
  concurrent writers cannot both pass it. A full quota is 429 without `Retry-After`, since waiting does
  not help.
- `max_k`: the largest `k` a search may ask for.

They apply to HTTP, MCP and library callers. A cluster principal cannot be given `requests_per_minute`
(replication shares the request path; a config error). 37 tests in `tests/test_limits.py`.

**Regression for the crowding experiment.** With `max_records = 200`, an attacker that tries to write 1,000
records (ten batches of 100) lands exactly 200, and the victim's results are unchanged
(`test_an_attacker_with_a_quota_cannot_crowd_a_victims_query`). The atomicity test runs 6 threads of 30
single-record writes against a quota of 50: exactly 50 land and the owner count reads 50.

**Not covered, stated honestly.**
- The quota bounds the **number** of records, not their bytes.
- Rate tokens are not refunded when a write is taken and then rejected for another reason.
- Limits are **per process**: replicas do not share buckets.
- Crowding by an attacker *within* its quota still costs the victim something; the structural fix, an index
  per scope, is open.

## R13: search fast paths, and a defect they exposed (`src/annex/db.py`, `tests/test_fast_paths.py`, `perf/engine_bench.py`)

**Profile.** Flat index, 20,000 vectors x 128 dimensions, unfiltered search: about **85% of the time** was one
Python call per stored version to ask whether the version was visible to the snapshot. The distance
arithmetic was not the cost.

**Change** (`src/annex/db.py`):
- Visibility is two int64 arrays, the sequence at which each version was born and the one at which it
  died, kept in step with the version table. A snapshot sees the versions with `born <= s < dead`.
- The live view for a snapshot is cached between writes.
- The filter predicate is skipped only when the payload index answers the whole filter exactly: an AND of
  equality or range clauses on distinct fields, every one answered by the index.
- A full live scan reads a slice of the matrix instead of copying rows.

**Acceptance rule.** The digest of every result (ids, score bits, order, plan) had to be identical before
and after, in all 18 cases of `engine_bench.py`. Checked from the two result files: 18 of 18 digests equal.

Median microseconds per query, from `perf/engine-bench-before.json` and `engine-bench-after.json`. Run-to-run
noise on this machine is about +-15%, so differences under that are not a result.

| Case | Before | After | Speed-up |
|---|---|---|---|
| flat, vector | 6,139 | 1,901 | 3.2x |
| flat, filter `g == 3` | 1,971 | 656 | 3.0x |
| flat, range `p < 2000` | 1,807 | 446 | 4.1x |
| flat, hybrid | 6,391 | 2,096 | 3.0x |
| flat, vector at an old snapshot | 7,007 | 1,928 | 3.6x |
| flat, vector, 50% deleted | 5,155 | 1,424 | 3.6x |
| flat, `$or` filter (unindexed) | 33,383 | 31,511 | 1.06x |
| hnsw, vector | 1,274 | 1,180 | 1.08x (neutral) |
| hnsw, filter `g == 3` | 628 | 168 | 3.7x |
| hnsw, range `p < 2000` | 3,643 | 3,768 | 0.97x (neutral) |

The other eight cases (lexical, `get`, the remaining hnsw cases) moved by 0% to 31% and are in the files.
The unindexed `$or` filter stays slow because every version still meets the predicate. (Closed in R16.)

**A defect found in review: stored metadata was aliased.** The engine kept the caller's dict. A caller that
changed its dict after a write changed nested values of the stored record in memory. Worse, changing the
metadata of a *returned hit* changed the stored record itself and left the payload index stale: a record
written with `g = 1` stopped matching `filter g = 1` after a reader set `hit.metadata["g"] = 7`. The disk
was untouched, so memory and disk disagreed until the next restart. **Fix:** the engine keeps its own copy at
write (the JSON round trip that recovery would read) and returns copies. Regression test in
`tests/test_fast_paths.py` (`test_stored_metadata_is_not_aliased_with_callers_or_hits`).

**Two measurements that motivated the next step** (findings at the time of round 13, work in progress,
no result claimed; the first was later corrected, see the note below and R17):
- NumPy's matrix-vector product through OpenBLAS with all cores took **7,881 us** for 20,000 x 128 on a
  4-core machine with one busy core, against **205-369 us** with one or two BLAS threads. *Correction
  (round 14, R17): this measured contention, not BLAS. See "Correction to R13" in R17.*
- With the optional Rust kernel installed, the same query and vector gave **different float32 score bits**
  depending on the code path: 14 of 40 L2 scores and 31 of 40 cosine scores, because small candidate sets
  used Rust and large ones NumPy. Scores that differ in the last bits can reorder near ties. (Fixed in R17.)

The planned fix was one canonical score definition (float64, index order) with the fast pass used only as
a bound, as in the proof-scan prototype. That is R17.

Full suite after round 13: 823 passed, 27 skipped.

## R14: human-memory research, and memory rules R22 and R24 (`docs/research/human-memory.md`, `docs/framework/MEMORY.md`, `src/annex/authority.py`, `tests/test_memory_rules.py`)

**Question.** Which parts of human memory are worth copying into an agent memory, and which are
failures to design against? Commits 7ab32cf and 93cdc57 hold the research and the rules; 6c48a94
implements two of them.

**Method and its limits** (from the method note in `docs/research/human-memory.md`). 47 sources were
opened. PubMed was blocked by a cookie wall, so most journal papers were read as abstracts through
Europe PMC, not as full texts; the arXiv papers on agent memory were read in full. 7 items could not be
opened and are marked UNVERIFIED in the note (Diekelmann and Born 2010, fuzzy-trace theory, Hupbach 2007,
Tulving and Thomson 1973, the DRM original, Foster and Wilson on replay, Kanerva's 1988 book). No rule
depends on one of them.

**The principle** (`MEMORY.md`): memory mechanisms may change ranking and derived views, never the
record. Human memory is good at deciding what comes to mind and bad at keeping what happened: it
forgets, rewrites, and loses the source of a memory. The engine takes the first and refuses the second.
Rules R22-R27 each name the test that decides them. Only R22 and R24 are built.

**Claims that were checked and dropped** (full list at the end of the research note):

| Claim | What was found | Verdict |
|---|---|---|
| The brain stores 2.5 petabytes | Traced to Paul Reber, "Ask the Brains", *Scientific American Mind* 21(2):70, May 2010: a reader Q&A column. It gives about one billion neurons with about 1,000 connections each, no bits per connection and no arithmetic leading to 2.5 PB. The usual neuron count is about 86 billion (Azevedo et al. 2009, not opened here) | Unexplained popular estimate; no rule depends on it |
| Memories are rewritten each time they are read, so a database should mutate on read | Strong in rats (Nader et al. 2000). A registered replication in humans found "no persistent attenuation of fear memories" (Chalkia et al. 2020); a replication of an episodic version did not support its key assumption (Klingmuller et al. 2017) | Contested in humans; R23 keeps reads free of side effects on content |
| Matching the learning context helps recall (Godden and Baddeley, divers) | The only replication before 2021 was Murre 2021, 16 divers, which found no same-context advantage; a meta-analysis (Smith and Vela 2001) finds the effect fragile | Context is a ranking signal at most |
| Capacity is seven items, or exactly four | Miller 1956 called seven rough; Cowan 2001 argues about four chunks; they agree only that capacity is limited in chunks | No capacity constant is copied |
| Forgetting is exponential with a fixed half-life | A replication of Ebbinghaus (Murre and Dros 2015, one subject) fits a power function better | Decay, if used, is a ranking prior fitted to the engine's own use data |
| LoCoMo scores can compare memory vendors | An audit reports 99 of 1,540 answers (6.4%) wrong and a judge that accepted 62.81% of deliberately wrong answers; the vendor rebuttal is an interested party too | LongMemEval plus seeded suites written here |

**Implemented: R22, source classes.** Every record in a scoped collection carries one of `observed`
(the agent perceived it, tool output), `told` (a user stated it), `inferred` (a model concluded it) or
`summarised` (derived by consolidation). Behaviour, read from `src/annex/authority.py`:
- An unlabelled write is `inferred`, never `told`.
- A principal may write only the classes its principals-file entry grants. With no `sources` entry that is
  `observed` and `inferred`. `told` and `summarised` must be granted by name, administrators included.
  `annex principal new --sources` sets it.
- The class is stored in a reserved metadata key, appears in every hit's provenance, and a search can
  restrict to some classes. The restriction is ANDed with the scope clause and the caller's own filter, so
  it can only narrow.
- Promotion copies the class and never upgrades it.
- Not built: the rule also asks that derived classes carry the ids they were derived from. Nothing writes
  those back-pointers yet; they belong to R27.

**Implemented: R24, event time.** A write may carry a `time` and a search a half-open range
`[time_from, time_to)`. Only RFC 3339 strings with an explicit offset are accepted (a time without one
would make the engine guess a zone). The value is stored as integer microseconds since the epoch in UTC, so
two spellings of one instant compare equal, with no float rounding. Leap seconds, more than six fractional
digits and non-ASCII digits are refused. A record without a time never matches a range. Relative phrases
such as "last week" are the client's job.

**Result.** `tests/test_memory_rules.py` has 170 tests (counted with `pytest --collect-only`). The seeded
misinformation suite, the acceptance test for R22, runs through the library, HTTP and MCP
(`test_seeded_misinformation_suite_engine`, `_http`, `_mcp`): **0 inferred or injected records were returned
as `told` or `observed`**. The MCP tool descriptors moved to `DESCRIPTOR_VERSION = 2` because the tools
gained arguments; the new `DESCRIPTOR_DIGEST` is `e83d3e11848a7b878539868dcd8e525bbfb67ce2642753d37087e51400109e85`,
pinned by the golden test (R11).

**Not done.** R23 (supersede, never overwrite), R25 (activation as a prior), R26 (neighbour expansion) and
R27 (consolidation) are designs only. No LongMemEval run has been made, so nothing here says whether these
rules improve answers; R22 and R24 are guarantees about the record, not retrieval gains.

## R15: regex differential campaign, and three parser defects (`benchmarks/experiments/security/regex_campaign.py`, `regex-campaign-results.json`, `src/annex/query/safe_regex.py`, `tests/test_safe_regex.py`)

R8 replaced Python's backtracking `re` with a linear-time matcher (a lazy DFA) for `$regex` (`SafeRegex`), so a hostile
pattern cannot run for hours. A replacement must accept a language no larger than `re`'s and agree with it
on every text. Nothing had tested that against `re` directly.

**Campaign** (commits 344149a, 4168fae). Random patterns are built as syntax trees over the supported
subset and compared on 8 texts each, 60 characters long. Where `re` rejects a pattern, `SafeRegex` must
refuse; where `re` accepts it, `SafeRegex` may refuse only for a state, work or length limit; where it
accepts, its yes or no must equal `re.search(...) is not None`. One pattern in ten uses a construct outside
the subset (backreference, lookahead, `\b`, inline flag, `\A`, `\Z`), which must be refused. Each pattern
runs in a worker process because `re` can backtrack for minutes; after 2 seconds the comparison is skipped.

| | Seed 11 | Seed 12 | Total |
|---|---|---|---|
| Patterns | 20,000 | 20,000 | 40,000 |
| Pattern-text comparisons | 142,480 | 142,376 | 284,856 |
| **Mismatches** | **0** | **0** | **0** |
| Both engines refused | 119 | 153 | 272 |
| Outside the subset, refused | 1,992 | 1,986 | 3,978 |
| Outside the subset, accepted | 0 | 0 | 0 |
| Refused for a limit | 52 | 47 | 99 |
| `re` timed out (skipped) | 27 | 17 | 44 |

Source: `security/regex-campaign-results.json`. Slowest `SafeRegex` pattern: 3.19 ms (seed 11).

**What the campaign could not see: a review of the parser found three defects** (commit f3f2c75). A
generator that writes only ASCII counts cannot produce them.
1. `a{٣}` (an Arabic-Indic digit) was read as `a{3}`. `re` treats it as literal text, so the engines
   disagreed. The parser used `str.isdigit()`, which accepts digits of other scripts.
2. `a{²}` (superscript two) passed `isdigit()` and then failed in `int()`, so the filter compiler raised
   `ValueError`. Through the HTTP API that was a 500, not a 400.
3. Invalid and duplicate group names were accepted, where `re` rejects them.

**Fix.** Repeat counts are ASCII digits only, and every pattern is compiled by `re` first, so whatever `re`
rejects is refused with the same `QueryError` and the accepted language can never exceed `re`'s. Compiling
does not backtrack. 27 lines of tests were added to `tests/test_safe_regex.py` (the file now has 39 tests).

**Not shown.** The campaign covers the subset with counts up to 12 and depth up to 6, over a small
alphabet; 44 patterns were skipped because `re` itself timed out. Zero mismatches in 40,000 patterns is
the result for that generator, not a proof.

## R16: boolean filters answered from the index (`src/annex/query/index_plan.py`, `src/annex/query/filter.py`, `tests/test_index_plan.py`, `perf/engine-bench-boolean-before.json`, `-after.json`)

R13 left the `$or` filter at about 32 ms, because the payload index answered only an AND of equality or
range clauses. `$or` and `$not` fell back to the Python predicate on every version.

**Change** (commits edba680, e2f379c, 7e1d357). The compiled filter now also keeps a tree of its
`and` / `or` / `not` nodes over `eq`, `range` and opaque leaves. `index_set` evaluates the tree with set
operations on the index's answers and returns a candidate set with a flag saying whether it is exact:
- a leaf from the index is a superset of its matches, and exact when the field's values allow it;
- `and` is an intersection, `or` a union; each is exact when every child is;
- any clause the index cannot answer gives no information and leaves the predicate in charge.

**The key rule.** A complement is taken only of an exact set. The complement of a superset is a subset, so
complementing an inexact answer would silently drop records that match. Example: the index says "g = 1"
might be keys {1, 2, 3} while only {1, 2} truly match; `not (g = 1)` computed as everything minus {1, 2, 3}
would lose key 3, which does match. Test: `test_a_complement_of_inexact_sets_is_caught` replaces the rule
with a version that ignores exactness and requires the property test to fail, and it does
(`tests/test_index_plan.py`, 21 tests; the property test compares the index answer with the predicate on
random boolean trees).

**Result.** Median microseconds per query, 20,000 records, from `perf/engine-bench-boolean-before.json` and
`-after.json`:

| Case | Before | After | Change |
|---|---|---|---|
| flat, `$or` filter | 25,466 | 640 | 39.8x faster |
| hnsw, `$or` filter | 8,088 | 325 | 24.9x faster |

**Same answers.** 16 of the 18 digests are equal in the two files. The two that differ are the `$or`
cases, and they should: the digest covers the plan, and the plan reports how many candidates the index
left. Per commit f37db20, the hits (ids and score bits) were identical with and without the change for 300
boolean-filter queries; that comparison is not stored in a result file.

**Noise, stated.** The other 16 cases ran the same code in both files and still moved: for example flat
hybrid 1,878 to 3,034 and hnsw `g == 3` 176 to 288 microseconds (the slower run is up to about 1.6x the faster).
Single-block timings on this shared 4-core machine are not reliable at that size, so `engine_bench.py` now
interleaves the variants. The two `$or` changes, 25x and 40x, are far outside that noise; no smaller
difference in these files should be read as a result.

## R17: canonical scores, the same on every backend (`src/annex/kernel.py`, `src/annex/index/space.py`, `kernel/src/`, `tests/test_canonical_scores.py`, `perf/engine-bench-canonical-*.json`, `perf/kernel-bench-results.json`)

**Problem** (from R13). With the Rust kernel installed, the same query and vector gave different float32
score bits by code path and backend: 14 of 40 L2 scores and 31 of 40 cosine scores differed. A last-bit
difference can swap two near-tied results, so the answer depended on the machine's configuration.

**Design** (commits 4e59b42, e3fc066), the one the proof-scan prototype already used:
1. **One canonical score.** float64, summed in index order, no fused multiply-add. The same bits on every
   CPU, instruction set and thread count, with or without the native kernel.
2. **A fast pass that only picks candidates.** A SIMD pass (AVX-512, AVX2 or scalar, chosen at run time;
   NEON is compiled but not tested) estimates every distance in float32, in any summation order. Each
   estimate comes with a proven error bound (twice the textbook bound).
3. **Canonical distances on the candidates only.** Every vector whose estimate could still be in the top k,
   given the bound, is re-scored canonically. Ties are broken by key.

The fast pass can be wrong by up to its bound and nothing it computes is ever returned, so it cannot
change an answer. HNSW graph traversal now uses canonical distances too (needed so the graph, and so the
results, are the same on every backend).

**Result 1: digests.** In `perf/engine-bench-canonical-numpy.json` (NumPy backend) and
`engine-bench-canonical-native.json` (`annex-kernel` 0.2.0, AVX-512), **all 18 case digests are
identical** (ids, score bits, order, plan). The test file `tests/test_canonical_scores.py` (183 tests)
compares score bits with `float.hex()` across flat scans, index-answered filters, snapshots, scattered
gathers, HNSW walks, concurrent searches and PQ reranking.

**Result 2: the bound holds.** The test `test_the_fast_pass_never_exceeds_its_bound` measures the largest
`|fast - canonical| / bound` over 200 generated cases per metric (dimensions 1 to 257, seven adversarial families and plain random data). Observed maxima on the NumPy backend: **0.4473 (L2), 0.4832 (cosine), 0.4737 (dot)**. A ratio of 1
would be a violation; the bound used is twice the textbook one, so about 0.5 is where the textbook bound
itself would break. The test fails above 0.5.

**Result 3: time.** Median microseconds per query, flat and hnsw, 20,000 x 128, from the two canonical
files. For reference, the "R13 after" column is the same case from `perf/engine-bench-after.json`, a
different run on the same machine (noise about 15% or more, see R16).

| Case | NumPy | Native (AVX-512) | R13 after |
|---|---|---|---|
| flat, vector | 1,569 | 858 | 1,901 |
| flat, filter `g == 3` | 642 | 474 | 656 |
| flat, range `p < 2000` | 486 | 426 | 446 |
| flat, `$or` filter | 652 | 619 | 31,511 |
| flat, hybrid | 1,729 | 746 | 2,096 |
| flat, lexical | 162 | 161 | 164 |
| flat, `get` | 2.1 | 2.1 | 0.9 |
| flat, vector at an old snapshot | 2,730 | 556 | 1,928 |
| flat, vector, 50% deleted | 2,628 | 448 | 1,424 |
| hnsw, vector | 1,773 | 1,043 | 1,180 |
| hnsw, filter `g == 3` | 226 | 157 | 168 |
| hnsw, range `p < 2000` | 4,817 | 3,241 | 3,768 |
| hnsw, `$or` filter | 371 | 272 | 9,641 |
| hnsw, hybrid | 1,884 | 991 | 1,288 |
| hnsw, lexical | 75 | 108 | 67 |
| hnsw, `get` | 2.1 | 4.0 | 0.9 |
| hnsw, vector at an old snapshot | 2,488 | 1,228 | 1,511 |
| hnsw, vector, 50% deleted | 4,377 | 2,262 | 2,694 |

Reading it, with the costs:
- **With the native kernel**, hnsw plain vector search is 1,043 against 1,180 before (about the old level)
  and flat plain vector search is 858 against 1,901 (2.2x faster; 3.2 to 3.5x at an old snapshot or with
  half the records deleted).
- **In NumPy mode HNSW is slower than before**: 1,773 against 1,180 for plain vector search (1.5x), 2,488
  against 1,511 at an old snapshot (1.65x), 4,377 against 2,694 with half deleted (1.6x). Graph traversal
  now computes canonical distances, which NumPy computes with a cumulative sum (`canon[numpy]` below: 599 ns per row against 67 for Rust). This is the price of a
  graph, and so results, that are the same on every backend.
- NumPy flat search is not slower: 1,569 against 1,901 for plain vector search.
- The `$or` rows are R16, not R17. `get` and lexical rows are noise-sized.
- **Recommendation: install the native kernel in production.** It costs nothing in correctness (every
  digest equal) and makes HNSW as fast as it was and flat search about twice as fast.

**Kernel timings**, `perf/kernel-bench-results.json` (nanoseconds per vector, median of 7 interleaved
rounds, 4 vCPU x86-64 with AVX-512; `blas[old]` is what the engine ran before: `data @ query` for dot, a
difference and `einsum` for L2; `numpy` is the blocked `einsum` the engine now uses for the fast pass):

| Metric, n x d | scalar | AVX2 | AVX-512 | numpy | old |
|---|---|---|---|---|---|
| L2, 20,000 x 128 | 61.9 | 37.6 | 29.4 | 93.1 | 100.9 |
| dot, 20,000 x 128 | 52.7 | 23.6 | 22.5 | 28.6 | 6.6 |
| L2, 200,000 x 128 | 250.6 | 45.8 | 53.1 | 126.1 | 202.7 |
| dot, 200,000 x 128 | 164.5 | 43.6 | 53.1 | 51.4 | 9.7 |
| L2, 20,000 x 768 | 1,298 | 210.8 | 195.5 | 513.9 | 910.3 |
| dot, 20,000 x 768 | 786.6 | 126.6 | 148.8 | 217.7 | 41.9 |
| L2, 20,000 x 1536 | 2,107 | 353.3 | 476.5 | 996.1 | 1,714 |
| dot, 20,000 x 1536 | 1,564 | 337.5 | 413.5 | 384.4 | 64.7 |

Canonical re-scoring and the whole two-stage search (k = 10), same file:

| Metric, n x d | canonical gather, Rust | canonical gather, NumPy | two-stage, Rust | two-stage, NumPy |
|---|---|---|---|---|
| L2, 20,000 x 128 | 67.2 | 599.0 | 30.4 | 98.4 |
| dot, 20,000 x 128 | 60.6 | 542.0 | 31.2 | 38.6 |
| L2, 200,000 x 128 | 78.1 | 660.9 | 52.8 | 129.8 |
| dot, 200,000 x 128 | 81.2 | 595.3 | 62.3 | 61.4 |
| L2, 20,000 x 768 | 345.5 | 3,350 | 181.8 | 548.1 |
| dot, 20,000 x 768 | 312.2 | 2,816 | 141.7 | 221.0 |
| L2, 20,000 x 1536 | 661.8 | 6,515 | 490.8 | 962.8 |
| dot, 20,000 x 1536 | 608.3 | 5,739 | 421.6 | 397.4 |

The canonical gather is per gathered row (2,000 random rows); the two-stage search is per vector of the
whole scan. Three things to read off these tables: the SIMD fast pass is 1.6 to 6 times faster than scalar;
AVX-512 is not faster than AVX2 at large d on this machine (L2 at 1,536: 476.5 against 353.3); and on an
idle machine the old `data @ query` for dot is faster than every fast pass here (6.6 ns against 22.5 at
20,000 x 128). The next section explains why that did not decide the design.

**Correction to R13.** R13 reported NumPy's matrix-vector product through OpenBLAS at 7,881 us for
20,000 x 128 against 205-369 us with one or two threads, and a teaching text repeated it. That read
as "BLAS is slow". It is not. On an idle machine `rows @ query` ran at 6.58 ns per vector (`blas[old]`, dot,
20,000 x 128 in `kernel-bench-results.json`), about 130 us for the whole pass: faster than both the
`einsum` and the SIMD fast passes. The 7.9 ms figure was contention. OpenBLAS starts one thread per core on
every call, and when the cores are busy (other jobs were running that day) those threads oversubscribe
them and wait on each other. The engine now uses `einsum` for the fast pass: one thread, predictable
under load, and slower than BLAS on an idle machine. Whether a server should use BLAS pinned to one thread
instead is open. The R13 text above is kept, with a pointer here, so the history stays visible.

**Suite.** 1,295 tests are collected; 1272 passed and 23 skipped without the native kernel (counted
after the round; the run output is not stored in a file).

**Open.**
- The NEON kernel is compiled but untested: there is no aarch64 toolchain on this machine.
- PQ training and ADC traversal are not bit-reproducible. Scores are canonical after the rerank, but the
  candidate set may vary with the thread count.
- Cosine vectors are normalised at insert in float32 NumPy. That is the same on both backends, but it has
  not been shown to be independent of the CPU.
- AVX-512 is not faster than AVX2 at large d on this machine (above).
- Whether to use single-thread BLAS for the fast pass on servers.

## R18: TLC on the edge-sync specification, and what a new machine found (2026-12-02)

**TLC (T015).** `docs/framework/tla/EdgeSync.tla` was run with TLA+ tools v1.8.0 (jar SHA-256
`71c10e61...aae7`, equal to the digest GitHub publishes for that release asset), OpenJDK 25, four workers,
no network, bounds of two replicas, three events and two messages in flight. Every configuration gave the
result the Python checker predicted (`docs/framework/tla/tlc-results.txt`, each invariant checked alone):

| Config | Refinement | NoErasedPayload | Convergence |
|---|---|---|---|
| `no_tomb` | violated | violated | holds |
| `never` | holds | holds | holds |
| `stable` | violated | violated | violated |
| `stable_reject` | holds | holds | holds |

`stable_reject` is the largest space: 3,616,475 states generated, 908,502 distinct, exhaustive. Reading
the result: erased data returns without tombstones and with tombstones collected at stability; keeping
tombstones, or refusing states older than a collected tombstone, closes it, for every reachable state at
these bounds (not for all sizes). A config that lists all three invariants hides the later ones, because
TLC stops at the first invariant a state breaks: with all three listed, `no_tomb` showed only
`Refinement`. The first reading of the run, with `-continue`, reported 2,600 `Refinement` violations and
no `NoErasedPayload` ones; checking the invariant alone showed that was the ordering, not a gap.

**A compaction could delete the live segment (`src/annex/storage/lsm.py`).** Segment files were named
`seg-<count>-compact-<millisecond>.aseg`. Two compactions of the same segment count in one millisecond,
possible on a fast machine, wrote the file the first had listed, then freed the first list: the live
segment was deleted and the manifest named a missing file. It surfaced on a 16-core machine running
Python 3.14 as `test_automatic_flush_on_full_memtable`. Names now carry a random suffix, as the erase
path already did. `test_segments_written_in_the_same_millisecond_never_share_a_name` freezes the clock
and fails on the old code.

**Two crash tests depended on the environment.** `tests/test_erasure_crash.py` and
`tests/test_crash_sweep.py` print a count and then call `os._exit(0)`, which discards block-buffered
stdout, so they passed only where `PYTHONUNBUFFERED` was set. They now flush explicitly.

**Suite on the new machine.** 1,344 passed and 23 skipped with NumPy only; 1,367 passed with the Rust
kernel. The kernel's 21 `cargo test` tests pass. Not yet green on this toolchain: `make kernel` needs
`PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1` on Python 3.14 (PyO3 0.23.5 supports up to 3.13), and
`cargo clippy -D warnings` fails on a lint new in Rust 1.100 (`chunks_exact_to_as_chunks`,
`kernel/src/core.rs:168-169`).

## R19: LongMemEval retrieval, and what it says about neighbours (R26) (`benchmarks/experiments/longmemeval/lme.py`, `s-bge-small.json`, `s-r26-expansion.json`, `tests/test_longmemeval_harness.py`)

**Setup.** `longmemeval_s_cleaned.json` (277,383,467 bytes, SHA-256 `d6f21ea9...a442`), 500 questions, of which
the 30 abstention questions have no evidence and are skipped: 470 answerable. Each question's haystack
(about 50 sessions, 550 turns for the first) is written into a fresh scoped collection, one record per turn,
exact flat index, `BAAI/bge-small-en-v1.5` (384-d, normalised; the query side uses the model's retrieval
prefix) on CPU. The ranking covers every turn of the haystack, and is scored against the dataset's own
labels: sessions by `answer_session_ids`, turns by `has_answer`. No language model is involved, so this is
retrieval, not answer accuracy. The metrics (recall_any, recall_all, ndcg) follow the benchmark's
`eval_utils.py`, reimplemented because that file calls `np.asfarray`, which NumPy 2 removed; **they were checked
against that script** (`check_against_official.py`, official file SHA-256 `c98b8d10...2349`): 48,000
turn-level and 48,000 session-level random comparisons, 0 mismatches. The numbers still come from this
harness's choices (one turn per record, this embedder), so compare them with published ones with care. The unit (one turn per record) is this harness's choice. One data fact the check found: in 32 of the 470
questions (10 multi-session, 20 temporal-reasoning, 2 knowledge-update) `answer_session_ids` names an evidence
session in which no turn carries `has_answer`, so turn-level scores never ask for anything from it while
session-level scores do. Dataset and
embedding model were downloaded for this round; the file is not committed (size).

**Retrieval (470 questions).** One run, digests in `s-bge-small.json`:

| Variant | session any@1 | any@5 | any@10 | session all@10 | turn any@10 | turn all@10 | turn ndcg@10 |
|---|---|---|---|---|---|---|---|
| BM25 | 0.849 | 0.953 | 0.970 | 0.891 | 0.860 | 0.679 | 0.638 |
| dense | 0.885 | 0.985 | 0.985 | 0.966 | 0.917 | 0.736 | 0.647 |
| hybrid (RRF) | 0.896 | 0.987 | 0.994 | 0.962 | 0.928 | 0.753 | 0.677 |

Hybrid is best or tied on every column except session all@10 (dense 0.966, hybrid 0.962). The weak spots
are multi-session turn all@10 (hybrid 0.529: evidence in several sessions, the lowest of any type) and
single-session-preference turn any@10 (hybrid 0.867, BM25 only 0.433: the answer is a preference stated in
different words). Time: BM25 and hybrid took 44 and 49 seconds for the 470 questions; the dense run took
4,170 seconds, almost all of it embedding the turns of the haystacks (CPU, 16 threads).

**The time filter was vacuous (R24).** The variant "only memories dated no later than the question's day"
returned rankings identical to plain hybrid (same digest): in these files no haystack session is dated
after its question's calendar day. (A cut-off at the question's own timestamp is wrong here: 41 of 470
questions, nearly all temporal-reasoning, have an evidence session up to 23.4 hours after it, none on a later
day, 0 of 890 evidence sessions.) So this benchmark cannot show a gain from an event-time range unless the
range comes from the question's own words ("last week"), which the rule leaves to the client and which this
harness does not resolve. **R24's reported gain remains unmeasured here.** R22 (source class), R23 (versions)
and R25 (use history) need data this benchmark does not have, and are not measured by it.

**R26: neighbours do not help as an always-on default.** The expansion test takes the hybrid ranking and, at
an equal number of returned turns N, replaces the flat top-N by groups: each hit with the `forward` turns
after it and the `backward` turns before it in its session, groups in rank order, cut at N turns. A first
look at the first 30 questions (not committed) showed expansion ahead; **over all 470 it is not**:

| Shape (forward, back) | N = 10 recall_all | N = 10 ndcg | N = 20 recall_all | N = 20 ndcg | words returned at N = 10 |
|---|---|---|---|---|---|
| flat (0, 0) | 0.753 | 0.677 | 0.853 | 0.696 | 1,611 |
| (1, 0) | 0.704 | 0.587 | 0.838 | 0.614 | 1,831 |
| (1, 1) | 0.679 | 0.565 | 0.823 | 0.595 | 1,929 |
| (2, 0) | 0.668 | 0.553 | 0.808 | 0.581 | 1,646 |

Of the 16 expanded shape-and-budget cells (four budgets, four shapes), one beats flat on recall_all, by 0.002 ((1, 1) at N = 40): noise. The thirty-question sample is a reminder of how little 30 questions decide. By
question type the effect has a sign. Neighbours help **single-session** questions at small budgets
(single-session-assistant, N = 10: flat 0.946, forward 2 gives 1.000; single-session-user, N = 10: 0.938 to
0.953 with (1, 0); 56 and 64 questions) and hurt where the evidence is spread across sessions or time
(multi-session N = 10: 0.529 to 0.479 with (1, 0); temporal-reasoning 0.740 to 0.638; knowledge-update
0.861 to 0.833). A group spends budget on turns that are next to one match when the answer needs several
matches. **Decision:** R26 is not built as a default behaviour. If it comes back it is a per-query option,
or conditional on the query (expand only when one session dominates the candidates), and is judged by this
same comparison; that conditional form has not been tested. Limits of this test: it counts turns returned,
not tokens read by a model, and it scores retrieval of labelled evidence turns, so a neighbour that merely
helps a reader understand the evidence is not rewarded.

## R20: the two benchmark issues re-measured (`benchmarks/results-n20000-d128-2026-12-03.txt`)

Issues #1 (HNSW build 119 s) and #8 (PQ recall 0.461) quoted `python -m annex.bench --n 20000 --dim 128
--queries 200`. Re-run on 2026-12-03 (WSL2, 16 cores, Python 3.14.4, native kernel with AVX2; one run; not a
quiet machine; the original numbers came from a cloud VM):

| Index | recall@10 | p50 | build | memory |
|---|---|---|---|---|
| flat (exact) | 1.000 | 1.86 ms | 0.07 s | 10.4 MB |
| HNSW, ef = 32 | 0.977 | 0.46 ms | **77.6 s** (was 119.4 s) | 10.4 MB |
| HNSW, ef = 128 | 0.994 | 1.46 ms | | 10.4 MB |
| HNSW + PQ, originals kept, rerank, ef = 128 | **0.986** (was 0.461) | 8.0 ms | **301 s** | 10.9 MB |
| HNSW + PQ, codes only, ef = 128 | **0.636** | 9.2 ms | **1,046 s** | 0.6 MB |

What this changes. (1) The default PQ configuration no longer has the recall problem of issue #8: 0.986 with
the originals kept for the rerank. The memory-saving codes-only mode reaches 0.636, so the issue stays open
for that mode. (2) HNSW build time is 35% lower than the figure in issue #1 and still about 3.9 ms per insert;
issue #1 stays open. (3) New: PQ builds are 4 times (301 s) and 13 times (1,046 s) slower than the plain HNSW
build, which neither issue had measured; it is tracked as its own issue. Build times were not re-profiled, so
where the time goes is not established here.

## R21: where HNSW construction spends its time (`perf/profile_hnsw.py`, `perf/hnsw-build-profile-2026-12-03.txt`)

Issue #1 (build time) asked for a profile. `cProfile` over 3,000 inserts of random 128-d vectors (m = 16,
ef_construction = 200, native kernel installed; one run, 14.4 s with the profiler on):

| Where | Calls | Time |
|---|---|---|
| `_select_neighbors` (neighbour heuristic, cumulative) | 27,628 | 7.83 s (54%) |
| `_search_layer` (graph search while inserting, cumulative) | 3,177 | 5.99 s (42%) |
| `_dists_from` (distances from one node to a few others) | 1,159,401 (386 per insert) | 5.04 s cumulative |
| `canon_gather` in the **Rust kernel** | 1,636,904 (546 per insert) | **1.84 s (13%)** |

The kernel does its arithmetic in 13% of the build. The other 87% is Python: the loops of the two functions
above (their own time is 4.6 s), and the conversion of arrays on every one of 1.6 million tiny calls
(`ascontiguousarray`, `asarray`, `tolist`: 1.6 s). So the cost is the **granularity of the Python-to-Rust
boundary**, not the speed of the distance code. A graph operation (insert, search) that crosses the boundary
once, instead of hundreds of times, removes most of it. That is a conclusion about where the time goes; the size
of the gain is not measured here.

For scale, the committed comparison on SIFT (`benchmarks/baseline-sift-n20000.json`, 20,000 x 128, one thread, ef
= 32) has Annex at recall 0.987 and 1,182 queries/s with a 130 s build, hnswlib at 0.978 and 28,021 queries/s with
a 3.5 s build, and FAISS HNSW at 0.980 and 18,478 queries/s with a 3.9 s build.

## R22: the HNSW graph in Rust (`kernel/src/graph.rs`, `tests/test_native_graph.py`, `perf/native_graph_bench.py`, `perf/native-graph-n20000-d128-2026-12-03.txt`)

[ADR 0009](../../docs/adr/0009-native-hnsw-graph.md) moves HNSW `add`, `search`, `remove` and `purge` into the kernel,
one call each, after R21 showed 87% of the build was Python around 1.6 million tiny kernel calls. The determinism
contract is unchanged: the native graph uses the same canonical distance function, and **a graph built in Rust must
equal the Python graph neighbour list for neighbour list**.

**Equality, tested.** `tests/test_native_graph.py` (22 tests) builds both graphs from the same vectors and seed and
compares the entry point, the number of levels, every node's level and neighbour list on every level, the distance
count, and the results of 12 queries at three beam widths: for L2, cosine and dot product, on Gaussian, clustered,
duplicate-heavy and integer-grid data (the last two make distances tie, which exposes a wrong heap order or
tie-break at once). It repeats the comparison after 30 deletes, after purging 20 keys **and the entry point**, and
after re-adding existing keys; with an arbitrary predicate, with a boolean mask, with a mask shorter than the key
range, and in the ACORN mode; through a whole `Collection` with filters (`{"g": 2}`, `$or`) with the native graph on
and off; and under three reader threads against a writer. The tests were checked by breaking the port on purpose:
`>=` to `>` in the neighbour heuristic, a result tie broken towards the larger key, and the last instead of the
first inserted key becoming the entry point after a purge; each is caught by at least one test.

**Speed.** The data and settings of R20 (20,000 x 128 clustered, cosine, m = 16, ef_construction = 200, k = 10,
200 queries, one thread, native kernel with AVX2, one run on a 16-core machine):

| | Python graph (R20) | native graph | |
|---|---|---|---|
| build | 77.60 s | **9.48 s** | 8.2x |
| ef = 32: recall@10, queries/s, p50 | 0.977, 1,906, 0.46 ms | 0.977, **11,186**, **0.085 ms** | 5.9x |
| ef = 64 | 0.987, 1,236, 0.78 ms | 0.987, 8,218, 0.116 ms | 6.6x |
| ef = 128 | 0.994, 673, 1.46 ms | 0.994, 4,479, 0.209 ms | 6.7x |
| ef = 256 | 0.997, 339, 2.89 ms | 0.997, 2,345, 0.415 ms | 6.9x |

Recall is identical to three decimals at every beam width, as it must be for the same graph. **This is not yet a
like-for-like comparison with hnswlib and FAISS**: their numbers (`benchmarks/baseline-sift-n20000.json`: 3.5 s and
3.9 s build, 28,021 and 18,478 queries/s at recall 0.98) are on SIFT with L2, this run is on clustered data with
cosine, and the machines differ. The same-data comparison needs those libraries installed and is the next
measurement. Not done in this step, by decision: the GIL is held while a search calls back into Python (a mask-based
search releases it), a SIMD construction distance (ADR 0009, point 5), bitset filters inside the traversal, and
product-quantised spaces, which keep the Python graph.

## R23: Annex's HNSW against hnswlib and FAISS on the same data, and the crossover with the exact scan (`perf/compare_hnsw_libs.py`, `perf/compare-hnsw-libs-2026-12-03.txt`, `perf/crossover.py`, `perf/crossover-2026-12-03.txt`)

R22 said the comparison with the C++ libraries was the next measurement. Same process, same clustered data
(20,000 x 128, cosine), m = 16, ef_construction = 200, k = 10, 500 queries, one thread, one query per call through
each library's Python binding, three passes and the median pass reported; hnswlib 0.8.0 (built from source),
faiss-cpu 1.16.0 (`IndexHNSWFlat`, inner product on normalised vectors), Python 3.12, one run on one machine:

| At about 0.97 recall (ef = 32) | recall@10 | queries/s | p50 | build |
|---|---|---|---|---|
| hnswlib | 0.967 | 27,867 | 0.033 ms | 2.22 s |
| FAISS HNSW | 0.966 | 25,834 | 0.036 ms | 3.25 s |
| **Annex, native graph** | 0.970 | **11,873** | 0.080 ms | **9.83 s** |
| Annex, Python graph | 0.970 | 3,164 | 0.303 ms | 47.1 s |

At about 0.98 (ef = 64): hnswlib 0.982 and 20,733 queries/s, FAISS 0.987 and 15,588, Annex native 0.984 and 7,642.
Across all five beam widths Annex's recall is equal to or slightly above theirs at the same ef.

**Reading it.** Against hnswlib, Annex's native graph answers 2.3x slower (2.7x at ef = 64) and builds 4.4x slower;
against FAISS, 2.2x slower to query and 3.0x slower to build. The target set in
[issue #42](https://github.com/nikhlgoel/annex/issues/42) was a build within 3x of hnswlib's and queries at a third of
its speed: **the query target is met (0.43x at ef = 32, 0.37x at ef = 64); the build target is not (4.4x).** What is
left is not measured here; the likely contributors are the canonical float64 distance (sequential, not SIMD: the
fixed-lane float32 distance of ADR 0009, point 5, is the lever) and one Python-to-Rust call per inserted vector.
Caveats: one run; hnswlib is compiled for this CPU; this is clustered cosine data and not SIFT; every library is
called one query at a time from Python, which costs each of them a few microseconds.

**The crossover moved; the planner mostly did not need to.** Where does the exact scan stop beating the graph at
the index level (`crossover-2026-12-03.txt`, p50, ef = 64)? With the native graph the scan wins only up to about 1,000
vectors (0.069 ms against 0.080 ms), ties near 1,500, and at 8,000 the graph is 3.4x faster (0.117 ms against 0.401 ms),
at 16,000 6.7x. With the Python graph the crossover was above 4,000.

*Correction, same day.* The first version of this paragraph said the planner keeps choosing the exact scan until about
14,900 vectors. **That was wrong**: the figure came from the cost model of the website demo (`site/demo.js`), a
simplified, older port of the planner, and not from the engine. Measured end to end (`planner_probe.py`,
`planner-probe-2026-12-03.txt`: `Collection.search` with the strategy forced to the exact scan, forced to the graph,
and left to the planner, at 1,000 to 16,000 vectors and with no filter and filters keeping 50%, 10% and 1%), the real
planner picks the faster strategy, or one within 15% of it, in **17 of 20 cases**. The three misses are small: a 50%
filter at 1,000 and 2,000 vectors (the graph is 1.4x and 1.9x faster; the planner's small-collection rule forces the
scan), and no filter at 4,000 vectors (the scan is 1.2x faster: 0.135 ms against 0.162 ms). Every miss is on a query
that takes under 2 ms. The planner's constants were left unchanged on this evidence: the gain is small and a change
could break the cases it gets right. The demo's planner is the part that is out of date (it lacks the cost of testing
a filter), and its page now says it is simplified.

## R24: one canonical gather per batch of neighbour distances (T056; `perf/batched-gather-ab-2026-12-03.txt`, `perf/compare-hnsw-libs-batched-2026-12-03.txt`, `perf/crossover-batched-2026-12-03.txt`, `perf/planner-probe-batched-2026-12-03.txt`, `perf/distances-per-insert-2026-12-03.txt`)

R22's port evaluated neighbour distances one row at a time; the Python graph evaluates a whole batch in one call.
`canon_gather` interleaves eight rows, which hides the latency of each row's chain of dependent float64 additions, and
gives the same bits as one row at a time, so the graph is unchanged (the 22 differential tests of
`tests/test_native_graph.py` pass, and recall is identical in every run below). The native graph now uses it for the
descent, both beam searches, the neighbour heuristic and the pruning.

**Old kernel against new, alternating, three rounds** (`batched-gather-ab-2026-12-03.txt`: the wheel built from
`9c1225b` against the one from `dbe8515`, `native_graph_bench.py`, 20,000 x 128, cosine, m = 16, ef_construction = 200;
medians of three): build 9.52 s to 8.24 s (-13%); at ef = 32, 11,753 to 16,185 queries/s (+38%) and p50 0.082 to
0.059 ms; at ef = 64, 7,692 to 10,363 (+35%). Every round, new beat old. This A/B is the evidence for the change.

**The three-way comparison again** (`compare-hnsw-libs-batched-2026-12-03.txt`, the setup of R23): at ef = 32
Annex 16,150 queries/s and an 8.35 s build, hnswlib 37,752 and 2.11 s, FAISS 20,939 and 3.38 s. Against hnswlib that is
2.3x slower to query (2.5x at ef = 64) and **4.0x slower to build** (R23: 4.4x); against FAISS 1.3x slower to query and
2.5x slower to build. **Read it with the drift in mind**: hnswlib's own ef = 32 figure went from 27,867 to 37,752
between the two comparison runs with unchanged code, and FAISS's went down (25,834 to 20,939), so absolute figures
and cross-run ratios of query speed carry about 35% of machine noise; the query ratio to hnswlib (0.43x) came out
the same in both runs, and the A/B above, not this table, is what shows the gain. The build target of issue #42, within
3x of hnswlib, is **still not met** (4.0x); the query target (a third of its speed) is met.

**Why the build is still slow** (`distances-per-insert-2026-12-03.txt`): an insert evaluates 5,627 distances, and the
build takes 72 ns per distance, so it is bound by the arithmetic of the canonical float64 distance (sequential, not
SIMD; the loads are strided across eight rows) and not by the call overhead or the graph logic. Two levers remain,
neither done: a canonical gather in AVX2 that transposes 8 x 8 blocks in registers (the same bits, fewer instructions),
and a fixed-lane float32 construction distance (ADR 0009, point 5), which changes every graph once and needs its own
decision.

**The crossover with the exact scan moved again** (`crossover-batched-2026-12-03.txt`, p50, ef = 64): the scan wins at
500 vectors (0.039 ms against 0.047 ms), they tie at 1,000 (0.066 against 0.064), and the graph is 1.6x faster at 2,000,
2.6x at 4,000, 4.8x at 8,000 and 9.2x at 16,000. **The planner, re-measured end to end** (`planner-probe-batched-2026-12-03.txt`),
is right in **18 of 20** cases (R23: 17): the two misses are the 50% filter at 1,000 and 2,000 vectors (the graph is 1.4x and
2.1x faster; the small-collection rule forces the scan), and the miss at 4,000 vectors with no filter is gone. The planner's constants stay as
they are.

## R25: the canonical gather in AVX2 (T057; `perf/avx2-gather-ab-2026-12-04.txt`, `perf/gather-micro-2026-12-04.txt`, `perf/prefetch-ab-2026-12-04.txt`, `perf/graph-digest-2026-12-04.txt`, `perf/compare-hnsw-libs-avx2-2026-12-04.txt`)

R24 left the build bound by the canonical float64 distance (5,627 evaluations per insert at 72 ns). `canon_lanes` now
has an AVX2 form (`kernel/src/core.rs`, `avx2::canon_groups`). Each row is read four floats at a time with a converting
load, which widens to float64 without a shuffle; four rows are transposed as a 4 x 4 block of doubles, so that one vector
holds the same coordinate of four rows; that vector is added into a vector of four running sums, one lane per row. Each
lane is still its own sequential chain of widen, subtract (L2), multiply, add, each rounded as IEEE double, with no fused
multiply-add, so every lane holds the bits the scalar chain holds. `canon_gather` runs 16 rows (two groups of eight) per
call where it can, because more independent chains of additions in flight hide more of the add latency; a short last
group runs as a full group whose spare lanes are dropped (a lone row's chain is latency bound). The scalar form is kept
as the reference and the fallback, and `ANNEX_KERNEL_ISA=scalar` selects it.

**Bit identity.** Unit tests compare the AVX2 sums with the scalar function bit for bit for one, two and four groups at
every dimension 0 to 70 and five larger ones, and at extreme values (infinities, NaN, subnormals, products near
overflow); `canon_gather` is checked at every batch size at dimension 128. Five deliberate mistakes (a wrong transpose
half, a skipped tail coordinate, a fused multiply-add, the second group reading the first group's keys, the second half of
a group reading the first half's rows) each fail them. At the engine level a graph built with
`ANNEX_KERNEL_ISA=scalar` and one built with AVX2 have the same digest (`perf/graph_digest.py`,
`perf/graph-digest-2026-12-04.txt`: 3,000 x 128, `m` = 16) and the same count of distance evaluations, and the 22
differential tests and the kernel tests pass under both.

**Measured, the kernel of T056 against this one, alternating, three rounds** (medians; 20,000 x 128): build 8.37 s to
5.98 s (-29%); time per distance (build time over distance count) 74 ns to 53 ns; at ef = 64, 9,344 to 12,154 queries/s
(+30%); at ef = 32, 15,702 to 18,366 (+17%, with the widest spread: the new rounds were 21,979, 18,366 and 17,763);
recall identical. **How it got there** (`gather-micro-2026-12-04.txt`, one canonical distance in isolation, ns, 4,096
random rows): the scalar kernel 45.0; AVX2 with an 8 x 8 float32 transpose 35.3 (a first version, not kept); widening in
the load and transposing doubles 28.1; two groups per call 23.8; four groups 25.6 (so two). The float32 transpose of the
first version was worth less than its instruction count promised, because widening a transposed vector needs shuffles of
its own.

**A rejected experiment** (`prefetch-ab-2026-12-04.txt`): a first reading of the small gain of that first version was
that the loads wait for cache misses (the rows a neighbour list names are scattered through a 10.2 MB matrix, eight
cache lines each), so the rows of the next group were prefetched. It did not help: build 6.96 s without and 7.48 s
with, queries equal, 62 ns against 66 ns per distance. The matrix fits in the 20 MiB L3 and the out-of-order core
appears to hide those loads, so the hypothesis is not supported and the prefetch is not in the code.

**Against hnswlib and FAISS again** (`compare-hnsw-libs-avx2-2026-12-04.txt`, two runs one after the other, the setup of
R23; ratios within each run, hnswlib the reference): the build is **2.84x** slower than hnswlib's in both runs (6.14 s
against 2.16 s, 6.27 s against 2.21 s), **which meets the target of issue #42 (within 3x), narrowly**; queries at about
0.97 recall are 1.8x and 1.9x slower (1.95x and 1.97x at ef = 64), within the target of a third of its speed. Against
FAISS `IndexHNSWFlat`: 1.2x and 1.3x slower to query, 2.1x and 1.9x to build. Annex's recall is equal or slightly higher
at every beam width. The Python graph in the same runs: 3,255 and 3,156 queries per second, 47.5 s and 48.1 s to build.
The native graph is therefore about 6x faster than the Python graph to query and 7.7x to build in the same process
(Python 3.12 here; the Python 3.14 harness of R22 gives a Python graph that builds in 77.6 s).

**Re-measured on the same kernel.** `native_graph_bench.py` (`native-graph-n20000-d128-avx2-2026-12-04.txt`): ef = 32
recall 0.977 at 19,724 queries/s (p50 0.045 ms), ef = 256 recall 0.997 at 3,833, build 5.99 s. The crossover with the
exact scan (`crossover-avx2-2026-12-04.txt`) is now about 500 vectors (a tie), the graph is 1.3x faster at 1,000, 3.6x at
4,000, 5.7x at 8,000 and 11.4x at 16,000; the planner (`planner-probe-avx2-2026-12-04.txt`) is right in the same 18 of 20
cases as before, with the same two misses (a 50% filter at 1,000 and 2,000 vectors), and its constants stay.

**What is left.** The distance is now 53 ns of the build's time per distance, of which the isolated distance accounts for
about 24 to 37 ns by batch size; the rest is the graph code around it (heaps, the visited set, the neighbour heuristic),
which is the next thing to profile. The fixed-lane float32 construction distance (ADR 0009 decision (b)) would change
every graph once and is still deferred; with the build inside the target it is no longer needed for that.

## R26: where the graph build spends its time (T058; `perf/graph-profile-2026-12-04.txt`, `perf/variable-groups-ab-2026-12-04.txt`, `perf/fma-broadcast-rejected-2026-12-04.txt`)

R25 ended with "profile the graph code". No sampling profiler is installed here (no perf, no valgrind), so the graph has
cycle counters (rdtsc) that are compiled only with `--features prof`, and an ignored test, `graph::tests::profile`, that
builds the 20,000 x 128 benchmark graph and prints the breakdown (`perf/export_profile_data.py` writes its input). The
counters cost time (6.4 s profiled against 5.6 s), so the figures are proportions.

**Where a build goes.** Gathers (the canonical distances) are **57%** of it: the beam search's 25%, neighbour selection's
29%, pruning's 2%, the descent's 0.6%. Neighbour selection (the heuristic that keeps a candidate only if it is nearer to
the node than to every neighbour already kept) is the biggest single piece: 5.8 million checks of about 10.6 distances
each, **61 million of the 113 million distances of a build (54%)**, against 45 million (40%) for the beam search. The other
43% is not distance work: in the beam search the neighbour list and the unvisited filter take 15%, the heap updates after
a gather 9%, popping the next candidate 3%. A query (ef = 32 and 64) spends 44% to 47% of its time in gathers.

**Three explanations I tested and what happened.**
1. *"A gather is bound by the latency of its chain of additions, so small batches waste a pass."* Not supported. A
   gather costs 585 to 690 ticks for 1 to 8 rows but then about 500 more for each further group of eight (1,130 for 16 rows,
   1,630 for 24, 2,190 for 32): it is throughput bound, about 70 ticks per row once the batch is full, which is the speed of the
   isolated kernel. The change this suggested, one interleaved pass over as many groups as the batch needs (up to four)
   instead of 16-row passes and single groups, does help a little because it removes padded passes: **build 4% to 7%
   faster, queries 3% to 8%** in two alternating runs (`variable-groups-ab-2026-12-04.txt`). It is in the code.
2. *"Neighbour selection can stop at the first neighbour that rejects the candidate."* Measured before building it: 56.6%
   of the checks keep the candidate (all neighbours must be examined), and of the 43.4% that reject, nine in ten are
   rejected by one of the first eight kept, at a batch size of 10.6 on average, so by my estimate an early exit could skip
   about 7% of those distances. Not worth the complexity, and not done.
3. *"The gather is limited by its instruction count."* I used the exactness of the f32 product in f64 to fuse the inner
   product's multiply and add (the same bits, tested), and widened the query to f64 once per call. The build did not get
   faster and the isolated distance did not either (`fma-broadcast-rejected-2026-12-04.txt`), so it is not in the code; what
   limits the gather is something else, not found yet.

**What is left, in order of the evidence.** The beam search's own work (the neighbour-list lookup and unvisited filter at
15%, which follows two dependent pointers per expansion, `links[level][key]` and the list's buffer) is the largest piece that
is not distance arithmetic; a layout with the lists in one array, or prefetching the next candidate's list, would test that.
Neighbour selection's 54% of the distances is a property of the heuristic, which the Python graph defines and the native
graph must reproduce; a different selection rule would be a decision of its own, with its own recall measurements.

## R27: the neighbour-list lookup of the beam search (T059; `perf/fresh-filter-ab-2026-12-04.txt`, `perf/graph-profile-after-filter-2026-12-04.txt`)

R26 left the beam search's "neighbour list and unvisited filter" as the largest piece that is not distance arithmetic
(15% of a build, 587 ticks per expansion) and guessed that it was the two dependent pointers of the link storage
(`links[level][key]`, then the list's buffer). **That guess was wrong.** Timing the lookup alone (the header and the first
line of the list) gave about 130 ticks per expansion with the section's own 28 removed, 3% of a build: the lists are
cache-resident, and a flat link layout would have saved at most that. What the rest of the section does is a filter over
up to 32 neighbours, `iter().filter(|n| visit[n] != gen).collect()`, which (a) branches on whether a neighbour was
already seen, which depends on the data and is hard to predict (11.4 of them are new on average; I did not count how many
it scans), and (b) allocates and frees a vector per expansion. That this is the cost is an inference from the result
below, not a measurement of branch misses (no hardware counters here).

**The change** (`search_layer`): the unvisited neighbours are written into a buffer that lives for the whole search, with
`fresh[len] = n; len += (visit[n] != gen)` (no branch, no allocation), and are marked in a second pass as before. The
result is the same list in the same order (a neighbour listed twice would still count twice), so the graph is unchanged:
digest equal to the scalar build's, 22 differential tests passing. **Measured, alternating, three rounds** (medians,
20,000 x 128): build 6.27 s to 5.65 s (-7%, -15% and -9% in the three rounds), 55 ns to 50 ns per distance, ef = 64 queries
+12%, +12% and +21%, ef = 32 queries +9% (median 19,434 to 21,177). Profiled, the section went from 816 and 800 ticks to
470 (19.5% of the build to 12.3%).

**What this says about the rest.** The beam search is still the largest part of a build (58%), and the gather share has
risen to 64% of a profiled build only because the rest shrank. What is left outside gathers is the heap updates after a
gather (9.5%, 385 ticks for about 11 new neighbours) and popping (4%, much of it the profiler's own 28 ticks). A lookup
layout change is not supported by the evidence; the next candidates are the same kind of thing as this one, small
allocations and unpredictable branches in the code around the gather (`select_neighbors` builds and sorts vectors per
call, `add` clones lists), each to be measured before it is changed.

## R28: PyO3 0.23 to 0.30 (T060; `perf/pyo3-30-ab-2026-12-04.txt`)

The kernel's extension layer moved from PyO3 0.23 and rust-numpy 0.23 to 0.30 (0.30.1 and 0.30.0). The reasons: three
Dependabot advisories against PyO3 below 0.29 (none of the affected APIs, `PyList` and `PyTuple` iterators,
`PyString::from_object` and `PyCFunction::new_closure`, is used here, so none was reachable), and that 0.23 does not
support Python 3.14, which the kernel needed an environment variable to build on. **The one source change** is the
rename of `Python::allow_threads` to `Python::detach` (ten call sites in `kernel/src/lib.rs`); clippy and the 32 unit tests
pass. **Verified**: wheels build for Python 3.14 (without the variable) and 3.12; the differential tests and the kernel
tests pass under the default instruction set and `ANNEX_KERNEL_ISA=scalar`; the full Python suite passes; the graph
digest is the one of every earlier kernel (`6701736d210593ba6d9c9399`). **Speed is unchanged**, which matters because
every call crosses the layer: alternating the T059 kernel and this one, three rounds, the build is 5.98, 6.00, 5.80 s
against 5.73, 5.76, 6.02 s, ef = 64 queries 12,598 / 12,948 / 12,733 against 13,501 / 12,699 / 13,246, and a call of 8
rows costs 0.71 to 0.73 us in both. (A first set of rounds right after WSL restarted was discarded as noise; the machine
was cold and the same kernel took up to 16 s.)

## R29: prefetching the next candidate's neighbour list (T061; `perf/prefetch-list-ab-2026-12-04.txt`)

R27 measured the fetch of a candidate's neighbour list (the `Vec` header, then its buffer) at about 130 ticks per
expansion, 3.6% of a build, and said that a layout change would not pay but that hiding the fetch might. The expansion
already does about a thousand ticks of gather work before the next candidate is popped, so the list of the candidate
that is nearest now (the heap's top, which is often the one popped next) is fetched during it: its header is read and the
first line of its buffer prefetched, before the gather. It is a hint and changes no value: the graph digest is the same.
**Measured, alternating, three rounds** (medians, 20,000 x 128): build 5.62 s to 5.43 s (-3%, -3% and -5% in the three rounds), 50 to 48
ns per distance. The gain is about the size of the cost it hides, which is the consistency check. **No query claim is made**:
the rounds disagree on query speed (ef = 64: +6%, -3%, -1%) and the baseline's own ef = 32 figure moved between 15,630
and 23,358. An earlier prefetch (T057 work, the rows of the next gather group) did nothing; this one works because
what it hides was measured first. **What is left outside the gathers** is each at most a few percent: the heap updates
after a gather (9.5% of a profiled build), the scan of the neighbour list (about 300 ticks per expansion), and the
per-call floor of a small gather (about 550 ticks for up to eight rows, 2.3 million of the 5.8 million neighbour-selection
gathers), whose cause is not found. I tried no further change to these without a measurement that points at one.

## R30: the planner's small misses (T062; `perf/planner-grid-2026-12-04.jsonl`, `perf/planner-grid-holdout-2026-12-04.jsonl`, `perf/planner-fit-2026-12-04.txt`, `perf/planner-probe-r30-2026-12-04.txt`)

R23 found that the planner picks the faster strategy in 17 of 20 probed cases and left its constants alone for lack of
evidence. R24 and R25 kept the same two misses (a 50% filter at 1,000 and 2,000 vectors, where the scan was forced and the
graph was 1.4x to 2.2x faster). With the planner's own estimates, the question needed more data than 20 points, so
`perf/planner_grid.py` measures a grid: for 6 sizes (500 to 16,000) and 7 filters (none, then 50%, 25%, 10%, 5%, 2%, 1%) the
p50 of a search with the strategy forced to the scan and to the graph, with what the planner estimated. A second,
**holdout** grid (`--holdout`: 5 other sizes, 7 other filters including a 0.5% compound one, a different draw of the data)
was measured and never searched. `perf/planner_fit.py` replays the planner on the recorded estimates, scores a decision by
`log(chosen / best)`, and does a coordinate descent on the training grid.

**What the grid says** (the training file, 42 points). With the constants of the Python-graph days the planner was wrong
in 4 of 42 (summed log-slowdown 1.90) and on the holdout in 6 of 35 (3.39). Every miss was a non-selective query on a
small collection: the rule "below 2,000 vectors always scan" and a graph cost too high for the native graph. At 2,000
vectors with a 50% filter the scan costs 0.99 ms and the graph 0.41 ms; at 16,000 the scan costs 6.3 ms and the graph
0.53 ms. Selective filters (10% and below) are won by the scan at every size, by up to 26x at 1%, and the planner already
chose that. **Refitted** (all constants free, or only the ones the grid can speak to) the planner is wrong in 1 of 42 and
1 of 35 (log-slowdown 0.22 and 0.23): the holdout improved as much as the training grid, so this is not overfitting to 42
points. **Shipped** (the smallest change that gets there): `small_collection_threshold` 2,000 to 500 (a floor, below which
the scan is exact and the cost model agrees anyway) and `graph_factor` 1.4 to 0.5. `graph_factor` scales the cost of both
graph walks, so the choice between the two walks (`traverse` against `acorn`) is as it was; I did not retune
`traverse_discount` or the `acorn` constants, because the grid's graph timings were taken with whichever walk the planner
chose then and cannot say which walk is faster. **End to end** (`planner_probe.py`, the real engine): 20 of 20 right, from
18 of 20. Three tests are new (a 50% filter on 1,000 and 2,000 vectors uses the graph, selective filters scan at every
measured size, an unfiltered query scans only below the floor); the first fails on the old constants. The full suite
passes.

**Not claimed.** The data are one machine, one dimension (128), one data family (clustered), one `ef` (64) and filters on
one integer field; the fit is a replay of recorded decisions, so a shift in the engine's own selectivity estimates would
move it. The remaining miss, a 50% or 40% filter at 500 to 750 vectors, picks the scan and loses by 1.2x to 1.3x on a query
that takes 0.4 ms. The demo planner on the website (`site/demo.js`) is a separate, simplified model and was not changed.

## R31: filtered search against hnswlib and FAISS, and the first thing it found (T063; `perf/compare_filtered.py`, `perf/compare-filtered-2026-12-04.txt`, `perf/broad-range-filter-2026-12-04.txt`)

`perf/compare_filtered.py` runs the same clustered 20,000 x 128 data through hnswlib (the filter as a Python callable per
candidate), FAISS HNSW (an `IDSelectorBatch` of the allowed ids) and Annex (`Collection.search` with a metadata filter, which also does
visibility and returns ids; its planner picks the strategy), at 50%, 10% and 1% selectivity, against the exact filtered answer
(`docs/COMPARISON.md` has the table). **What it found about Annex**: at a 50% filter Annex was the slowest by a wide margin
(0.59 ms at recall 0.984, against 0.107 ms for hnswlib and 0.068 ms for FAISS at about the same recall) although its
unfiltered search is within 1.5x to 1.7x of them. A profile of that query: the graph search called back into the Python
predicate 293 times a search, and the planner's selectivity estimate evaluated the filter on a sample of 126 versions on every
search. The broad range (more than 30% of the versions, `RANGE_NARROW_FRACTION`) is deliberately not turned into a candidate set,
because building the set costs as much as the query, so both costs fall on the predicate.

**The change** (`Collection._estimate_selectivity`): a filter that is exactly one numeric range now takes its selectivity from the
payload index's sorted list, an exact count by bisect, instead of a sample. It removes the 126 predicate calls a search and the
estimate's error (0.3716 against a true 0.4 in the test, which fails on the old code). **Measured**, alternating old and new,
three rounds (`broad-range-filter-2026-12-04.txt`): the 50% filter 0.558 to 0.437 ms (-22%), 40% 0.637 to 0.495 ms (-22%),
`g >= 30` 0.475 to 0.337 ms (-29%).

**What is left, not done**: the 293 predicate calls a search remain. Annex at a 50% filter (about 0.44 ms now) is still roughly 4x slower than
hnswlib (0.107 ms) and 7x than FAISS (0.068 ms) at about equal recall. Removing the callbacks means giving the native graph a boolean mask for a broad range, which needs the
payload index's sorted list as an array kept current under writes (a rebuild after each write would turn the gain into a cliff for
a write-heavy collection), a design question of its own.

## R32: the broad-range mask (T064, issue #44; `perf/broad-range-mask-ab-2026-12-04.txt`, `perf/compare-filtered-mask-2026-12-04.txt`)

R31 left a broad numeric range filter 4x to 7x slower than the libraries because the native graph called a Python predicate for every
node it visited (293 times a search). A filter that is exactly one numeric range (`Filter.pure_index`) is already known to the payload
index: the keys it keeps are a slice of the sorted list. So the keys of that slice are now put into a boolean array, AND'ed with the
keys visible at the snapshot, and handed to the native graph as `allow.mask` (the path an unfiltered search already takes), so that the
search makes no call into Python. The slice's keys come from an array kept beside the sorted list: built on the second broad-range query
about a field (`Collection.RANGE_MASK_AFTER`; it is O(n) in Python, so the first query is left to the predicate), then kept current by
every write with `np.insert` / `np.delete`. Masks are cached for one state of the visibility arrays, which any write replaces, and built
under the collection lock so that a write cannot move the list under the slice. The predicate stays: `Collection.BROAD_RANGE_MASK = False`
selects it, and it is what the tests compare against.

**Correctness**: 14 tests (`tests/test_broad_range_mask.py`) compare the mask with the predicate on every key at four snapshots over
a collection with updates, deletes, booleans, floats, strings and missing fields, for eight filters and for 60 random ranges and
boundaries; compare whole search results (ids and scores) with and without the mask on the graph path; and check that a write, a move out
of the range and a delete are seen by the next query and that the key array stays in step with the sorted list. They assert that the mask
path ran, so that they do not compare the predicate with itself (my first version did, and passed for that reason). Two deliberate
mistakes, the mask ignoring visibility and a write not updating the key array, each fail them. The full suite passes (1,421 tests). The cache of masks is bounded (`Collection.RANGE_MASK_CACHE`, 16 per state of the data): a first version kept every mask, and a caller who varied the bounds grew memory by a mask per query (72 masks after 79 queries in the test that now fails without the bound).

**Measured**, alternating old and new, five rounds, medians (`broad_range_filter.py`, 20,000 x 128): the 50% filter 0.659 to 0.246 ms
(-63%), 40% 0.670 to 0.249 ms (-63%), 70% 0.454 to 0.235 ms (-48%). The first two rounds were disturbed (both variants spiked) and are kept in
the median. In the comparison harness Annex at a 50% filter went from 0.436 and 0.454 ms to **0.205 and 0.192 ms**, at recall 0.984: inside a
run that is 1.68x and 1.63x of hnswlib's time at `ef` = 64 (0.122 and 0.118 ms; the target of issue #44 was within 2x) and 2.6x and
2.1x of FAISS's (0.079 and 0.090 ms). It was 0.59 ms before T063.

**What it costs a write-heavy collection** (`broad_range_writes.py`, one upsert that changes a document's metadata, then Q searches, three
rounds, medians): a write takes about 0% to 20% longer once the array exists (391 to 470 us with no searches; 476 to 536 us, 535 to 573 us
within the noise), and it only exists for a field a broad-range query has asked about twice. The whole cycle is cheaper from one search per write
(1,089 to 989 us), and much cheaper with more (1,828 to 1,076 us at two, 3,429 to 1,941 us at five, 13,107 to 5,256 us at twenty). A
workload that alternates one write with one search sees no cliff. Not measured: collections far larger than 20,000 versions, where `np.insert`
copies the whole array on each write (about 8 MB, about a millisecond, at a million versions).

## R33: BLAS threads against the single-threaded fast pass (T038; `perf/fastpass-blas-2026-12-04.txt`, `perf/fastpass_blas.py`)

R17 corrected R13: NumPy's matrix-vector product through OpenBLAS was not slow, a 7.9 ms reading was contention, and left open whether a
server should run the fast pass of an exact search through BLAS pinned to one thread instead of `einsum` or the kernel. Measured now, one
product over all rows, p50 in microseconds, four sizes, OpenBLAS with 1 and with 16 threads, the machine idle and with 16 busy processes.

**The single-threaded methods are close, and BLAS pinned to one thread is the best of them by a little.** Idle, 1 thread, 20,000 x 128:
einsum 375, BLAS 273, kernel 339; 100,000 x 128: 3,609, 2,943, 2,933; 20,000 x 768: 3,768, 2,860, 3,252; 200,000 x 128: 6,308, 5,046, 5,491.
BLAS at one thread is 18% to 27% faster than `einsum` (the engine's fallback without the kernel) and level with the kernel, and under 16 busy
processes the ordering holds (200,000 x 128: 7,186, 6,588, 6,625).

**BLAS with its default threads is the problem the correction described, and it is not only a loaded-machine problem.** At 20,000 x 128 with 16
threads and an idle machine the median is 56 us (a real gain from the threads) but the 95th percentile is 3,498 us and the maximum 5,865 us, 60x
and 100x the median; the kernel's p95 there is 477 us. At 100,000 x 128 BLAS with 16 threads is slower than one thread (3,438 against 2,943 us at the
median, 9,455 at p95), at 20,000 x 768 it is 5,668 against 2,860. **Under 16 busy processes the 20,000 x 128 median becomes 3,173 us**, against the
kernel's 295 and einsum's 655 in the same run. So an exact search that depends on multi-threaded BLAS has the median of an idle machine and the latency of
a loaded one, which is the property a server cannot accept.

**Decision: no change.** The engine uses the kernel where it is installed and `einsum` otherwise, both single-threaded, and neither blocks on other
processes. Switching the fallback to BLAS pinned to one thread would gain 18% to 27% only on a machine without the kernel, and pinning needs
either `threadpoolctl` (a new dependency) or an environment variable set before NumPy is imported, which a library cannot do. Where the product-quantised
index trains (k-means uses BLAS `gemm`) and a deployment shares the machine, set `OPENBLAS_NUM_THREADS=1`. Not measured: other BLAS builds (MKL,
Accelerate) and other CPUs.

## R34: where the gap to hnswlib and FAISS stands, and a construction distance that was measured and not adopted (T065; `perf/compare-hnsw-libs-2026-12-09.txt`, `perf/fixed-lane-f32-micro-2026-12-09.txt`)

**The three-way comparison once more** (the setup of R23, one run). Inside this run, queries per second at equal beam width (Annex native graph / FAISS
`IndexHNSWFlat` / hnswlib): ef 16: 45,654 / 36,497 / 65,898; ef 32: 31,090 / 23,681 / 43,727; ef 64: 19,398 / 15,103 / 27,852; ef 128: 10,925 / 8,918 / 15,151;
ef 256: 5,819 / 4,628 / 8,044. Annex is 1.22x to 1.31x FAISS's speed at every beam width and 0.68x to 0.72x of hnswlib's (so hnswlib is 1.41x to 1.45x faster at ef 32 and 64). Recall at ef 16 and 32 is higher than FAISS's (0.936 and 0.970
against 0.908 and 0.966) and 0.001 to 0.003 lower from ef 64 up (0.984, 0.992, 0.997 against 0.987, 0.993, 0.998). The build is 5.10 s against 2.95 s (FAISS, 1.73x) and 2.02 s (hnswlib, 2.52x). So on queries Annex is ahead of
FAISS and behind hnswlib; on the build it is behind both. The ratio to FAISS, 1.22x to 1.31x across five beam widths in one run, is steadier than the absolute
figures, which drift (hnswlib's ef 32 figure was 37,751 on 2026-12-04). One run, one machine; the earlier runs (R23 to R32) are the ones the picture rests on.

**Where one query goes.** An unfiltered ef 32 query through `NativeHNSWIndex.search` takes 25.6 us; the Rust call alone takes 25.0 us. The wrapper (array conversion, the mask lookup, building the result list) costs about
1 us (`ascontiguousarray` 0.12 us, the result list 0.6 us). The Python layer is not where the remaining distance to hnswlib is.

**A fixed-lane float32 construction distance** (ADR 0009, point 5, the one lever R24 left open). The question: the build is 57% canonical gathers (R26); a distance with a defined summation order in 32
float32 lanes (four AVX2 accumulators, no FMA, a fixed fold) is cheaper per row than the canonical float64 chain and just as machine-independent. I measured it before changing any graph code (`fixed-lane-f32-micro`):
the AVX2 form equals its scalar definition bit for bit, and it takes 15.5 to 18.4 ns per distance against 24.4 to 41.2 ns for the canonical gather, **1.6x to 2.2x faster, not the 4x to 5x the instruction count suggests**. Rows of a 10 MB
matrix are read at random, and a row is eight cache lines: what is left is memory, not arithmetic. Taking 1.9x on 57% of a build saves about 27% of it, 5.1 s to about 3.7 s, still 1.25x FAISS's build, and it would
change every graph (the Python reference graph, which the native graph must equal neighbour list for neighbour list, would need the same distance, and every stored digest and test of the graph changes). **Not adopted.** The
prototype stays in `kernel/src/core.rs` as an ignored test (`micro_f32`) so that the measurement can be repeated.

**What would move the build.** Not the arithmetic, which is now close to the memory bound, but fewer rows read per insert or less memory latency per row: a layout with each node's vector next to its links (hnswlib's layout; Annex keeps the
matrix separate for the database's sake), or a deterministic batch-parallel build (insertions of a batch searched against the frozen graph on several threads and committed in a fixed order, so the graph depends on the batch size and
not on the thread count). The second is an Annex-shaped idea and a decision of its own: it changes the graph.

## R35: certified search (T066; `perf/certified-search-2026-12-09.txt`, `tests/test_certified_search.py`)

The first capability built for what ANNEX is meant to be (`docs/DIRECTION.md`), not for a benchmark. `search(vector, k=10, certify=True)` answers exactly and
attaches a certificate: the claim (the exact k nearest by the canonical score of this scope, at this snapshot, for this filter and query), the scope as a digest of
`(document id, birth sequence)` of every visible row, what was read, how many rows the proof ruled out, and the bound constants and threshold it rests on. The
engine already had the proof inside `kernel.exact_topk` (a fast pass and a rigorous error bound that give a candidate set provably holding the true top-k); this
records it instead of discarding it.

`Collection.verify(certificate, vector)` does not use the search path. It rebuilds the scope from the version table, recomputes the returned distances from their
definition in plain Python (a sequential float64 chain; they must match the certificate bit for bit), recomputes every other row a second way (numpy float64) and
fails if any row outside the answer is nearer than the k-th hit by more than rounding allows. Ties within rounding are reported, not failed.

**Tests (11, all new).** Verification passes for L2, cosine and dot, with a filter, and at an old snapshot after later deletes and writes; a swapped, dropped, bit-edited,
re-scoped or wrong-query certificate is rejected; ties are reported; text queries and product-quantised collections are refused. The test that matters most: with the
engine's candidate selection deliberately broken (the nearer half of the candidates dropped, `monkeypatch` of `kernel._candidates`) the engine returns a wrong answer and
its own certificate fails verification. Full suite: 1,443 passed.

**Cost** (20,000 x 128, cosine, k = 10, one run): 7.8 ms per certified query against 9.0 ms for the plain exact search (which carried a trivial filter here; the honest
reading is that the certificate costs nothing measurable). The proof ruled out 99.95% of the rows without a canonical distance. Verifying one certificate takes 67 ms
because it recomputes every row; that is the price of a check that shares nothing with the engine. A certificate is about 1.2 KB of JSON.

**Limits, stated.** One query's dense stage only; hybrid (text) queries are refused. Exact (float32) vectors only. The verifier is the engine's own library, so it is not
yet a check by a different implementation or on a different machine (the prototype's Rust verifier is). What it does not claim: that the certificate is signed or that
the stored vectors are the ones the application meant to store.

## R36: moving to ANNEX: facades and importers (T067; `perf/compat-against-real-libs-2026-12-09.txt`, `tests/test_compat_and_migrate.py`, `docs/MIGRATION.md`)

The second capability built for the direction in `docs/DIRECTION.md`: someone using hnswlib or FAISS can change one import (`from annex.compat import hnswlib`,
`from annex.compat import faiss`) or load their data once (`annex import`, `annex.migrate`) and keep their application. Underneath is a real ANNEX collection.

**Against the real libraries** (hnswlib 0.8.0 and FAISS 1.16.0 on the same 400 vectors, run in a separate environment because the libraries are not dependencies): the
hnswlib facade returns the same labels as hnswlib for the same query (`uint64` arrays, `float32` distances, largest difference 3.8e-6, squared L2); the FAISS flat facade returns the same ids and dtypes (`int64`, `float32`, largest
difference 1.9e-6). Importing a FAISS index file and an hnswlib index file gives collections whose answers equal the source's (the hnswlib check uses a wide beam on the source, because its default
beam is approximate). **What this is not**: a claim about speed (the facades go through the collection API and are slower than the C++ libraries on a bare index) or about every call of either library;
unsupported calls raise `NotImplementedError` and are listed in each module's docstring.

**Tests** (10 new, 1 skipped where the libraries are absent): shapes, dtypes and distance conventions for l2, inner product and cosine against brute force; labels and ids, deletion, a label filter, capacity errors and resize; padding with -1 and inf; save and load; the importers' reports (duplicate and empty ids are skipped and
named, a field starting with an underscore is renamed and noted instead of becoming a reserved field); the field names of Chroma, Qdrant and pgvector exports. Full suite: 1,453 passed, 1 skipped.

## R37: hunting the new surface (T068; `tests/test_hunt_new_surface.py`, `benchmarks/experiments/hunt/`)

The first hunt phase (`docs/PHASES.md`) on what R35 and R36 added, with patterns the code was not written with: odd inputs, then a property check on fresh random data, then a model of the database in a plain dict.

**Found and fixed (25 failing tests on the old code, all pass now):**
1. **The verifier accepted a certificate that repeated the nearest hit** ("the 3 nearest are the nearest, three times"): the count matched, each distance was right and no row was nearer than the k-th. A soundness hole in the one component whose job is to say no. Hit ids must now be distinct.
2. **The verifier raised on a malformed certificate** (missing field, wrong type) instead of answering. A certificate is untrusted input; any such defect now gives `ok: false` and a reason.
3. **A certificate could name a snapshot that does not exist yet** and verify. Now refused.
4. **`save_index` and `write_index` deleted the target directory** if it existed (`save_index("/home/me/data")` removed it). Both now refuse a directory that is not their own earlier save.
5. **hnswlib facade**: negative, fractional, boolean and out-of-range labels were converted silently (1.5 became 1, which collides with 1); now `ValueError`. Re-adding a deleted label counted it twice. `load_index` accepted an index saved for another space or dimension and returned wrong distances. A selective `filter` searched a wider list and filtered it, so a 0.3% filter found none of its answers; it now evaluates the predicate on the live labels and restricts the search to them.
6. **Importers**: one NaN row, bad id or oversized metadata rejected the whole batch of 2,000 it sat in; a null id was stored as the string "None"; an empty source gave an obscure error; a non-object metadata raised `AttributeError`; a bad JSONL line aborted the import without saying which; importing into an existing collection of another metric succeeded silently and made every answer wrong. Each row is now checked alone, skipped and named in the report; the metric must match.

**Looked for and not found.** 750 random trials of certified search against brute force (random metric, size 1 to 400, dimension 1 to 40, duplicates, wild scales, random deletes and updates, filters, an old snapshot certificate after later writes) and the facades against brute force on 20 fresh shapes each, five seeds: 0 problems. A model-based run of 60 random histories of up to 120 operations (upsert, batch, delete, transaction, erase, snapshot, vacuum, close and reopen, flat and HNSW, three metrics) against a plain dict, checking contents, metadata, text, exact search, snapshots and certificates after every reopen: 0 problems (the model first reported "lost rows" in snapshots after an erase; that is the engine's rule R13, erasure outranks repeatability, and the model was wrong, not the engine). Patterns used: adversarial inputs, property-based, model-based, round trip. Not yet used on this surface: mutation of the new tests, concurrent writers, crash injection in the importers.

## R38: security pass on the importers, the verifier and the dimension limit, and a data sweep (T069; `tests/test_hostile_inputs.py`, `benchmarks/experiments/hunt/hostile_probes.py`)

Phase S, then phase D, of `docs/PHASES.md`, on the surface R35 and R36 opened: files an importer reads, certificates a verifier is handed, and what a caller can ask the engine to allocate.

**Found and fixed (7 tests failed on the old code, all pass now):**
1. **A deeply nested JSON line (200,000 `[`) raised `RecursionError` out of `import_jsonl`**, aborting the whole import. It is now skipped and named.
2. **Invalid UTF-8 and binary junk** in a JSONL file raised or were mishandled; a **50 MB line** was read whole. Lines are read as bytes with a cap (16 MB; a longer line is dropped without being kept), decoded strictly per line, and every defect is reported with its line number.
3. **NumPy input**: a 1-D array was silently taken as one vector, a 3-D array gave an engine error, a `.npz` without `vectors` a bare `KeyError`, an array of strings a conversion error. All are now a `ValueError` that says what is wrong.
4. **Vectors of another size than an existing collection's** failed deep inside a batch; now one clear error before anything is written.
5. **A certificate whose filter is nested to the stack limit raised `RecursionError` from `verify`.** The verifier's rule is that nothing in an untrusted certificate may raise; this was the one case left.
6. **The library accepted any dimension** (`create_collection("c", 10**8)` asked for 381 GiB and failed with `MemoryError`; the HTTP API already capped it at 16,384). `CollectionConfig` now refuses more than 65,536.

**Probed and sound.** A catastrophic regex in a certificate's filter returns at once (the linear-time matcher, R15); a certificate with 10^6 hits, a `k` of 10^400, a dimension of 10^9, a negative snapshot or a `nan` distance is rejected quickly; collection names with `..` or NUL are refused; ids with path segments or NUL are skipped; a NumPy file holding Python objects is refused (`allow_pickle=False`); six threads adding to and querying the hnswlib facade at once gave no error and the right count (600 of 600). Not tested here: concurrent writers on the importers (they take the collection's own lock), and a crash in the middle of an import (the batches are atomic, each of 2,000 rows).

**Data sweep (phase D).** The full suite passes (1,489, 1 skipped). Twelve new seeds of the property checks (100 trials each: random metric, size, dimension, duplicates, scales, deletes, filters, snapshots; certified search and both facades against brute force) found 0 problems, and six new seeds of the model-based run (72 histories with reopen) found 0. Every seed is new, so no result depends on one lucky dataset.

## R39: a verifier that shares nothing with the engine, and a certificate that commits to the data (T070; `tools/verify_certificate.py`, `tests/test_standalone_verifier.py`, `perf/certified-search-with-vector-digest-2026-12-09.txt`)

R35 named a limit: the verifier was the engine's own library. `tools/verify_certificate.py` removes it. It is one file that imports only `hashlib`,
`json`, `struct` and `sys`, takes a bundle (`Collection.export_proof_bundle(certificate, query)`: the certificate, the query and every row of the scope as plain JSON) and
recomputes the canonical distance of **every** row with a sequential loop over Python floats, which are IEEE doubles; the check is then exact, with no tolerance. A third party can read it in a few minutes and run it on a machine that has never seen
ANNEX (`python3 tools/verify_certificate.py bundle.json`; the tests run it with `python -I` so it cannot find ANNEX by accident).

**A gap this exposed, closed.** The first version of the test altered one row's vector inside the bundle, and the standalone verifier accepted it: the scope digest named ids and birth
sequences, not values, so a row that stayed farther than the k-th hit could be changed freely. The certificate now carries `scope.vectors_sha256`, a digest of every stored float32 of the scope in a fixed order, and both verifiers recompute it. A bundle whose vectors were altered no longer verifies.

**Tests (6 new, over three metrics):** the standalone verifier accepts what the engine certified; it imports only the standard library (checked from its syntax tree); it rejects a swapped, dropped, repeated, bit-edited, withheld-row, altered-vector and wrong-query bundle; it fails cleanly on garbage.

**Cost.** Binding the data into the certificate costs a gather and a hash of the scope: certified search went from 7.8 ms (R35) to 16.1 ms per query at 20,000 x 128 (1.9x the plain exact search's 8.4 ms), and verifying from 67 to 90 ms. The proof still rules out 99.95% of the rows. That is the price of a certificate that cannot be re-pointed at other data; a cached per-row hash would remove most of it and is not done.

**Still open.** The certificate is not signed (it proves a claim about data, not who made the claim); the bundle holds the whole scope, so it is for audits, not for every query; hybrid results are not certified.

## R40: certified search over HTTP, and hostile bodies against it (T071; `tests/test_http_certify.py`)

The capability is for any language, not only Python: `POST /v1/collections/{name}/search` takes `"certify": true` and returns `certificate`; `POST /v1/collections/{name}/verify` takes
`{certificate, vector}` and returns the verifier's report (`ok` and every check). Scoped callers (authority mode) are refused with a 400 for now: a certificate names the whole scope it was computed over, and a principal's view
of a scope needs its own design.

**Hunt on the new endpoints** (phase H, patterns: adversarial inputs and type confusion). Fourteen hostile values (null, empty and nested containers, a 5,000-character string, -1, 10^30, 1e308, a boolean, a NUL byte) were put into
each of eight search fields and both verify fields, and into nine fields of the certificate itself: no 5xx anywhere. **One defect found:** the certificate's `canonical` field (the name of the scoring definition) could be changed to any text and the
certificate still verified, in both verifiers. A claim about which definition the distances follow now has to be the one the verifier implements. A mutation test over every claim-carrying field ("junk" in each) now requires the verifier to
reject it; the fields that only describe how the answer was found (`work`, `bound`, `method`, `kernel`) are deliberately not required to matter.

**A regression caught by the full suite, not by the new tests:** scoped searches return a result type without a `certificate`; the first version of the response code read it directly and 28 server tests failed until it used `getattr`. Full suite: 1,511 passed, 1 skipped.

## R41: hunting the older code, and two Raft safety bugs (T072; `tests/test_raft_commit_bound.py`, `benchmarks/experiments/hunt/`)

Phase H on what was built before this round, with patterns the earlier tests did not use.

**The HTTP API, from its own schema.** `api_fuzz.py` reads the OpenAPI document and, for every route and every body field, sends 10 hostile values (null, empty and nested containers, a 3,000-character string, `../`,
NUL, 2^63, 1e308, booleans, `{"$or": []}`, a catastrophic regex, ...), and hostile path parameters (`..`, `%2e%2e`, NUL, 5,000 characters, `%`). 3,015 requests open, then 15,075 in authority mode as five different principals
(alice, mallory, curator, root, peer): **no 5xx and no request over 5 s.**

**The storage files, byte by byte** (`storage_damage.py`). Every file of a small collection was truncated at every byte and, separately, had every byte flipped, then reopened: 5,438 damaged copies of a log-only store and 5,744 with a flushed segment.
Every one either was refused with a clean ANNEX error (3,484 and 4,781) or served a state the database really passed through (a prefix of the acknowledged writes); **none served a state it never had.**

**Raft, with a random schedule explorer** (`raft_explore.py`): 3 or 5 nodes, message loss up to 30%, duplicated and reordered messages, random partitions and heals, proposals sent to any node, and the safety properties of the paper checked every millisecond of virtual time
(one leader per term; a committed entry never changes; a leader elected after a commit holds it; same index and term means same command; applied sequences are prefixes of each other). It found **two real bugs in `annex.cluster.raft`**:

1. **A follower committed up to the end of its own log**, `min(leader_commit, last_index)`, instead of up to the last entry of the message it was answering. A follower whose log ends in a stale tail (entries of an older term the leader never had) therefore marked them committed and applied them to its
   state machine: a replica running a command the cluster never decided. Found by reading the divergence of seed 364 back to its cause; the deterministic test (a follower with `[a, b, STALE]` answering a message that carries only `b`) fails on the old code (commit 3, applied `STALE`) and passes now.
2. **A follower reported the length of its log as its match index**, so the leader counted the stale tail as replicated and could commit an entry on a quorum that did not hold it (seed 364 again: one replica applied 43 and skipped 41). The reply now reports what the message proved, and a late reply can no longer move a follower's match backwards.
   A third, smaller flaw sat behind them: the apply loop advanced past an index whose entry was missing; it now stays.

**Verified two ways.** After the fixes 3,000 random schedules (23,692 committed entries) found 0 violations. Putting each bug back and rerunning 500 schedules: the explorer catches bug 2 (1 violation) but not bug 1, which needs a specific stale-tail pattern and is caught only by the deterministic test, so both tests stay. (The explorer's first invariant for leader completeness was wrong, flagging deposed leaders of older terms; corrected to compare with the term in which the entry was committed.)

Full suite: 1,514 passed, 1 skipped.

## R42: the cluster peer and the principals file as hostile input (T073; `tests/test_raft_hostile_peer.py`, `tests/test_principals_file.py`)

Phase S on what a cluster key holder, and the file that grants authority, can do. The wire codec (`cluster/wire.py`) already refuses malformed JSON; this pass asked what a peer can do with *well-formed* messages that lie.

**Raft (11 tests failed on the old code, all pass now).** An authenticated peer could:
1. **Corrupt a replica's log**: an entry with a gap in its index, entries out of order, or terms that go down was appended as sent, so the log no longer matched its own indexes and `entry_at` read the wrong entry afterwards.
2. **Take over from outside the membership**: a node that is not a member (or was removed) sent `AppendEntries` in term 9, was accepted as leader, and its entry was appended and committed; it also received a vote.
3. **Speak for another node**: a message from `g` claiming to be leader `l`, or a reply from `g` in `f`'s name ("f holds entry 1"), was believed, so one peer could forge the quorum.
4. **Roll a state machine back**: an `InstallSnapshot` older than what the replica had committed was installed and restored (the state went back to "as of 2" while the log said 3).
A message is now dropped before it touches any state unless its sender is a member and is the node it names, its entries continue the log one index at a time with non-decreasing terms no later than the message's own, and a snapshot is installed only if it is newer than the commit point. The schedule explorer (R41) over 1,500 seeds after the change: 0 violations; membership changes still pass their tests.
**Left open, stated:** all replicas share one `cluster` credential, so a holder of it can still impersonate any member's name; binding each node to its own key is a design change. What a holder can no longer do is corrupt a log, forge a quorum for another node, roll back state, or lead from outside the membership.

**The principals file (3 tests).** JSON lets a key repeat and keeps the last: `"admin": false, ..., "admin": true` showed a reviewer the first and loaded the second (and `"id": "a", "id": "root"` loaded `root`). A repeated key anywhere in the file is now a `ConfigError`. A file nested 100,000 deep raised `RecursionError` out of the loader; it is a `ConfigError` now. Already sound and checked: upper-case digests and duplicate digests are refused, unknown keys are errors, NaN limits are refused, trailing garbage and a BOM are errors, comparison of keys is constant-time.

## R43: hunting the filters, the text index and the planner: nothing found (T074; `benchmarks/experiments/hunt/filter_differential.py`, `bm25_differential.py`, `planner_properties.py`)

Phase H on the query layer, with three differential and property patterns. A clean result is evidence only with its patterns, so they are listed.

1. **Filters, differential** (`filter_differential.py`): random metadata (ints, floats equal to ints, booleans, None, strings, lists, nested objects, missing fields) and random filter trees (`$and`, `$or`, `$not`, eight comparison operators, `$in`, `$nin`, `$contains`, `$exists`, `$between`, short equality, three levels deep), with inserts, deletes and updates between rounds, on flat and HNSW collections. Each filter is answered through the search (payload index, planner, certified exact scan) and compared with its compiled predicate run directly on the raw metadata. 6 seeds, 60 collections each: **13,000 random filters, 0 disagreements.**
2. **BM25, differential** (`bm25_differential.py`): the incremental index (adds, removes, re-adds, per-group statistics, `k1` and `b` varied) against a naive recomputation of every score from the stored texts, over a vocabulary with Unicode, apostrophes, digits, case and empty strings, with group predicates and allow-lists; and the incremental statistics (document count, total and per-group lengths, empty postings) against recomputation. 5 seeds of 300 indexes (and 1 of 200): **1,700 indexes, 0 problems.** The tokenizer on a 10 MB single token, 2 million words, a million combining marks, NULs and lone surrogates, 100,000 distinct tokens and NFKC expansions: every case under 0.4 s.
3. **Planner, properties** (`planner_properties.py`): on random HNSW collections (30 to 2,500 rows, deletes and updates, filters of several selectivities, `ef` varied), whichever strategy the planner picked, an answer has no duplicates, holds only live rows that pass the filter, and has k rows whenever k rows qualify. 480 queries over `exact_scan`, `ann_graph` and filtered `traverse`: **0 duplicates, 0 non-qualifying rows, 0 short answers.**

Not covered: the ACORN two-hop mode and hybrid fusion under adversarial weights; both are next in the cycle.

## R44: certified search for scoped callers (T075; `tests/test_scoped_certificates.py`)

A caller under an authority can now ask for `certify=True`, over HTTP too, and verify a certificate with `/verify`. This was refused before (R35): a certificate names the scope it was computed over, and for a tenant that must be only what the tenant may read, and verifying must not become a way to look at anyone else's rows.

How it holds:

1. The search runs with the caller's read clause ANDed into the filter (as it always did), so the certificate's scope digest, row count and vector digest are over the caller's rows only. Nothing in a certificate counts or names another scope: `scope.rows` is the caller's own 80 rows of a 120-row collection in the test; the work figures follow from that.
2. Verification is **confined**: `verify_certificate(..., confine=clause)` rebuilds the scope as (the certificate's filter) AND (the verifying caller's current read clause). So a certificate over more than the verifier may read fails its scope digest, whatever filter it names; a filter stripped from a certificate does not widen what is looked at; a tenant cannot use `/verify` or the proof bundle to see rows of another scope (the bundle for a foreign caller holds only that caller's rows). The administrator is not confined.
3. Revocation falls out of it: narrowing a principal's read scopes makes older certificates that included those rows fail for that principal.
4. `prior_weight > 0` with `certify` is refused (400 over HTTP): the reranked answer is deliberately not the exact similarity top-k, so there is nothing to certify.

Tests (22): the certificate's hits equal the answer and a float64 brute force over the visible rows; a foreign principal's verify is `ok: false` and its report names no document of another scope that the certificate did not already carry; the bundle holds only the caller's rows and the standalone verifier (separate process, `-I`) accepts it; a certificate over everything fails for tenants; a stripped filter is still confined; the administrator verifies a tenant's certificate; narrowing read access invalidates it; other tenants writing afterwards (a nearer row in a shared scope) does not; tampering is reported, never raised; hostile certificates over HTTP never give a 5xx. **Fails on the old behaviour:** with the confinement fence disabled (a mutation run) 6 of the 22 fail (foreign verify, bundle isolation, over-wide certificate, stripped filter, narrowed access, HTTP foreign verify). Full suite: 1550 passed, 1 skipped.

Known and stated, not fixed:
- Ids in a certificate are the stored ones, `scope`, U+001F, `id` (the digests and the standalone bundle use them). A caller knows both parts.
- `snapshot` is the collection's global sequence number, so a caller learns roughly how many writes the whole collection has had; hits already show `version`, which is the same counter. Hiding it would need per-scope sequence numbers.
- Certificates are not signed; hybrid (text) results are not certified.

## R45: a document's lexical score depended on the write history (T076; `tests/test_lexical_history.py`, `benchmarks/experiments/hunt/lexical_history.py`, `perf/lexical_stats_ab.txt`)

**Found while preparing certified hybrid results.** A certificate must say "this answer is a function of the rows in the scope"; for the text stage it was not. The BM25 index kept the postings of superseded and deleted versions until `vacuum`, and its `N`, `avgdl` and `df` (collection-wide and per scope) counted them. Results excluded the dead rows, but they were scored with statistics that included them. The R43 hunt compared the incremental index with a recomputation over *its own* documents, so it could not see this; the pattern that finds it compares the engine with a fresh build of the same live documents.

Probe (`lexical_history.py`): the same three live documents, built fresh, and built after five superseded versions, two deletions and a document that came and went. Query "alpha beta": `d0` scored 1.450833 fresh and **2.437940** with history, `d1` 0.390192 and 0.167237 (the index held 9 documents, the collection 3). After `vacuum` the history build gave 1.450833 again; and the index is rebuilt from live rows when a database is opened, so scores also changed across a restart. A tenant's scores (scoped statistics) had the same dependence on its own and on nobody else's history: no cross-tenant leak (R20 holds), but the same repeatability failure.

Fix: `BM25Index.uncount(key)`, called where a version dies (supersede, delete, transaction delete): the version stays in the postings (an older snapshot may read it) but leaves `N`, `avgdl` and `df`, collection-wide and per group. A reader at an older snapshot passes `universe`, the keys visible at that snapshot, and gets the statistics of exactly that set (an O(versions) scan, only for non-current snapshots). `remove` (vacuum, erase) is unchanged in effect.

Tests (45): fresh, history, vacuumed and reopened give identical lexical and hybrid results (exact float equality); scoped statistics are history-independent; a snapshot read after later deletes, updates and inserts equals a fresh database holding exactly what the snapshot could see; and 40 random add/uncount/remove sequences agree with a recomputation over the counted documents, with and without a `universe`, and the two paths agree exactly when nothing is uncounted. **Fails on the old behaviour:** with `uncount` made a no-op, 32 of the 45 fail (the four engine tests and 28 of the 40 random sequences). Cost: alternating A/B, 20,000 documents with 20% updated, 3-word queries: old 8.7 to 10.4 ms, new 9.9 to 10.1 ms per query, no measurable difference (`perf/lexical_stats_ab.txt`). Full suite: 1595 passed, 1 skipped.

Consequence for the roadmap: with lexical scores a pure function of the visible documents, a certificate for the text stage can be stated and checked; that is the next step.

## R46: certified hybrid and text search (T077; `src/annex/certify_hybrid.py`, `tests/test_certified_hybrid.py`, `perf/certified_hybrid.txt`)

`search(vector, text=..., certify=True)`, text alone, and the same for scoped callers and over HTTP, now return a certificate (`claim: "exact_hybrid"`). It says: the answer is the reciprocal-rank fusion of the exact top-F dense hits and the exact top-F BM25 hits of this scope, at this snapshot. Three parts:

1. **dense**: an ordinary `exact_top_k` certificate with `k = F`, F being the fetch depth (`oversample`), checked as before;
2. **lexical**: the BM25 top-F, with the *corpus* its statistics come from (every visible document with text the caller may read, whatever the filter) named by a digest of `(id, birth)` and of the texts, and the *candidates* (corpus rows that pass the filter) by a digest of `(id, birth)`. The verifier recomputes every candidate's score from its text with `annex-bm25-v1` (and tokenizer `annex-tok-v1`, defined in the module and re-implemented in `tools/verify_certificate.py`), and fails if a candidate left out scores above the last hit. Scores compare to a relative 1e-12 (`math.log` may differ by an ulp between C libraries); ties within it are reported;
3. **fusion**: the answer is recomputed from the two certified lists by the stated rule, exactly (including the cases where one stage is empty: dense scores alone, or lexical scores alone).

A certified hybrid query answers with an exact dense stage whatever the index would have done; the answer equals the uncertified one on a flat collection (tested for all three metrics). A scoped caller's certificate records the corpus filter (their read clause), so the corpus, the candidates and every export are confined to what the verifier may read, as in R44; a foreign caller's verify fails and its bundle is empty.

Tests (64 in the new file): hybrid, text-only, filtered, deep-fetch, weighted and empty-lexical claims verify, in the library and in the stdlib-only verifier (separate process); 11 kinds of tampering (final order, a lexical score, a dropped or swapped lexical hit, the corpus and text digests, the candidate count, `rrf_k`, weights, the query text, the dense order) fail both verifiers; altering a bundle's text, dropping a row or editing a vector fails the standalone one; a pinned snapshot keeps verifying after later writes and a vacuum, and a claim made about an older snapshot (statistics of exactly what it could see) verifies; 12 seeds of 15 random queries (random filters, weights, `rrf_k`, depth, 1 to 150 documents with updates) all verify; the verifier catches an engine whose fusion is off by one or whose lexical stage drops its best hit (monkeypatched); hostile certificates never raise and never verify, over HTTP too.

**Zero trust, both directions.** (a) With the R45 defect put back (`uncount` a no-op), all 12 random hybrid tests fail: the verifier would have caught that defect the day it was written. (b) The hostile-input tests found two holes, both fixed with a test that fails on the old code: `verify` raised the engine's own `QueryError` for a certificate whose `filter` is garbage (now a failed check), and a bad `rrf_k` (negative: division by zero; NaN, infinity, a string, a boolean) crashed `search` itself, so it is now validated (`QueryError`), and ZeroDivisionError and other arithmetic errors during verification are failed checks.

Cost (`perf/certified_hybrid.txt`; 20,000 documents, 64 dimensions, cosine, 40-word texts, 3-word queries, ratios within one run, three alternating rounds): a certified hybrid query takes 61 to 77 ms against 12 to 16 ms for the plain one (**4.5x to 5.3x**): the exact dense stage, plus building the corpus and candidate digests and hashing the texts on every query. In-library verification 0.70 s, the standalone verifier 1.26 s over a 33 MB bundle; the certificate is 3.2 kB. Not optimised: caching per-row hashes (the same item as for dense certificates) would take most of the certify cost away.

Stated limits:
- the tokenizer is defined by Python's `re` and `str.lower`: for text outside ASCII, verify with the same Python minor version;
- BM25 parameters and the tokenizer are fixed (`k1 = 1.2`, `b = 0.75`, default analyzer); a collection that changes them must say so in a new definition label;
- certificates are not signed; `prior_weight > 0` and ANN dense stages are not certified (a certified query runs the exact dense stage instead).

## R47: signed certificates and self-contained bundles: limits L1 and L2 broken (T078; `src/annex/ed25519.py`, `src/annex/signing.py`, `tests/test_signed_and_bundled.py`, `perf/signing_cost.txt`)

Two limits written down in R44 to R46 (an old certificate verifies only while its rows are kept; certificates are unsigned) were taken from the footnotes into the limits register (`docs/PHASES.md`) and broken.

**L2, who says so.** A certificate can now carry an Ed25519 signature: `annex-certificate-signature/1`, a fixed prefix followed by the canonical JSON (sorted keys, no spaces, ASCII, no NaN) of the certificate without its `signature` member. `db.signing_key = SigningKey(...)` (or the server's `ANNEX_SIGNING_KEY_FILE`, created `0600` on first use, refused if group- or world-readable) signs every certified result, scoped and hybrid ones included. `verify(..., trusted_keys=[public key hex])`, the HTTP `/verify` field `trusted_keys`, and `tools/verify_certificate.py --trust <public key>` separate **integrity** (a key the certificate names itself) from **origin** (a key the verifier holds): a forger who signs a valid certificate with their own key passes the first and fails the second, as does an unsigned certificate.

The Ed25519 is the RFC 8032 construction in pure Python, standard library only, in the engine and, separately, in the standalone verifier (which still imports only `hashlib`, `json`, `math`, `re`, `struct`, `sys`). Hand-written cryptography is accepted here only because it is checked three ways: the RFC test vectors; **OpenSSL 3.5, an independent implementation, in both directions** over random keys and messages of 1 to 1000 bytes (our bytes equal theirs, since Ed25519 is deterministic; theirs verify here; ours verify there); and the two copies against each other on random certificates. Malformed keys and signatures (wrong lengths, points off the curve, `s >= L` malleable forms, any flipped bit) are invalid, never exceptions. Cost: 4 to 6 ms to sign and 4.3 to 4.6 ms to verify a certificate in pure Python (`perf/signing_cost.txt`), small next to the 60 ms of a certified hybrid query.

**L1, verifiable later.** `search(..., certify=True, bundle=True)` (HTTP: `"bundle": true`) returns `result.bundle`, the certificate plus every row of its scope, made while a snapshot pins those rows, so a concurrent write and vacuum cannot remove one. A bundle is verified with `tools/verify_certificate.py` and **no database**: the test deletes every row, writes another, vacuums, and then the library verifier says no while the bundle still verifies. Scoped callers get bundles confined to the rows they may read.

Tests (24 in `tests/test_signed_and_bundled.py`): RFC vectors; six OpenSSL cross-checks; malformed inputs and every flipped bit; key objects do not print or pickle the seed; key files (mode, reload, bad content, loose permissions); signed dense and hybrid certificates; an unsigned database still verifies, but fails a required issuer; nine kinds of change to a signed certificate (including a swapped public key, a forged `key_id`, a stripped signature) break it; the forger case; canonical bytes independent of key order; hostile signature members and hostile `trusted_keys` never raise; the standalone verifier with and without `--trust`, tampered and unsigned; scoped and HTTP paths. **Fail on broken code:** with the signature check made to always pass, `test_any_change_to_a_signed_certificate_breaks_it` fails; with the `s < L` check removed, `test_malformed_inputs_are_invalid_never_errors` fails; with `key_id` unbound from the public key, the change test fails. Full suite: 1683 passed, 1 skipped.

What this does not settle, now in the register as new limits: signing is not constant time (L13); keys have no rotation, revocation or trust-distribution story yet (L14); a bundle is as large as the scope (L6, unchanged). The concurrency test for bundles (writes and vacuums racing 25 certified searches) is probabilistic: it passed, but a pass cannot prove the absence of a race; the argument is the pin.

## R48: the filtered-search table of the book, re-measured on real SIFT, and a one-time build-time comparison (T079; `perf/filtered-e2e-sift-*-2026-12-09-run*.json`, `perf/build-compare-sift-2026-12-09.txt`)

The filtered-search table in the book (`benchmarks/filtered-e2e-before-n20000.json` and `filtered-e2e-n20000.json`, SIFT 20,000 x 128, L2, 100 queries, k = 10, 2 December) predates the native kernel. It was re-measured today on the same data (ann-benchmarks `sift-128-euclidean.hdf5`, 525,128,288 bytes, SHA-256 `dd6f0a6ed6b7ebb8934680f861a33ed01ff33991eaee4fd60914d854a0ca5984`, kept outside the repo in `~/data`) with the same script, three runs of the current code alternating with two runs of the Stage-1 code (commit `dd1fac3`, the book's "after") on the same machine, so the machine's drift is separated from the code's change. The Stage-1 code cannot use today's native kernel (its interface changed), so it ran with the native kernel blocked, which is the condition of the December numbers.

**Drift first.** The December figures are not reproducible on today's machine: the Stage-1 code, unchanged, now takes 12.77 ms for the `$or` case (book: 24.97) and ingests in 50 to 51 s (book: 95 to 98 s). Compare only inside the table's "today" columns.

Median ms per query (current: 3 runs; Stage-1 today: 2 runs; recall in every row 1.000 except the no-filter row, 0.999, in both):

| case | book before | book after | Stage-1 today | **current** | speed-up vs Stage-1 | strategy now (was) |
|---|---|---|---|---|---|---|
| no filter | 1.74 | 1.78 | 1.16 | **0.25** | 4.6x | graph |
| 50%, equality | 26.11 | 3.32 | 2.04 | **0.49** | 4.2x | graph, traverse |
| 50%, range | 27.65 | 3.67 | 2.08 | **0.35** | 5.9x | graph, traverse |
| 10%, range | 22.92 | 3.07 | 1.62 | **0.40** | 4.1x | exact scan |
| 2%, range | 19.83 | 0.74 | 0.39 | **0.18** | 2.2x | exact scan |
| 1%, equality | 19.61 | 0.47 | 0.26 | **0.15** | 1.7x | exact scan |
| 0.5%, two equalities | 28.76 | 0.51 | 0.28 | **0.17** | 1.6x | exact scan |
| 7%, `$or` (no index) | 47.98 | 24.97 | 12.77 | **0.38** | **33.6x** | **exact scan** (was the acorn graph walk) |

Collection ingest of the 20,000 rows: 4.0 to 4.1 s now (3 runs), 50 to 51 s for the Stage-1 code today, 95 to 98 s in the book. The `$or` row changed the most because the planner now answers a 7% unindexed filter by an exact scan, which the native kernel makes cheaper than the graph walk. Not separated here: how much of the 4x to 6x across the other rows is the native kernel and how much is later work on the planner and masks; this run compares whole versions.

**Build time, one time (the owner asked for it once; yardstick, not a goal: DIRECTION).** Index build only, same SIFT subsample, M = 16, efConstruction = 200, one thread, engines alternating over three rounds, idle machine (`perf/build-compare-sift-2026-12-09.txt`):

| engine | build (s), 3 rounds | median | vs ANNEX |
|---|---|---|---|
| hnswlib 0.8.0 | 1.73, 1.64, 1.64 | 1.64 | ANNEX 2.86x slower (2.76 to 2.88) |
| FAISS 1.16.0 `IndexHNSWFlat` | 2.15, 2.07, 2.08 | 2.08 | ANNEX 2.27x slower (2.22 to 2.27) |
| ANNEX native graph | 4.78, 4.69, 4.73 | 4.73 | |

Resident memory of the built index: hnswlib 17.3 MB, FAISS 26.8 MB, ANNEX 24.5 MB. Caveats: hnswlib and FAISS ran under Python 3.12 and ANNEX under 3.14 (as in `docs/COMPARISON.md`); the ANNEX figure includes a Python call per vector (`idx.add`) where the libraries add the whole array in one native call, so it measures the Python binding as much as the graph; the earlier clustered-data comparison (2026-12-04) gave 2.15x to 2.60x hnswlib and 1.5x to 1.75x FAISS, so on SIFT the gap to FAISS is wider. This gap is registered as L15.

## R49: a tokenizer that depends on no runtime: limit L3 broken (T080; `spec/`, `src/annex/text/tables_v2.py`, `tests/test_tokenizer_v2.py`, `perf/tokenizer_v2_ab.txt`)

R46 stated that text certificates were checkable only with "the same Python minor version" because the tokenizer was Python's `re` `\w` class and `str.lower()`, whose Unicode data differs between Python releases. That is not an acceptable base for a verifier that is meant to be written in any language, so it was replaced by a definition, `annex-tok-v2`, in `spec/TOKENIZER.md`:

- the **data** is two tables frozen once from Unicode 16.0.0 (`spec/tokenizer-v2.json`: 770 word-character ranges, the code points for which `str.isalnum()` holds, and 1,460 lower-case mappings), generated by `tools/gen_tokenizer_tables.py`;
- the **rules** are four short steps: lower-case code point by code point, split on runs of word characters plus `_` and `'`, drop the stop words, stem by suffix. There are deliberately no context rules: `Σ` is always `σ` (Python's own `str.lower()` would give `ς` at the end of a word), `U+0130` becomes `i` and `U+0307`.

It is implemented four times, and all four agree on 1,836 shared vectors (`spec/tokenizer-v2-vectors.json`, 8,973 tokens, built from the awkward corners: astral letters that have lower-case forms, dotted capital I, final sigma, combining marks, other scripts' digits, fullwidth forms, the apostrophe `U+2019`, controls): the engine; the standard-library verifier, which carries the tables as a generated block; **a JavaScript implementation (`spec/tokenizer_v2.js`, Node, no dependencies), the first piece of ANNEX in a second language**; and a plain loop written straight from the specification in the test. 3,200 more random strings agree across the Python implementations, 6,000 random ASCII strings agree on the fast path, and the tables in the engine, the JSON and the verifier are compared for identity. On a Python whose Unicode is 16.0.0 the tables are also compared with that Python's own, over all 1,114,112 code points.

Certificates name `annex-tok-v2` (`lexical.tokenizer`); a certificate naming any other tokenizer fails to verify. Certificates over Greek, Turkish, Japanese, Arabic-Indic, fullwidth and Deseret text verify in the library and in the standalone tool. No certificates exist in the wild that named `annex-tok-v1`.

**Zero trust.** On the first version (before the fast paths), tests failed when the engine lower-cases with `str.lower()` again (9 tests), when the standalone verifier does not lower-case (9), when one digit is removed from the table (11), when certificates name the old tokenizer (8), and, on the final version, when the ASCII fast path forgets the underscore (6); a JavaScript copy whose table lacks one mapping is caught by the vector check. **A defect found by measuring:** the first version was 3.0x slower than the old tokenizer (80 against 27 microseconds per document), because a 770-range character class is slow to scan with. Now: pure-ASCII text takes a fast path whose definition is trivially the same (ASCII lower-casing and word characters do not change between Unicode versions); other text is pre-scanned with a broad class and only runs that contain non-ASCII characters go through the precise one. Alternating A/B on 8,000 documents of 60 words in which nearly every document has a non-ASCII word (the worst case for the new path): old 26.9 to 28.0, new 32.9 to 33.7 microseconds (**1.2x**), and the results are identical by construction (`perf/tokenizer_v2_ab.txt`). Pure-ASCII documents were not timed separately.

**Behaviour change, intended.** Greek text containing a word-final capital sigma is now indexed as `σ` where it was `ς`. Index and query tokenize alike, so search works; scores for such words differ from before. The index is rebuilt from the stored texts when a database opens, so nothing stored changes.

Not settled, in the register: the stop list, the stemmer and the BM25 parameters are fixed in `annex-tok-v2` / `annex-bm25-v1` (L8 now concerns only making them selectable); only English-style suffix stemming exists (no other language analyzers).

## R50: why the build was slow, and the exact part of the fix: 17% faster, the same graph (T081; `perf/build-profile-*`, `perf/build-step-a-*`)

Asked to find out why the build of ANNEX is 2.9x slower than hnswlib's, not to tune it. The kernel's own cycle profiler (`cargo test --release --features prof -- --ignored profile`, SIFT 20,000 x 128, L2, M = 16, efConstruction = 200; raw output `perf/build-profile-before-2026-12-09.txt`) says:

1. **All of it is in the kernel.** The build takes 4.7 s through the Python API and 4.6 s of that is Rust: the Python layer (the call per vector, the level draw, the row copy) costs about nothing.
2. **94,527,710 canonical distances**, 4,726 per insert. Gathers are 71.5% of the cycles. Neighbour selection is 43.1% (8.13 million gather calls of 7.3 rows on average), and 76.3% of the selection checks are rejections decided by one of the first 8 chosen neighbours: most of a call's work answered a question that was settled by its first rows.
3. **What a distance batch costs.** A call for 1 to 8 rows takes 570 to 700 cycles, 9 to 16 rows about 1,000, 17 to 24 about 1,450: the kernel computed a full group of eight rows for any batch (spare lanes repeat the last row), and its time follows the instructions it issues, about 1.75 ALU operations per element and row (the widening conversion, the shuffles of the 4 x 4 transpose, the unfused subtract, multiply and add), not the memory it reads. So three rows cost what eight cost.
4. **It uses one thread** of the sixteen the machine has.

**Exact part of the fix** (the graph does not change; checked by digest): (a) the AVX2 pass works on **quads of four rows**, not groups of eight, so a batch pays for the quads it has (bit-identical to the scalar chain by the existing extreme-value and tail tests, extended to 1, 2, 3, 4, 5 and 8 quads); (b) neighbour selection finds the distances **four at a time and stops at the first quad that holds a nearer chosen neighbour** (the decision does not depend on the order the distances are found in; a NaN distance still turns the candidate away); (c) the candidate list is no longer cloned on every insert. `distance_calls` still counts the distances the algorithm requires (the native and Python counts are asserted equal), not those the early exit skipped.

Result (alternating old and new, three rounds; `perf/build-step-a-kernel-ab-2026-12-09.txt`): kernel build **4.64 to 4.67 s -> 3.84 to 3.92 s, 17% faster, graph digest `8976e4454948136b` in both**, 94,527,710 logical distances in both. Through the Python API (`perf/build-step-a-sift-2026-12-09.txt`): 4.77 to 4.83 s -> 3.94 to 4.03 s. A second check through `graph_digest.py` gives the same digest for the old kernel, the new kernel, and `ANNEX_KERNEL_ISA=scalar`. After the change a 4-row gather costs 385 cycles, of which about 100 are fixed per call (`perf/build-profile-after-step-a-2026-12-09.txt`).

## R51: a deterministic parallel build, and two defects of the kernel that it brought to light (T082, T083; ADR 0010; `perf/bulk-build-sift-*`, `perf/build-compare-bulk-sift-*`, `perf/build-batch-threads-kernel-*`, `tests/test_batch_build.py`)

`Graph::add_batch` (Python: `add_many`) builds in planned batches committed in key order (ADR 0010). **The graph is identical for every number of threads.** Real SIFT, 20,000 x 128, through the Python API, three alternating rounds (`perf/bulk-build-sift-2026-12-09.txt`):

| build | seconds | graph digest |
|---|---|---|
| one vector at a time (`add`) | 3.87 to 3.90 | `a9466a67dcdb297c` |
| bulk, 1 thread | 3.60 to 3.66 | `1ce44ce5f7807eb2` |
| bulk, 4 threads | 1.00 to 1.01 | `1ce44ce5f7807eb2` |
| bulk, all 16 threads | **0.56 to 0.57** | `1ce44ce5f7807eb2` |

The kernel alone (`perf/build-batch-threads-kernel-2026-12-09.txt`): 3.82 s sequential, 3.68 / 1.88 / 0.99 / 0.67 / 0.57 s on 1 / 2 / 4 / 8 / 16 threads, one digest for all five. Against the build at the start of this work (4.64 s) that is 8.1x; against the exact step of R50 (3.8 s) 6.7x.

**Quality is the same.** 1,000 queries, exact ground truth (recall@10, `perf/bulk-build-sift-2026-12-09.txt`):

| ef | sequential | bulk |
|---|---|---|
| 16 | 0.9466 | 0.9466 |
| 32 | 0.9874 | 0.9875 |
| 64 | 0.9987 | 0.9987 |
| 128 | 0.9999 | 0.9998 |
| 256 | 0.9999 | 0.9999 |

Average layer-0 degree 25.84 against 25.83, five levels in both, and the same number of distances per query (596 against 595 at ef = 32, 939 against 938 at 64, 1,480 in both at 128). **One cost, stated:** in alternating runs of five, the bulk graph answered queries at 0.956 to 0.971 of the sequential graph's speed (and 0.937 to 0.964 in another run), with equal work per query; the likely cause is where the neighbour lists sit in memory, but an experiment that rewrote them contiguously after the build closed part of the gap at ef = 32 and 64 and none at 128, so it is not shown and the rewrite was not kept. Registered as L16.

**Against the libraries, once more** (`perf/build-compare-bulk-sift-2026-12-09.txt`, three alternating rounds, index build only, same SIFT subsample): hnswlib 1.65 to 1.73 s on one thread and 0.27 to 0.28 s on sixteen; FAISS 2.03 to 2.15 s and 0.40 to 0.42 s; ANNEX 3.62 to 3.64 s and 0.62 to 0.63 s through that pipeline (the one-vector-at-a-time build, 3.88 to 3.94 s). ANNEX on sixteen threads builds faster than either library on one, and is 2.3x hnswlib's and 1.5x FAISS's time on equal threads (all three scale about 5 to 6x on this machine). What is left of the gap is the per-distance cost of the canonical float64 arithmetic (L17).

**Tests** (kernel 38, five of them new for this; `tests/test_batch_build.py`, 32): a batch of one point equals `add` (digest and distance count, through `commit_batch` itself); the graph is the same for 1, 2, 3, 5, 8 and 16 threads and across repeated runs, in Rust and through the API and `ANNEX_BUILD_THREADS`; the native build equals the Python reference neighbour list for neighbour list on Gaussian, clustered, duplicate-heavy and integer-grid data in L2, cosine and dot, under three plans (and `distance_calls` equal); the plan constants of the two are equal (read from the kernel); recall against the sequential graph at ef 16 to 128 and every degree inside its cap; keys that are present, repeated, missing a row or mismatched are refused and change nothing; a graph with deletions and purges keeps taking batches; at collection level, a bulk upsert, a reopen (rebuilt in bulk), single and bulk upserts, deletes and overwrites mixed, and readers during a bulk write that never see an unwritten row. **Fail on broken code:** a one-line change of a tie-break in the native plan fails 9 differential tests; removing the retry of a stale matrix view fails its test.

**Two defects of the original kernel, found by the new concurrency test** (the test took 641 s the first time):

1. **A writer starved behind readers.** The graph's lock was a polling `try_lock`; a reader that searches back to back wins it almost every time. Measured on the original kernel: one writer adding 300 vectors one at a time while one thread ran searches in a loop took **28.55 s** (about 95 ms per add; the reader did 1.5 million searches meanwhile). A bulk call, which needs the lock once, waited about two minutes. **Fix:** a writer announces itself and blocks, new searches stand aside while a writer waits (with the GIL released, so a search with a Python callback can still finish). Same measurement after: **0.01 s**. The test on the original kernel did not finish its 250 adds in ten minutes and was stopped.
2. **A latent race the starvation had been hiding.** A search took its view of the vector matrix before waiting for the lock; a writer that got in between added a key whose row that view did not have, and the search failed with `key 2299 is outside the matrix of 2004 rows`. The graph reports it before doing any work, so the index now retries with a fresh view. A deterministic test hands a search a stale view on purpose; a stress test (a writer and a hot reader) checks that no error reaches the reader.

**Behaviour changes, stated.** `upsert_many` of more than one document, the rebuild on open and `add_many` build the bulk graph; a single `upsert` and `add` build the sequential one. The two differ in neighbour lists and not in recall; the bulk one depends on how a caller splits its writes (the plan is a function of the nodes already present and the call size). The graph after a reopen therefore differs from the graph before it (it already did: the rebuild leaves out dead versions). The kernel is 0.4.0; with an older kernel `add_many` adds one at a time.

## R52: a hunt across the engine: about 25 defects in six areas, each with a test that fails on the old code (T084 to T090; `tests/test_reopen_bits.py`, `test_graph_operations.py`, `test_input_validation.py`, `test_certificate_soundness.py`, `test_write_failures.py`, `test_concurrent_readers.py`)

Phase H over the whole engine, not only the newest code. **How it ran, stated because it went wrong:** a workflow of 19 finder agents (one per area) was started three times and each time every agent stopped at the account's usage limit before it reported; nothing came back from the workflow itself. The defects below come from the probe output those agents had already printed (salvaged from their transcripts), each then confirmed or refuted from scratch by a fix agent that wrote a failing test first. The areas whose finders never ran a probe (importers and migration, documentation, performance, the test suite itself) are **not** covered by this round. The lesson is recorded in `docs/PHASES.md`: a hunt runs a few finders at a time.

Patterns used: differential (native graph against the Python graph; the library verifier against the standalone one), property-based (seeded random graph operations with a stated invariant; 3,000 random filter operands; 60 random collections with 240 certificates and about 4,300 mutations), adversarial inputs (lone surrogates, NaN and infinite filter values, 1,000-deep filters, hostile Raft envelopes), boundaries and state (reopen, a disk that refuses writes through `RLIMIT_FSIZE`, a process killed mid-shred), mutation (each new test run against the old code).

**1. Reopening changed stored bits (T084).** Found by the L17 research run, not by a finder. A cosine collection stores each vector normalised; the rebuild on open normalised it again, and float32 normalisation is not idempotent, so some rows changed in their last bits, with them their scores, and a certificate made before the restart no longer verified after it. The rebuild now keeps a unit-length row bit for bit (`Collection._restore`) and normalises only a row that is not unit length, which no current write produces. Test: every stored bit and every score (and a certificate) the same across a reopen for cosine, L2 and dot on flat and HNSW; it failed for cosine on the old code.

**2. A graph overwrite left links on levels the node had left (T085).** HNSW links are one-way. Overwriting a key with a node of a lower level kept the incoming links of the levels above it, and purging a node cleaned only the levels it had at the time, so a neighbour list could point at a node on a level it does not have. Native and Python graphs had the same defect; both now share one `detach` for overwrite and purge, which removes every incoming link on every level. Tests (`tests/test_graph_operations.py`, 26, and a kernel test): an overwrite sequence, the native graph against the Python one under purges, and a seeded random differential with the invariant "a node has links only on levels 0 to its level, and every neighbour on level L has that level"; all failed on the old code. The existing graph-equality helpers compared only levels 0 to the node's level, which is why the earlier differential tests did not see it. The cost is stated as limit L18: an overwrite now scans for incoming links, as erasure does.

**3. Client input at the edges gave 5xx or tracebacks (T086).** (a) A filter whose `$and` or `$or` is not a list raised `TypeError` (a 500); now a `QueryError` (400), and non-string keys too. (b) A filter nested 600 deep raised `RecursionError` (a 500); filters are limited to a depth of 64. (c) Creating an existing collection with another dimension, metric or index answered 201 with the old configuration; now 409 when anything differs, 201 when it is the same; the CLI had the same flaw. (d) The CLI printed Python tracebacks for a bad metric, index, dimension, vector or filter; now one `error:` line and exit 1. (e) A Raft message with a hostile entry (`{"__members__": 5}`, malformed upserts, deletes, erases and snapshots) crashed the receiving node's state machine; every entry and snapshot is now checked before it reaches the node (400, nothing changes). (f) An unknown metric or index kind was a bare `ValueError` from the enum; now `ConfigError` in `Database.create_collection` itself. (g) A CLI command on a mistyped `--data` directory created an empty database; now refused. 15 test functions, 99 cases; on the old code 52 of the agent's 86 failed, and each later addition failed before its fix.

**4. The certificate verifier accepted a wrong answer (T087).** (a) The library verifier counted any row within its rounding window of the k-th distance as a tie without computing its exact distance, so a row that was in truth nearer by a few ulps could be left out and the certificate still verified (the standalone verifier refused it). Rows inside the window are now recomputed with the canonical definition; nearer by any amount fails, and equal is a tie only in the engine's tie order. The hybrid dense stage used the same check; the lexical stage had the same hole with a 1e-12 window and now compares exactly when the claimed BM25 scores are bit-identical, and otherwise within about 64 x (terms + 2) ulps (limit L20). (b) Numeric fields were coerced with `int()` and `float()`, so `"rows": "2"` or `2.5` was accepted; they must now be JSON integers or finite numbers of the right kind, in both verifiers. (c) Signing a certificate whose filter held an infinity or NaN crashed, and a `float32` value changed meaning on its way to JSON; the certificate's filter is now a plain JSON copy that refuses what JSON cannot carry, made before the search runs, and no longer shared with the caller's dict. 49 tests; 42 failed on the old code. Differential: library and standalone disagreed 627 times on the old code and 4 times now, all four an exact tie swapped out of key order, which the standalone cannot see (limit L19).

**5. One bad write broke the collection, and a failed write came back after a restart (T088).** (a) Metadata was checked with `json.dumps(ensure_ascii=True)`, which escapes a lone surrogate, and ids and text were not checked at all; the encoder then failed inside the write and marked the collection broken, so one bad request refused every later write. Every id, text, metadata key and value (at any depth) must now encode as UTF-8, checked before anything is written; a non-numeric vector, a missing `id` and a bad `if_version` are refused the same way. (b) The log file was buffered: when a flush failed (a full disk), the bytes stayed in the buffer and were written later, so a write reported as failed was present after a reopen; and a failed delete hid a document that was still on disk. Writes now log first and change memory second (`Collection._write`): one all-or-nothing append of every frame and the commit marker, truncated back on failure; if applying in memory fails after logging, the frames are withdrawn. After an I/O error writes are refused until reopen (limit L22); reads match the disk. (c) Shredding a freed log overwrote it in place, so a process killed during a flush or an erase could leave zeros at the head of the log with intact frames after them, and the store would not open. The old log is now moved aside and shredded as a separate file, which recovery already shreds. (d) The finder's "BM25 keeps a failed document" was refuted: the probe's own earlier write accounted for it. 33 tests (27 for the first four, 6 for the last two), all failing on the old code for the stated reason; two existing tests that hooked the old write path were moved to the new one. (e) Erasure changed memory before it logged: with a disk that refused the write, `erase_many` raised, yet the document was gone in process (and from the BM25 statistics) and back after a reopen, and the next write was accepted. The log is now split into a commit point (`log_erase`: one synced append of the ERASE frame, cut back out on failure) and the rest (`finish_erase`: journal, manifest, purge, shredding, scan); memory changes only after the commit point, a failure after it gives no receipt, leaves the document gone here and after a reopen, and refuses writes until a reopen finishes the erasure. (f) A cosine vector with a tiny norm (1e-30) passed the zero-vector check but was stored short of unit length, because the normaliser divides by a floor of 1e-12; and a vector with huge components (1e25 in float32) overflowed its norm to infinity and was stored as all zeros. One shared constant (`NORM_FLOOR`) now serves the normaliser and a check that refuses zero, below-floor and overflowing norms with `SchemaError`; queries go through the same check, so a query in that range is refused too. Six more write tests (three for erasure, three groups for the norm check), each failing on the code before the fix.

**6. Readers crashed or read a state that never existed when a writer was active (T089).** (a) A search without a snapshot registered none, so a vacuum that ran during it dropped versions it could still see and the search raised `KeyError` (`_to_hit`, `_estimate_selectivity`); every search now pins its sequence for its whole run (`SnapshotRegistry.acquire_current` reads the sequence inside the registry lock, and `snapshot()` uses it too). (b) Erasure ignores snapshots on purpose, so a pin cannot protect a reader from it, and a search, or the certificate it built, indexed keys that had just been erased; `erase_many` and `rebuild_index` now bump an epoch at start and end, and a search that sees the epoch move runs again under the collection lock (the lock-free path costs two attribute reads). (c) Lexical search, the universe of an older snapshot and `corpus_keys` iterated dictionaries that a writer was growing (`RuntimeError: dictionary changed size during iteration`); and the BM25 counters read in the middle of a write belonged to no snapshot, so a certified text query could carry a certificate that failed verification. Postings are copied before they are walked, the universe comes from the visibility arrays, and the statistics are taken with the snapshot under a non-blocking try of the collection lock (if a writer holds it they are computed exactly from the keys the snapshot sees; a search never waits for a writer). Also fixed: a filter list built beside a writer missed that write for good (later filters returned wrong results), a range slice torn by an insert dropped a matching key from an exact candidate set, two readers evicting the range-mask cache raised `KeyError`, and `stats()` ran without the lock. 37 tests (`tests/test_concurrent_readers.py`: deterministic interleavings for each case, and a bounded stress run with the thread switch interval at 10 microseconds); 36 fail on the old code with the probe's own errors, the 37th guards that no pin is left open after a failing search. **A cost, stated:** a text search without a snapshot, while a writer holds the lock at that moment, computes its statistics exactly from the visible keys, O(visible documents) (limit L24). The agent that wrote this fix measured single-threaded latency old against new (three alternating rounds, 20,000 documents, dim 64) and reported dense and text queries unchanged within noise and a text query at a pinned snapshot about a third faster; **its raw output was not kept, so no figure is claimed here** and the measurement is owed (L24).

**Not covered and not claimed.** Importers and migration, the documentation and the performance claims were not hunted in this round. Noticed while fixing and registered: L18 to L23 in `docs/PHASES.md`.

## R53: importers hunted, an independent review, native Windows, and the closed-preview packaging (T091 to T094; `tests/test_import_hunt.py`, `test_import_real_libs.py`, `test_rebuild_keeps_snapshots.py`, `test_write_failures.py`, `docs/PREVIEW.md`)

Phase H on the importers (`migrate.py`, `compat/`), an independent review of the write and erase paths, and the work of making a preview someone else can install. Every fix below has a test that fails on the code before it; the suite on the merged tree passed with the Rust kernel (2,056 passed, 9 skipped) and without it (1,954 passed, 111 skipped) before the Windows edits.

**1. Importers (T091).** About 20 defects, found by a subagent on Opus 5.5 and merged after its patch applied and its tests were re-run here: a JSONL file was read whole into memory and is now streamed; a bad row in the middle left a half-imported collection (now a prefix of whole batches, stated in the docstring); the collection was created before the first row was checked; a byte-order mark broke the first line; a damaged `.npy` or `.npz` surfaced as `EOFError`, `BadZipFile` or `MemoryError` and not as a `ValueError` the command line reports; hnswlib and FAISS files were not checked for a header, a dimension or an `IndexIDMap` before use; and the saved-index marker of the facades was not validated. Open and registered, not fixed: L25 to L28 in `docs/PHASES.md`.

**2. Independent review of the write and erase paths (T092).** Two defects confirmed by a second agent: `rebuild_index` dropped versions a snapshot still pinned (it now keeps every version whose death is after the oldest horizon), and `erase` of an id with a lone surrogate raised a 500 (now a clean refusal). The same review ran about 640 crash points over the write-ahead log and truncations of it and found no loss.

**3. Native Windows (T093).** From 1,000 failures at the first native run to 3 failures and 1 error in the final run of the full suite (1,930 passed, 118 skipped; Python 3.12, no kernel). The causes were few: a directory cannot be fsynced there (`fsync_dir` skips on `win32`); the database lock is a byte-range lock on the open file, so a locked file cannot be read by anything else (the compatibility layers and the tests now copy a live database without `annex.lock`); the lock of a holder that has just died is released about a millisecond later (the open retries for 100 ms); and a few tests assumed POSIX file modes or the platform's default text encoding. One was a real defect and not a test: on Windows numpy reports a `.npy` header that claims more data than the file holds as a `ValueError`, which bypassed the importer's "not a readable file" refusal; it is caught now (`test_a_damaged_numpy_file_is_a_value_error[huge.npy]`). Of the 3 failures and 1 error, two (`test_activation`, `test_longmemeval_harness`) come from the copy of the tree the run used, which holds no `benchmarks/` directory, and two were test or importer defects fixed afterwards (the `.npy` case above, and `test_key_files`, which asserted a POSIX permission check that Windows does not have); `tests/test_import_hunt.py`, `test_signed_and_bundled.py`, `test_db_lock.py` and `test_erasure.py` were re-run on Windows after the fixes and give 104 passed, 2 skipped. A full Windows run after the last fixes has not been repeated. CI has a Windows job, informational until it has run green (T094).

**4. Cosine idempotence (T084 follow-up).** A vector that is already unit length within 2.4e-7 is left as it is, so normalising on write and again on reopen cannot change its bits; `tests/test_reopen_bits.py` covers it.

**5. Preview packaging (T094).** `docs/PREVIEW.md`, `examples/quickstart.py`, an issue template for feedback, a Dockerfile that builds the kernel, a release workflow that builds wheels for Linux (x86-64, aarch64), macOS and Windows and installs them into clean environments before publishing, and a stable-ABI kernel wheel (`abi3-py310`). **Verified:** `python -m build` produces the wheel and sdist, and the wheel installed with `--no-index` into a clean virtual environment (NumPy only, no kernel) runs `examples/quickstart.py` to the end (2026-12-16; full suites on the finished tree: 2,056 passed, 9 skipped with the kernel; 1,954 passed, 111 skipped without). **Not yet verified:** the Docker image and the release workflow have never run (the first run is the first tag or a manual dispatch); the stable-ABI kernel wheel against the ordinary extension-module build of the same source (CPython 3.14, 6 alternating rounds, 20,000 x 128 random vectors, a machine that had just started; raw output `perf/abi3-vs-ext-module-2026-12-16.txt`, script `benchmarks/abi3_ab.py`) gave medians of 1.23 s against 1.18 s for the bulk build, 153 us against 147 us per HNSW search and 17.0 ms against 16.5 ms per certified search (abi3 first in each pair). The runs of one build spread by 15% to 40%, so the 3% to 4% gap is inside the noise and **no difference is claimed either way**; a run on a quiet machine with more rounds would be needed to show one.

**Noticed, not fixed:** `upsert(doc_id=<list>, if_version=1)` raises `TypeError` before the version check; the `search` docstring says it never waits for a writer, which is not true of payload lists, a broad range mask and the selectivity estimate; `LSMStore._seq` has a gap after a failed write (harmless, but uncovered).

## R54: a command no replica can apply is refused at the leader, and cannot make replicas differ (T095, limit L21; `tests/test_cluster_dimension.py`)

Found while closing L21 (a replicated upsert with the wrong vector dimension). The defect was wider than registered: `RaftNode.propose` appended **any** command. The shape checks (`check_command`) ran only when a message arrived from a peer and inside `apply`, so a leader's own malformed command (a non-string id, an unknown op, an empty vector) was appended, refused by every follower's wire decoder, and the log could not advance past it; a wrong-dimension upsert passed every check and failed in `apply` on each replica that committed it.

Fixed in three parts, each tested to fail on the old code (4 tests failed before, 5 pass now; the 55 existing cluster tests still pass): (1) `RaftNode.propose` checks the command before appending and raises `ClusterError`; the default check is `check_command`, and a state machine passes its own with `RaftNode(validate_fn=machine.validate)`, which adds the collection's dimension. (2) `CollectionStateMachine.apply` treats a committed upsert of the wrong dimension as a command that does nothing, counted in `machine.rejected`, because a committed entry must have the same effect on every replica and raising would leave them in step only by accident. (3) `restore` skips a snapshot document of the wrong dimension the same way.

**Not covered:** a leader that is Byzantine in other ways (entries are authenticated only by the shared cluster key, and the transport is unencrypted: see the cluster line of the preview's list of limits). Wiring `validate_fn` is the caller's job; the library has no server that builds a cluster, so no shipped path leaves it unset.

## R55: searches do not scale with reader threads, and are slow beside a writer: three documentation claims were false (T096, L24, L30; `perf/read-scaling-2026-12-16.txt`, `perf/read-path-before-after-2026-12-16.txt`, `benchmarks/read_scaling.py`, `benchmarks/read_path_ab.py`)

Started as the missing alternating measurement of the read-path fix of R52 (L24), and found a larger fact.

**1. Readers do not scale.** The kernel guards a graph with one `Mutex` for searches and writes alike (`kernel/src/lib.rs`, `PyGraph::lock` and `acquire`), and a search takes `&mut Graph` because its visited marks and counters live in the graph. On 16 cores, 20,000 x 128 vectors, searches per second at 1, 2, 4 and 8 threads (second pass): 5,924, 4,856, 4,414, 4,217. The first pass: 6,142, 5,392, 4,533, 3,853. More threads make it slower, not faster. Three statements claimed otherwise and are corrected: README ("Concurrent readers scale freely", "Readers never block writers"), `docs/ARCHITECTURE.md` ("Unlimited concurrent readers; reads take no lock") and `docs/PREVIEW.md`. The collection-level read path is lock-free except for the steps listed in the `search` docstring; the serialisation is in the kernel.

**2. A search beside a continuous writer is slow.** Alternating five rounds each of the code before the fix (bc16af7) and the current tree, same kernel, 10,000 documents, one thread upserting without pause (median of the five medians, microseconds). Alone: vector 103 before, 125 after; text 213, 221; hybrid 337, 381. Beside the writer: vector 1,242 before, 4,665 after; text 263, 1,049; hybrid 2,810, 5,150. Run-to-run spread of the "before" vector figure beside the writer was 703 to 2,330. A search alone is about 21% slower for vector queries after the fix (pinning a snapshot costs a registry lock and a handle), 13% for hybrid and 4% for text; beside a writer both trees are 10 to 40 times slower than alone, the new one by a larger factor. The writer in the new tree also completed more writes during the same loop (7,691 to 9,153 against 4,102 to 6,194 per run, with its reader slower), so the two trees do not compete on equal terms; no claim is made about which tree is worse beside a writer beyond what the table says.

**3. Where the time goes (a diagnostic, its output not kept).** A reader beside a writer never blocked on the collection lock (zero blocking acquires of it in 300 searches) and waited about 1 microsecond per registry acquire; a timer around the native search call showed that nearly all of the 3 to 5 ms sat inside it. The kernel makes a reader stand aside while a writer is waiting (`while writers > 0 { detach; yield_now }`), a deliberate choice of R51 so that a stream of searches cannot starve a write. How much of the wait is that stand-aside, the mutex itself and the GIL being taken back from a busy writer thread was **not separated**; changing the interpreter's switch interval did not change it.

**4. Plan (L30).** Take the graph lock shared for searches and exclusive for writes (`RwLock`), move the visited marks and counters out of the graph into per-search scratch, keep the writer's priority, and re-measure with the two scripts above. The result must be bit-identical (same neighbours, same scores) to the present one and `cargo test` and the full suite must pass.

## R56: `search_many`, the engine side of batch search (T097, S2 of `docs/SPEED.md`, limit L41; `tests/test_search_many.py`, `perf/search-many-python-only-2026-12-16.txt`)

`Collection.search_many(vectors, k, ef, filter, snapshot)` answers an `(n, dim)` batch: one pinned snapshot, one plan and one visibility mask for the whole batch, then per row only the preparation of the vector and the graph walk; the answer (`BatchResult`) carries ids, scores and versions, not metadata or text. Row `i` is **exactly** `search(vectors[i], k=k)`: 17 tests compare ids, scores (float equality, not approximate) and versions for cosine, l2 and dot, with a filter (answered query by query on the same pinned view), on a small collection (exact scan), against a snapshot while rows are being written and erased, for `k` larger than the collection, for an empty batch, for malformed input, and beside a writer thread.

**Measured (one thread, the old kernel in both, 20,000 x 128 random vectors, 2,000 queries, medians of five alternating rounds; the machine was NOT idle, two agents were building and benchmarking, so the figures are an upper bound on noise and are to be repeated idle):** a loop of `search` 170 and 183 microseconds per query in two runs; `search_many` 129 and 144, that is 24% and 21% less. The kernel call (about 106 microseconds in R55's profile) is the same in both, so this is Python overhead only. It is also what the kernel threads of S2's second half will multiply: a batch that holds the interpreter lock for 20 to 40 microseconds per query instead of 80.

**Not done:** the batch is searched on the calling thread, one row after the other (the kernel call is made per row); the parallel batch call in the kernel needs the shared read lock of L30 and comes after it. A filtered batch is not faster than single searches yet.

## R57: an independent audit of every lock and security control: 10 defects fixed, 11 items open (T098; `tests/test_lock_hunt.py`, `tests/test_security_hunt.py`, `docs/CONCURRENCY.md`, `SECURITY.md`)

Run by a subagent on Opus 5.5 at high effort with a written brief (lock inventory and order, every claim of `SECURITY.md` and the README against code and tests, defects fixed only with a test that fails on the old code). It read about 29 source files, found 13 locks and 4 lock-like mechanisms, found **no lock-order cycle**, found every lock released on every exception path, and checked about 30 documentation claims, of which 10 were false or unbacked. I applied its patch, re-ran lint and types (clean) and the 9 related test files (154 passed, 1 skipped), and read the diffs of `storage/lsm.py` and the collection-name code. Findings and file:line are in docs/audits/2026-12-16-lock-and-security-audit.md; the lock table, order and rules are in the new `docs/CONCURRENCY.md`.

**Fixed (17 new tests fail on the old code, 1 is a regression guard, 1 runs only on a case-insensitive filesystem and failed there on the old code):**
1. A collection name that differs only in case opened a second Collection on the same files on a case-insensitive filesystem (NTFS, APFS): acknowledged writes were lost on reopen, `drop_collection("M")` deleted `m`, and a principal's collection check for one spelling passed for the other. Now refused on every filesystem (`Database._spelling_clash`). *High.*
2. A Collection kept after its Database closed still wrote into the directory another Database held by then; a second `close()` rewrote the manifest (6 records became 0 on reopen) and `flush()` emptied the new holder's log. Now a closed store refuses every write. *High.*
3. Erasure raced promotion and left a copy of the erased record (`authority.py`: source read and copy lookup outside the lock). *High.*
4. A scoped erasure receipt showed the collection-wide sequence, snapshot and file counts of other tenants. *Medium.*
5. The `$regex` work budget was per pattern, not per query, and cached steps were charged on every row, so a legitimate prefix-scoped scan of about 1.25 to 5 million rows was refused. *Medium.*
6. Promotions were not charged to `write_records_per_minute` over HTTP or MCP. *Medium.*
7. `annex principal new` followed a symlink planted at `principals.json.tmp`. *Low.*
8. A transaction or snapshot dropped unclosed blocked vacuum for the life of the process. *Low.*
9. `Database.signing_key` set while a collection was opening left that collection serving unsigned certificates. *Low.*
10. `promote` and `supersede` raised `AssertionError` (HTTP 500) when an erasure landed between the write and the read-back. *Low.*

**Open, now in the limits register:** L31 verification and bundle export hold the collection lock while evaluating the certificate's own filter (any caller allowed to verify can stall every writer; not measured); L32 synchronous HTTP handlers share one worker pool, so requests waiting on one collection's lock can occupy every worker including `/health` (suspected); L33 to L35 kernel design remarks for the lock work (a search borrows the whole matrix while Python writes rows into it, outside Rust's aliasing rules; a poisoned graph mutex is taken over silently, so a half-updated graph keeps serving; waiting readers spin); L36 the data directory and its files are created with the process umask; L37 `prior_weight > 0` ranks a pool of up to 1,000 regardless of `max_k`; L38 deletes, erasures and `mark_used` are not charged as writes; L39 the signing key file's permissions are checked on POSIX only, symlinks are followed, and two servers creating it at once crash one; L40 collection names accept any Unicode letter and Windows device names (suspected); L9 extended: the bundle's `born` values and the verify report still show a scoped caller the collection-wide sequence.

**Documentation claims that were false or unbacked, now corrected:** "five tools" and "version 2" for MCP (eight tools, version 4); "the collection-wide sequence is no longer shown" to scoped callers (the receipt showed it; certificates, bundles and the verify report still do: L9); the regex budget "per query" (it was per pattern); "limits apply to library callers of ScopedCollection" (only the record quota does); the write rate missing promotions; "erasing the original erases copies" (not under a concurrent promotion); "validation errors never echo input" (true of 422 responses only); collection-name validation not covering case clashes; the key-file permission check being POSIX only. Authentication timing and the Docker fail-closed behaviour are backed by code and still have no test.

**Not verified:** the kernel was read, not built or run (its lock is being changed under L30); items L31 and L32 were not measured; macOS behaviour was inferred.

**Follow-up, L36 first half (T099):** the database root, each collection directory and each data directory are now created with mode 0700 (`config.PRIVATE_DIR`). `tests/test_private_dirs.py` fails with `PRIVATE_DIR = 0o777` (the old behaviour under umask 022: 0755 directories) and passes with 0o700; a second test pins that an existing directory is never chmod'ed. POSIX only. Still open in L36: file mode 0600 and a warning at open when the root is group- or world-readable.


## R58: searches share the graph (S1, L30; T100; `kernel/src/gate.rs`, `kernel/src/graph.rs`, `kernel/src/lib.rs`)

Written by a subagent on Opus 5.5 at high effort from a written brief (design: a reader/writer lock that serves a queued writer first; `Graph::search` takes `&self`; visited marks lent from a pool; the distance count is atomic; no thread blocks on the lock while it holds the interpreter lock). I read the diff in full, copied the three kernel files and the benchmark scripts into the tree, and ran the checks listed under *Verification*.

**Answers are unchanged:** `perf/rwlock-bit-identity-2026-12-16.txt`: the old and new kernel built from the same data give the same graph digest, the same build distance count, and for 500 searches in each of five modes (no filter, mask, callable, ACORN callable, ACORN mask), before and after removals, on 5,000 x 64 (l2) and 20,000 x 128 (cosine and l2) the same keys in the same order with the same f64 score bits; 8 threads searching at once equal the sequential results and count 8x the sequential distances. Last line: ALL SAME.

**Read scaling** (`perf/rwlock-scaling-ab-2026-12-16.txt`, 5 alternating rounds old/new x 2 repetitions, each run gated on the machine being under 0.5 busy cores for 3 seconds, the gate result is in the file; searches per second through the whole engine, median of 10):

| threads | old (Mutex) | new (shared lock) |
|---|---|---|
| 1 | 5,776 | 6,070 |
| 2 | 5,022 | 8,818 |
| 4 | 4,849 | 8,023 |
| 8 | 4,444 | 7,084 |

The old kernel falls as threads are added (the finding of R55); the new one rises to 1.45x at two threads and stays above one thread at eight. It does **not** scale to ten cores: about 80 of the 184 microseconds of an engine search are Python holding the interpreter lock (R55), so the ceiling with one search per call is about two to three threads. The lever for the rest is `search_many` (L41), where the kernel does the whole batch with the interpreter lock released.

**Latency** (`perf/rwlock-read-path-ab-2026-12-16.txt`, median of 5 rounds of p50 microseconds): idle vector 113.6 old, 113.2 new; idle text 217.9 and 217.0; idle hybrid 345.6 and 346.2, so one search alone costs the same. Beside a continuous writer: vector p50 4,541 old and 4,004 new (writer-bound: the writer's own lock hold dominates, and Python writes through the interpreter lock); text 1,056 and 1,043; hybrid 5,654 and 1,443. A writer still costs readers milliseconds on 10,000 documents; the lever is copy-on-write snapshots of the graph (L30 remains open for it).

**Build unchanged** (`perf/rwlock-build-ab-2026-12-16.txt`): 10 runs, one add digest, one bulk digest in all of them; one-thread add 6.27 s old, 5.81 s new (median; within drift), bulk on all threads 0.629 and 0.616 s.

**Not verified:** a search that calls back into Python while a writer is queued is covered by one short test only (`tests/test_native_graph.py::test_concurrent_searches_and_writes_do_not_collide`: three reader threads, callable and plain, against 300 inserts; the Rust tests in `kernel/src/gate.rs` cover readers overlapping and a writer not starved), with no long stress run; macOS and Windows kernels were not built with this change; in 8 of the 10 runs the 8-thread figure is below the 4-thread figure, so more threads than about four buy nothing here (16 hardware threads, 10 cores, with the interpreter lock the limit), it is a plateau and not a promise.

## R59: a snapshot search was emptied by newer copies of the query's vector (T101; `tests/test_snapshot_crowding.py`)

Found by chance: `tests/test_search_many.py::test_batches_beside_a_writer_never_fail_and_always_match_their_own_snapshot` failed one run in about five without the native kernel (after the lock change of R58, but the cause is older). A writer that keeps upserting a vector equal to a query adds new versions that an older snapshot cannot see. Copies of one vector link only to each other in the graph (every distance among them ties, so their neighbour lists fill with each other), so a walk that enters the clump cannot leave it, finds nothing visible and returns no hits. Reproduced deterministically (a snapshot, then 50 newer rows equal to the query, search at the snapshot): **0 hits instead of 5**, with and without the kernel; 50, 200 and 800 copies all gave 0. A snapshot is the promise that a reader sees one past state; the answer was wrong, not slow.

**Fix:** a short answer from the graph walk is not trusted: if it holds fewer than the depth asked and the view has more visible rows than it returned, the visible rows are scanned exactly (what the ACORN walk already did when it came up short). `search` and `search_many` share the rule. `tests/test_snapshot_crowding.py` (2 tests) fails on the old code with 0 hits and passes with and without the kernel; the flaky test passes 12 trials of 15 rounds each.

**Cost and what is left:** the exact scan is O(visible rows) and runs only when the walk was short, which on a healthy graph is rare; a hot loop of snapshot searches beside a writer that keeps cloning one vector pays it every time. The clump itself (identical vectors link only among themselves; the same holds for the live view when the copies are deleted or filtered out) is registered as L44. **Not measured:** how often the fallback fires on the committed workloads (not counted).


## R60: batch search on the kernel's threads (S2, L41; T106; `tests/test_kernel_batch_search.py`): faster than a loop, still behind hnswlib

Written by a subagent on Opus 5.5 at high effort from a written brief; the measurements below are its own idle-gated, alternating runs (5 rounds, every gate quiet, window 15:52:40 to 16:00:09 WSL clock, 2026-12-16), raw files committed: `perf/s2-search-many-vs-hnswlib-2026-12-16.txt`, `perf/s2-kernel-lock-ab-2026-12-16.txt`, `perf/s2-bit-identity-2026-12-16.txt`, `perf/rwlock-kernel-ab-first-version-2026-12-16.txt` (kept with its flaw: the writer ran out of keys inside the window). I have not re-run them. What I did re-run after merging the patch into the working tree (together with T099 to T105): cargo fmt, clippy `-D warnings`, 51 Rust tests, ruff and mypy clean, the Python suite with the kernel (2,150 passed, 10 skipped) and without it (2,041 passed, 119 skipped).

**What it is:** `HnswGraph.search_batch` takes the shared lock once, releases the interpreter lock once and runs the batch on `threads` kernel threads; each row is one ordinary graph search, so hits and f64 score bits are identical to single searches (54 checks over three graphs, before and after removals, three filter modes, three thread counts; all five search modes of the kernel unchanged against the old kernel). `Collection.search_many(..., threads=0)` makes that one call; hnswlib `knn_query(num_threads=)` passes it through. The T101 short-answer fallback is kept (visible keys listed once per batch).

**SIFT, first 100,000 base vectors, 10,000 queries, exact top-10, M=16, ef_construction=200**, queries per second, medians:

| ef | recall Annex / hnswlib | loop of `search()`, 1 thread | `search_many` 1 / 4 / 8 / 16 threads | hnswlib 1 / 4 / 8 / 16 threads | Annex / hnswlib |
|---|---|---|---|---|---|
| 16 | 0.898 / 0.873 | 12,535 | 23,799 / 53,849 / 57,923 / 59,199 | 43,894 / 142,927 / 186,810 / 188,762 | 0.54 to 0.31 |
| 32 | 0.965 / 0.955 | 10,371 | 16,280 / 41,417 / 43,153 / 41,420 | 26,426 / 92,518 / 116,041 / 112,445 | 0.62 to 0.37 |
| 64 | 0.9915 / 0.9887 | 6,781 | 10,404 / 28,561 / 31,236 / 30,745 | 15,423 / 52,646 / 68,165 / 68,583 | 0.67 to 0.45 |
| 128 | 0.9986 / 0.9979 | 4,638 | 6,170 / 18,486 / 19,806 / 19,823 | 8,690 / 30,542 / 39,901 / 38,741 | 0.71 to 0.51 |

**Verdict, stated plainly: `search_many` is 1.3 to 1.9x a loop of `search()` on one thread and 2.7 to 4.5x at four threads, but it is slower than hnswlib at every ef and thread count (0.31x to 0.71x of its queries per second).** Annex recall is slightly higher at every ef, so this is not a comparison at exactly equal recall. Build: Annex 6.56 s, hnswlib 2.31 s. The goal of docs/SPEED.md (faster than the C++ libraries) is not met.

**Why (the agent's diagnostic run, not in the raw file, so a lead and not a result):** the kernel alone at ef 64 reaches about 9.9k queries/s on one thread and 35.6k on 8 to 16 against hnswlib's 15.4k and 68.6k; the per-query gap is mostly canonical f64 distances that hnswlib does not compute; and `search_many` spends about 19 microseconds per query in serial Python (result building, `mvcc.version`, `_prepare`), which flattens it above 4 to 8 threads. Registered as L46.

**Kernel lock, old vs new** (kernel only, `rwlock_kernel_ab.py`, second version): searches per second at 1 / 2 / 4 / 8 threads, old 12,280 / 10,100 / 10,066 / 9,827, new 12,232 / 24,893 / 47,746 / 45,196. Beside a 5-second continuous writer the old kernel starves readers (8 searches finished, p50 283 ms, p99 1.16 s) and the new does not (4,067 finished, p50 0.79 ms, p99 8.8 ms), at 7% fewer writer keys per second. Idle p50 is 80 microseconds for both; p99 118 old, 140 new, and the new spread reaches 418.

**Also found and fixed:** every kernel function accepted a Fortran-ordered matrix and read its columns as rows (wrong distances, no error; confirmed on the old kernel with `canon_gather`); a matrix that is not C-contiguous is now refused. A panic under the write lock breaks the graph for good (L34 partly done: the collection does not yet rebuild its index on that error). A Rust stress test of callable searches, accessors, writers and plain readers (the interpreter lock played by a mutex) backs R58; a mutant whose read blocks while holding that mutex fails it in 2 s.

**Not verified:** deadlock freedom with the real interpreter lock; a worker panic through the real Python binding; Windows and macOS lock behaviour; CPU of waiting readers beside a running `add_batch`; a rebuild after the L34 refusal; the hnswlib version (no `__version__`); full SIFT 1M (100k used); the loop-of-search recall is over the first 2,000 queries.


## R61: a lossless 8-bit skip of exact distances in the layer-0 walk (S5, L43; T112; `kernel/src/lvq8.rs`, `kernel/src/lvq8_search.rs`, `kernel/S5-NOTES.md`): identical answers, 8 to 10% faster at 128 dimensions, about 20 to 30% at 384

Written by a subagent on Opus 5.5 at high effort from a written brief (not a copy of any library's method: the question was whether a stored error radius lets the walk skip an exact distance without changing any answer), and then checked by the owner session: its tests re-run, its benchmark re-run on an idle machine, its proof read for the claims below. The idea comes from the research pass of 2026-12-18 (`RESEARCH_PLAN_2026-12-18.md`, section 1; spike `SPIKE1_2026-12-18/` counted that 79 to 83% of layer-0 evaluations are rejections and that 72 to 78% of all evaluations could be skipped with 8-bit codes and a stored radius).

**What it is:** per row, an 8-bit code with a power-of-two step (so the reconstruction is exact in f64) and a stored, upward-rounded bound `eps >= ||x - x_hat||`; per query, an integer split of the query so the integer part of `q . x_hat` is exact in any summation order. When an expansion starts with the result set full, a neighbour whose lower bound on the canonical distance is at least the current worst is dropped before its exact distance is computed. The original loop rejects exactly those neighbours without changing any state (no heap, no filter call, the visited mark already set), so dropping them is a no-op; `distance_calls` still counts them so the Python differential tests compare equal. Cargo feature `s5`, off by default; traversal mode only (not ACORN, not the upper layers).

**Same answers:** the returned lists, their heap order, `distance_calls` and the filter-callback sequence equal `search_layer_core` on L2, cosine and dot, d = 1..128, ef = 1..128, All/Mask/Callback filters, deleted keys, awkward data (duplicates, constant rows, last-ulp neighbours, grid rows, huge dynamic range, one-outlier rows); every timed run checked 200/200 queries by `(key, f64 bits)` before timing.

**Soundness evidence, and its limit:** 126,000 adversarial (row, query) pairs per metric: a skip at `worst = next_up(canonical)` never fires; with every rounding allowance removed the same pairs give 8,075 unsound skips and the test fails (`margin-removed-demo.txt`). Removing only the gamma factors, or only the KAPPA/TAU term, is not caught (each covers the other on this data), so the proof needs both. The proof is by hand (`kernel/S5-NOTES.md`), not machine-checked, and nobody else has read it yet.

**Owner-session re-check:** `cargo fmt --check` clean, `cargo clippy --all-targets -D warnings` clean with and without the feature, `cargo test --release`: 51 passed / 2 ignored without the feature (as before the work), 62 passed / 4 ignored with it (own target directory, log in the session, not committed).

**Timing** (one core pinned with `taskset -c 3`, 200 queries per pass, 11 alternations, k = 10, M = 16, efConstruction = 200, us per query, medians; paired = median of per-alternation base/skip ratios; machine not idle-gated, drifting 5 to 10%):

| data | ef | skipped | subagent: base / skip (paired) | owner re-run, two runs: paired |
|---|---|---|---|---|
| clustered 19,800 x 128, L2 | 32 | 75% | 38.8 / 37.2 (1.06) | 1.065, 1.048 |
| | 64 | 75% | 62.5 / 58.2 (1.09) | 1.082, 1.099 |
| | 128 | 77% | 104.6 / 93.0 (1.13) | 1.105, 1.124 |
| bge-small 20,000 x 384, cosine | 32 | 73% | 89.0 / 68.6 (1.30) | 1.218, 1.183 |
| | 64 | 74% | 145.8 / 115.6 (1.31) | 1.214, 1.195 |
| | 128 | 73% | 266.9 / 204.2 (1.34) | 1.263, 1.309 |
| synthetic 200,000 x 128, L2 (subagent only) | 32 / 64 / 128 | 68 to 70% | 75.7 / 75.6, 98.0 / 91.2, 142.4 / 127.6 | (1.02, 1.08, 1.14) |

Raw logs: `benchmarks/experiments/s5/` (`clustered-run*`, `bge-run*`, `synth200k-run*` by the subagent; `clustered-verify1/2`, `bge-verify1/2` by the owner session, same driver `run_bench.sh` with its target directory swapped). **At ef 64 the skip is 8 to 10% faster at 128 dimensions (the brief's bar was 10%: met only at higher ef) and 20 to 31% faster at 384 dimensions, across both people's runs.** My re-run gave smaller 384-d gains than the subagent's (1.18 to 1.31 against 1.22 to 1.34), so the honest statement is "about 20 to 30%".

**Why so small at 128-d (the subagent's reading, consistent with its arm-C breakdown, not profiled):** the bound pass costs about 31 ns per candidate at 128-d and about 64 ns at 384-d, against exact distances of about 45 ns and 124 ns (worked back from the medians, not measured directly), so skipping three quarters of the exact distances nets about 7 to 9% at 128-d. Each candidate's code is still its own random memory access: the skip saves the other cache lines of the float32 row and the f64 arithmetic, not the first touch. A first version (bound inside `retain`, no prefetch) was slower or level (paired 0.67 to 1.03); prefetching the codes of all fresh neighbours and compacting without a branch is the only change made after seeing numbers, and both versions are recorded.

**Costs and what was not tested:** `d + 32` bytes of extra memory per row (+31% at 128-d, +27% at 384-d). Not tested: SIFT, 1M rows, a CPU without AVX2, several threads, the Python suite with the feature on, ACORN and the upper layers (no skip there). Registered as L47; L43 updated.

**Not a conclusion:** the gain is real and the results are identical, but a 128-d gain of about 9% for 31% more memory does not justify making it the default; at 384 dimensions it may. The decision needs SIFT, a 1M-row run and an independent read of the proof.


## R62: `recall_report` on real embeddings (L48; T111; `src/annex/recall.py`, `benchmarks/experiments/perf/recall_report_bge20k.py`)

The recall of ANNEX's graph search on 20,000 bge-small embeddings (384-d, cosine; the rows of `bge20k.f32` exported from the LongMemEval embedding set, 200 held-out queries drawn from the same file), default graph (M = 16, efConstruction = 200), k = 10, measured against the engine's certified exact answer on one snapshot. Interval: 95% percentile bootstrap over the 200 queries, 2,000 resamples, seed 1. Each report verified by `verify_recall_report` including the repeated measurement.

| ef | recall@10 | 95% interval | worst query | queries with full recall |
|---|---|---|---|---|
| 16 | 0.9530 | [0.9380, 0.9665] | 0.3 | 150 / 200 |
| 32 | 0.9815 | [0.9740, 0.9880] | 0.7 | 172 / 200 |
| 64 | 0.9955 | [0.9920, 0.9985] | 0.8 | 192 / 200 |
| 128 | 0.9980 | [0.9960, 0.9995] | 0.9 | 196 / 200 |

Each report also carries the graph coverage of its snapshot (T114): 20,000 of 20,000 visible rows reachable from the entry point, and the digest over them equals the certificate's scope digest. The reports were regenerated after that section was added; recall, intervals and per-query counts came out identical, as they must. Raw reports (per-query counts, query digest, snapshot, scope digest, coverage): `benchmarks/experiments/perf/recall-bge20k-ef{16,32,64,128}.json`. **Independent check:** `recall_report_bge20k_cross.py` recomputes the ground truth with a NumPy float64 brute force that uses no engine code and the approximate answer with a plain `search`; at ef 16 the per-query found counts equal the report's for all 200 queries (sum 1,906 of 2,000). Each report took 6.4 to 6.7 s (200 certified exact scans over 20,000 x 384 plus 200 graph searches), one run each, not timed for comparison.

**What this is not:** the recall of other queries (the interval resamples these 200), a comparison with any library, or a measurement of cost. The tail is the news the mean hides: at ef 64 the mean is 0.9955 yet the worst query found 8 of its 10 and 8 of 200 queries missed at least one. Unit tests: 35 (`tests/test_recall_report.py`, against a brute-force oracle written in the test, three mutants caught: ground truth taken from the approximate answer, summary not recomputed, report edited after signing) and 9 (`tests/test_cli_recall.py`).


## R63: does reciprocal-rank fusion rank the evidence below a single retriever? (L12; T115; `benchmarks/experiments/longmemeval/fusion_tax.py`)

The question comes from a 2026 paper on a "fusion tax" (IEEE Access, seven BEIR corpora, five dense encoders; read in full text on 2026-12-18 after this measurement was first written from its abstract). It defines the tax per query as the better of BM25 and dense nDCG@10 minus the fused nDCG@10, counted when strictly positive (its Section III-B), and reports two references: against the per-query oracle, interpolation (alpha 0.7) hurts 12.8 to 48% of queries and RRF 20 to 40%; against always-dense, which is what a practitioner can deploy, interpolation hurts 8 to 21% and RRF 15 to 33%, with RRF net negative against dense on five of the seven corpora. The 13 to 48% range quoted earlier in this repository's notes belongs to interpolation against the oracle, not to RRF. ANNEX's hybrid search is RRF, so it was asked of ANNEX's own labels: the harness of R19 (`lme.py`), the same 470 answerable LongMemEval-S questions (dataset SHA-256 `d6f21ea9...`), flat index, `BAAI/bge-small-en-v1.5`, one record per turn, with dense, BM25 and hybrid rankings scored per question. The embeddings come from the harness's own cache (`CachedEmbedder` reads it and raises on a miss, so no text can silently be embedded differently). Metrics as in R19 (checked against the benchmark's `eval_utils.py` in R19).

**The numbers reproduce R19.** Means over the 470 questions: session recall_any@5 dense 0.985, BM25 0.953, hybrid 0.987; @10 0.985 / 0.970 / 0.994; turn nDCG@10 0.647 / 0.638 / 0.677: R19's table, to three digits.

**Unweighted RRF (the default), counts of questions:**

| metric | mean dense / BM25 / hybrid | hybrid below dense | hybrid above dense | hybrid below the better of the two (that question) | equal |
|---|---|---|---|---|---|
| session recall_any@5 | 0.985 / 0.953 / 0.987 | 3 | 4 | 3 (0.6%) | 466 |
| session recall_any@10 | 0.985 / 0.970 / 0.994 | 1 | 5 | 2 (0.4%) | 467 |
| session nDCG@10 | 0.737 / 0.565 / **0.687** | **308 (65.5%)** | 134 | 333 (70.9%) | 27 |
| turn nDCG@10 | 0.647 / 0.638 / 0.677 | 109 (23.2%) | 188 | 198 (42.1%) | 209 |

At the resolution of recall_any (0 or 1) there is almost no tax: the evidence is inside the top 5 or 10 sessions about as often with hybrid as without. On session nDCG@10 there is one, and it is large: hybrid is 0.050 below dense (paired interval over questions [-0.062, -0.038]) and below it in every question type (knowledge-update 0.731 against 0.773, multi-session 0.706 / 0.766, single-session-assistant 0.882 / 0.915, single-session-preference 0.443 / 0.558, single-session-user 0.643 / 0.698, temporal-reasoning 0.637 / 0.672). On turn nDCG@10 the same hybrid is above dense (+0.030, [+0.006, +0.053]). So whether RRF "taxes" ANNEX depends on the unit scored: it does at session level and not at turn level. Counted the paper's way (strictly below), ANNEX's RRF is below the better single retriever on 70.9% of questions by session nDCG@10 and below dense alone on 65.5%, against the paper's 20 to 40% and 15 to 33% for RRF on BEIR; turn nDCG@10 gives 42.1% and 23.2% (many ties); recall_any gives 0.4 to 0.6%. These are different corpora, a different unit (a session is a set of turns, scored after widening the cut-off until k distinct sessions are covered) and one embedder, so the numbers say that the tax exists here and is at least as large, not that the paper's range is reproduced.

**A weight toward dense removes the session-level loss** (the engine's `weights=(dense, lexical)`, which the scoped layer does not expose, so the script injects it at `Collection.search`; the unit weights reproduce the default exactly):

| weights dense:lexical | session nDCG@10 | hybrid minus dense, paired [95%] | turn nDCG@10 | hybrid minus dense, paired [95%] | session recall_any@10 |
|---|---|---|---|---|---|
| dense alone | 0.7369 | 0 | 0.6472 | 0 | 0.9851 |
| 1:1 (default) | 0.6869 | -0.0500 [-0.0616, -0.0382] | 0.6770 | +0.0298 [+0.0061, +0.0531] | 0.9936 |
| 2:1 | 0.7276 | -0.0093 [-0.0167, -0.0014] | 0.6791 | +0.0319 [+0.0133, +0.0504] | 0.9957 |
| 3:1 | 0.7410 | +0.0041 [-0.0019, +0.0099] | 0.6814 | +0.0342 [+0.0177, +0.0498] | 0.9936 |
| 5:1 | 0.7461 | +0.0092 [+0.0053, +0.0135] | 0.6707 | +0.0235 [+0.0107, +0.0366] | 0.9894 |
| 1:2 | 0.6528 | | 0.6777 | | 0.9936 |

Raw per-question scores and the counts: `benchmarks/experiments/longmemeval/fusion-tax-bge-small*.json` (`-w2-1`, `-w3-1`, `-w5-1`, `-w1-2`); tables from `fusion_tax_table.py`, `fusion_tax_paired.py`. Interval: 4,000 resamples of the questions, seed 0.

**What this does not show.** The weights were swept on the same 470 questions they are scored on, so the picture "about 3:1 to 5:1 toward dense is better here" is a hypothesis to test on held-out questions and a second embedder, not a tuned default; five weightings were tried and the best was not chosen by a held-out set. One embedder, one dataset, one metric family. The cause was not investigated (a guess, untested: session-level scoring widens the cut-off until k distinct sessions are covered, which rewards rankings that spread across sessions). The default is unchanged. Registered in L12.

### R61 addendum: independent soundness review of S5 (Opus 5.5, high effort, a fresh agent that had not seen the author's reasoning), and a defect it found

The review was asked to break the claim, not to confirm it (brief in the session record; a first attempt on Fable 5.2 failed to start because the account has no credits for it, so the review ran on Opus 5.5). It re-derived each step of `kernel/S5-NOTES.md` from `lvq8.rs`, built its own adversarial generators (different random source), ran the author's tests, and wrote differential searches. What it reported, and what I checked myself:

- **Author's suite on its copy:** 62 passed, 4 ignored (mine: the same counts, R61).
- **Bound soundness, its own generators:** 3 seeds of 558,915 (row, query, metric) pairs over 36 dimensions from 1 to 65,536 (exact power-of-two grids, rows nudged by a few ulps, subnormal and f32::MAX rows, constant, zero and one-hot rows, queries on grid points and at 7 scales from 1e-44 to 3e38), worst values at the canonical distance, one and two ulps above it and 1e-15 and 1e-12 above: **0 unsound skips**, about 53,000 skipping at exactly worst = canonical. Exact rational check (Python Fractions) that the canonical f64 sum is at least F times the exact squared distance, 212 cases up to d = 4096: at most 10% of the allowance used. Every step of the proof held for finite inputs; the integer dot cannot overflow for any d up to 2^20.
- **Differential search against `search_layer_core`:** 15,120 random layers (d 1 to 4096, duplicate and self-loop adjacency, deleted keys, three filter kinds, ef 1 to 50, a query equal to a row, rows with norms to 3e38) and the public `Graph::search` against `search_lvq8` at d 129, 257, 768, 2048: lists, `distance_calls` and callback order identical, 236,519 and 10,706 skips taken.
- **How strong its tests were:** with every allowance removed 36,713 unsound skips; with only the gamma factors removed (KAPPA kept) 742; with KAPPA, TAU or the directed rounding removed, none. So no test of mine, the author's or the reviewer's shows that KAPPA, TAU or the directed rounding are needed; for those the proof is the only support.
- **Defect (reproduced by me):** a matrix holding a NaN, or an infinity under cosine or dot (inf times 0 is NaN), made the skipping search return a different answer. L2, d = 1, q = [-7], rows [6, -8, NaN, -5], ef = 1: plain `[(4.0, 3)]`, skipping `[(NaN, 2)]`. The bad row itself never skipped, as the notes said, but its NaN distance was pushed into the result set, the pop removed a finite maximum and `worst` became NaN, so every later neighbour passed `dd >= NaN == false`, including one the skip had correctly dropped against the earlier worst. The engine's Python ingestion rejects NaN and infinity (`validate_vector`, `coerce_vectors`; I did not audit every path), but the kernel itself does not, and 3 of 1,000 searches differed through the public API on a matrix with three NaN rows.
- **Fix:** `Lvq8` records whether every value of the matrix is finite and `skip` is false for every row of one that is not. Two new tests (`a_nan_row_anywhere_switches_the_skip_off_for_the_whole_matrix`, the reviewer's reproducer; `an_infinite_row_switches_the_skip_off_for_cosine_and_dot`, 120,000 random small cases) **fail with the guard removed and pass with it**. With the fix: `cargo fmt --check`, `clippy -D warnings` (default and `s5`) clean; `cargo test --release` 51 passed and 2 ignored (default), 64 passed and 4 ignored (`--features s5`).
- **Not checked by the review or by me:** AVX-512, non-x86 and the scalar gather path inside a search (the machine takes AVX2); every Python ingestion path; `search_lvq8` does not verify that the codes belong to the data passed (a code left stale by an overwrite would skip unsoundly) and always uses the plain layer walk, so it is not a drop-in for the ACORN path. These are registered in L47. The speed figures of R61 were measured before the fix; the added check is one boolean test per skip attempt and was not re-timed.

### R63 addendum: the weight chosen on held-out questions (`fusion_tax_heldout.py`, `fusion-tax-heldout.txt`)

The same 470 questions, now with the weight chosen on training folds and scored on questions it never saw: stratified 5-fold over the six question types, repeated 200 times with seed 0, choosing among 1:1, 2:1, 3:1 and 5:1 by the sum of session and turn nDCG@10 on the training folds. Read from the per-question scores of R63; no retrieval was re-run. Held-out means: dense alone session 0.7369, turn 0.6472; unweighted 1:1 session 0.6869, turn 0.6770; **chosen weight session 0.7410, turn 0.6811**. The training folds chose 3:1 in 993 of 1,000 folds and 5:1 in 7, so the choice is stable on this data. Held-out chosen minus dense: session +0.0041 (a tie: the paired interval of R63 for 3:1 is [-0.0019, +0.0099]), turn +0.0340 (clear); chosen minus 1:1: session +0.0541, turn +0.0041.

What this does and does not show: the folds are of one dataset and one embedder (bge-small), questions of one benchmark, so it removes the overfitting of picking a weight on the questions it is scored on, and nothing else. It does not show the same weight is right for another embedder, a stronger dense model or another corpus; at such a point the lexical stage may deserve more weight. The default of `weights=(1, 1)` is unchanged: moving it changes every hybrid result and every hybrid certificate's definition, which is the owner's decision (L12).

## R64: one norm instead of three in `Collection._prepare` (S3 part, L42; T116; `benchmarks/experiments/perf/prepare_ab.py`, `prepare-ab-2026-12-18.txt`): bit-identical output, 1.3x faster for vectors that are not unit length, no measurable change for vectors that already are

`_prepare` ran the norm of a cosine vector three times (the zero-and-range check, the unit test in float64, and the normaliser) and copied the vector to float64 twice. `checked_norm` now checks once and hands the float32 norm array to the normaliser (`normalize_checked`), and the float64 copy is made once. The norm stays an array of the vector's dtype: a float64 scalar in its place makes a float32 query float64 (the dtype trap the S3 note in `docs/SPEED.md` records).

Correctness: `tests/test_prepare_fused.py` compares the engine's `_prepare` with a frozen copy of the old logic, bit and dtype and shape, and the message of every refusal, over 400 random vectors per metric (scales 1e-6 to 1e6), 300 vectors at seven points around the unit tolerance (1 +- 2e-7, +-2.4e-7, +-2.5e-7, 3e-7) and the refused cases (zero, below the floor, overflowing norm, squares overflowing or underflowing). Two mutants fail it: dividing by a float64 scalar, and removing the overflow check. Mypy and ruff clean.

Timing (alternating rounds, 11 rounds of 20,000 calls, `taskset` on one core, per-call microseconds, medians; the machine was shared with reading agents, so the unit-length rows swing widely):

| dim | input | old | new | old/new median (min, max over rounds) |
|---|---|---|---|---|
| 64 | not unit length | 10.17 | 7.78 | 1.301 (1.125, 1.406) |
| 64 | already unit | 8.13 | 7.40 | 1.066 (0.689, 1.242) |
| 384 | not unit length | 12.26 | 9.27 | 1.326 (1.228, 1.512) |
| 384 | already unit | 8.42 | 8.55 | 0.985 (0.694, 1.852) |

So the gain is 2.4 to 3.0 microseconds on the path that normalises, and none that can be told from noise on the path that does not (embedding models mostly emit unit vectors, so that is the usual case). One engine search is about 184 microseconds (R55), so this is about 1% of a call for a non-unit query. It does not move the S3 target (1.7x to 1.2x of the bare kernel); `_to_hit` and the planner wrapper are the larger shares (`docs/SPEED.md`) and were not touched.

## R65: flat graph (every node on layer 0) against the hierarchy, bge-small 20,000 x 384, cosine (research plan step 2, from "Down with the Hierarchy"; T117; `benchmarks/experiments/perf/flat_vs_hier.py`, `flat-vs-hier-bge20k.txt`, `.json`): the same recall and the same build time; nothing to gain at this size

Both graphs are built by the native backend from the same 20,000 rows in the same order with M = 16, ef_construction = 200 and seed 42; the flat one sets `level_multiplier` to 1e-9 so every drawn level is 0 (`levels` 1 against 5, average layer-0 degree 25.3215 against 25.3218). Recall@10 is the signed recall report of R62 against the certified exact answer (200 held-out queries, seed 1); time is 200 single-thread `search` calls per round, 7 rounds alternating the order, one pinned core, medians; distance calls are the kernel's counter per query.

| ef | recall hierarchy | recall flat | us per query hierarchy | flat | flat / hierarchy | distance calls hierarchy | flat |
|---|---|---|---|---|---|---|---|
| 16 | 0.9530 | 0.9515 | 139.8 | 124.2 | 0.889 | 405 | 404 |
| 32 | 0.9815 | 0.9815 | 204.8 | 212.5 | 1.038 | 619 | 614 |
| 64 | 0.9955 | 0.9960 | 270.4 | 254.5 | 0.941 | 1,008 | 995 |
| 128 | 0.9980 | 0.9980 | 433.6 | 411.9 | 0.950 | 1,671 | 1,649 |

Build: 11.5 s hierarchy, 11.7 s flat. Reading: the claim that a flat graph matches the hierarchy on high-dimensional data holds here (recall equal to within 0.0015, 1 to 2% fewer distance evaluations at ef 32 to 128). The time column swings from 0.89 to 1.04 and does not order the two (other jobs were running on the machine, readers of the research notes), so no speed difference is claimed. The graph's resident memory (`memory_bytes`) is reported equal by the engine, which means the figure does not count the upper layers separately; the saving would be about 1/16 of the nodes' adjacency lists. What a flat graph would still buy ANNEX, and this run does not measure, is a simpler certified transcript (one layer, no descent) and the removal of the level draw from the build's determinism contract. Scope: one dataset, one embedding model, 20,000 rows, the native backend, M = 16; not run at 1M rows, on low-dimensional data (where the paper says hubs matter less) or with filters. The default is unchanged.

## R66: filtered search on real embeddings, recall and chosen plan by selectivity (ACORN, JAG; T118; `benchmarks/experiments/perf/filtered_recall_bge20k.py`, `filtered-recall-bge20k.txt`, `.json`): recall 0.9975 or better in every case, because the planner scans exactly below about 20% selectivity; the price is time, not recall

bge-small 20,000 x 384 cosine, 200 held-out queries, k = 10, native graph, M = 16. Two integer attributes in [0, 1000): `s`, independent of the vectors; `p`, the percentile of the row's projection on the first principal direction (a filter `p < N` selects a region of the space, so for a query inside it the filter agrees with similarity and for one far from it the filter fights similarity). Filter `{attr: {"$lt": N}}`, selectivity N/1000. Recall is the signed report of R62 under the same filter, against the certified exact answer; the plan is read from each result.

| selectivity | rows matching | plan chosen (ef 64, 200 queries) | recall@10 ef 64 (attribute s / p) | at ef 128 (s / p) |
|---|---|---|---|---|
| 0.5 | 10,000 | graph, filtered walk | 0.9975 / 0.9980 (worst query 0.9 / 0.8) | 0.9985 / 0.9990 (plan: graph) |
| 0.2 | 4,000 | graph, filtered walk at ef 64; exact scan at ef 128 | 0.9985 / 0.9995 | 1.0000 / 1.0000 (exact scan) |
| 0.1 and below (0.05, 0.02, 0.01, 0.001) | 2,000 down to 20 | exact scan, all 200 queries | 1.0000 | 1.0000 |

Intervals (95%, over the 200 queries) are [0.9950, 0.9995] at the lowest recall cell and [1.0000, 1.0000] where the plan is an exact scan (exact by construction). No attribute-correlation effect shows at these selectivities: the walk's recall is as high with `p` (correlated with the space) as with `s`. The graph is used only at selectivities where the filtered walk is cheaper than a scan by the planner's cost model, and there it measured well.

Time per query (microseconds, one pinned core, 200 queries once per cell; the machine was shared with reading agents, so only the order of magnitude is claimed): filtered graph walks (selectivity 0.5, and 0.2 at ef 64) took 740 to 4,040 (one cell, `p` at 0.2, is 4,040; its neighbours are 1,290 to 1,680), scans at 0.2 and 0.1 took 1,080 to 2,430, scans at 0.05 and below took 130 to 540, against about 270 for an unfiltered graph query at ef 64 (R65). So a filtered query at 10 to 50% selectivity costs roughly 3 to 15 times an unfiltered one here, with wide scatter, and the exact scan, which is what keeps recall at 1.0 in the middle range, is where the time goes.

Scope and what this does not show: one dataset and one embedding model; one filter clause on one integer attribute (no `$or`, `$not`, several attributes or text); the native graph; ef 64 and 128; N = 20,000. A scan costs linearly in the rows the filter keeps, so at 1M rows a 10% filter is a scan of 100,000 rows and the 1 to 2 millisecond figures above become tens of milliseconds; that case was not run (registered as L52). Findings of the graph readers that this run does not test: ACORN's own numbers are for an unpruned layer 0 while ANNEX's graph is pruned (ACORN section 5.3, Fig. 12) and no row here compares the two.

## R67: recall and reachability under 20 cycles of erase-and-reinsert of 5% of the rows, bge-small 20,000 x 384, cosine (graph reader finding 1; T119; `benchmarks/experiments/perf/churn_recall_bge20k.py`, `churn-recall-bge20k.txt`, `.json`): recall does not drift measurably, but one row became unreachable at cycle 14 and stayed so

Each cycle erases a random 1,000 rows with `erase_many` (the nodes leave the graph) and writes the same 1,000 vectors back under the same ids, so the exact answers never change and any change in recall is the graph's. After each cycle: signed recall@10 at ef 64 against the certified exact answer (200 held-out queries, seed 1), the coverage check of R62 (rows reachable from the entry point on layer 0), the average layer-0 degree and the distance calls per query. Native graph, M = 16, one pinned core.

- Recall@10: 0.9955 [0.9920, 0.9985] before any churn; between 0.9915 and 0.9965 in every later cycle (mean 0.9944 over cycles 1 to 20); 0.9945 [0.9910, 0.9975] after cycle 20. The lowest point, cycle 13, is 0.9915 [0.9865, 0.9955]; its interval overlaps the one before churn, and recall returned to 0.9945 by cycle 20. Queries with full recall: 192 of 200 before, 185 to 194 after. So this run shows no drift that its resolution can see; it is one seed, one dataset, 20 cycles, random 5% erasures.
- Distance calls per query: 1,008 before, 955 to 1,025 after (down 5% by cycle 20, which goes with the degree change below).
- Average layer-0 degree: 25.32 before, 28.86 after cycle 1, 30.7 from cycle 4 on and flat to cycle 20. The step is the build path, not a drift over cycles: the first build is `upsert_many` through the bulk builder, the reinsertions are smaller batches, and R51 already records that the one-at-a-time graph differs from the batch graph. I did not isolate this, and I have not shown that the higher degree is harmless beyond the recall figures above.
- **Reachability: 20,000 of 20,000 rows through cycle 13; 19,999 of 20,000 from cycle 14 to cycle 20.** The coverage check names no row missing from the graph (missing = 0) but counts one visible row that no walk from the entry point reaches on layer 0 (it still appears in exact scans and certificates). Such a row can never be returned by the graph search, whatever the ef; it costs recall only for queries whose answer includes it. I did not record which row it is, whether it was one of the erased-and-reinserted rows, or whether it stayed the same row from cycle to cycle (the run stores counts, not ids); that is the first thing to find. The cost on this run is bounded by what the recall column shows after cycle 14 (0.9920 to 0.9945), which is not separable from the earlier cycles.

**Which row (second run, same seed, coverage only: `churn_find_unreachable.py`, `churn-find-unreachable.txt`, `.json`; it reproduces the cycle-14 onset exactly):** document `r4092` (key 4092), from cycle 14 to cycle 20. It was never erased or reinserted in any cycle (`erased_and_reinserted_in_cycles` is empty), it is on layer 0 only, it has 32 outgoing links and 0 incoming links from any other node. So the cause is on the neighbours' side: when an erased row is detached, every node that linked to it has its links re-selected with the insertion heuristic (`detach` in `kernel/src/graph.rs`, a port of `_detach`), and a re-selection can drop an existing link to a node that has no other inbound link. The entry point changed at cycle 8 (13074 to 4350, when the previous one was erased); that is not the cause of this row (it was reachable until cycle 13). Whether ordinary inserts can orphan a row the same way, without any erasure, is a hypothesis I have not tested (the fresh 20,000-row build had no unreachable row).

Scope: one dataset, one embedding model, one churn seed, 5% per cycle; the graph is never rebuilt; no deletions without reinsertion; not run on the pure-Python graph, at 1M rows, or with filters. The graph papers' prediction (FreshDiskANN Fig. 3) is that the repair prune rule decides whether recall drifts under churn; this run does not vary the rule, so it neither confirms nor refutes that.

## R68: repairing unreachable rows by reinsertion (`repair_graph`, T120, L53; `benchmarks/experiments/perf/churn_repair_bge20k.py`, `repair_sweep.py`, `churn-repair-bge20k.txt`, `.json`, `repair-sweep.json`): it fixes the churn case and all but one small case, and it is not guaranteed

`repair_graph` inserts again every visible row no layer-0 walk reaches, for up to 5 rounds, through `relink`, which detaches the node and rebuilds its links from the vector already stored without writing the store (the first version called `add` again; see the review addendum below, which the figures here were re-run after).

- **The R67 damage.** Replaying the same 20 cycles: before, 19,999 of 20,000 reachable (`r4092`); the call took 0.14 s, 1 round, 1 reinsertion; after, 20,000 of 20,000. The certificate scope digest is identical before and after; recall@10 at ef 64 is 0.9945 [0.9910, 0.9975] both times (none of the 200 queries' answers is affected, so this run cannot show a recall gain). On the already covered graph the call took 0.07 s, which is the walk itself. One timing each, one pinned core.
- **Small graphs** (6 shapes, n 12 to 200, m 2 to 4, 150 seeds each, 900 graphs). Fresh builds, no erasure: 149 of 900 had an unreachable row; 146 were fixed in 1 round, 1 in 2, 1 in 3, and **1 was not fixed** (n 40, m 2, seed 80, row `d38`: still unreachable after 100 rounds). After erasing rows from the repaired graphs: 23 of 900 had one, all fixed in 1 round.
- **So there is no guarantee.** A neighbour-selection rule that rejects a back-link once rejects it again for the same neighbourhood; the call reports such rows in `remaining`. A guarantee needs a forced link, which means a new operation in both graph backends (not built).

Scope: m = 2 to 4 is far below the default M = 16; no build at M = 16 had an unreachable row here except through churn (one seed, one dataset). The repair lasts for the life of the process: a reopen rebuilds the graph from the store. It draws new node levels from the index's generator, so later inserts build a different graph than without it; that is why it is an explicit call.

### R68 addendum: independent review (Opus 5.5) and what it changed

Held, on exact (`float32`) collections: vector bytes, versions, certified answers and certificates unchanged over 120 graphs per backend and three metrics; 45 s per backend of concurrent searches, writes, erasures and forced repairs with no wrong certified top-1 and no erased row returned.

Found and fixed, each with a test that failed first:
- On a codes-only PQ collection the first version re-encoded the decoded vector and could change stored codes (150 of 150 rows on tightly clustered data) and therefore exact answers. Repair now never writes the vector store.
- In the Python graph a failure between detaching and inserting left the row out of the graph, and the next repair reported nothing to do. Repair now covers rows that are not nodes at all.
- A fresh codes-only PQ collection refused its second write and failed any search until reopened (older than this work): reads ignored the pending copies held until the quantiser trains. Fixed as T121.

Found and not fixed:
- On m = 2 graphs under churn, reinsertion cut off a row that had been reachable in 14 of 120 graphs, and 40 of 120 still had rows in `remaining`; "all but one" above is a statement about the sweep's graphs, not about churned m = 2 graphs. The number of cut-off rows never rose, and `remaining` lists them.
- Rows only an open snapshot still sees are neither repaired nor reported.
- A `KeyboardInterrupt` at the wrong line of `Collection._rewriting` (existing code, shared with erasure and rebuild) can leave the rewrite depth or epoch inconsistent (L54; fixed afterwards as T122, with a test that interrupts every line).
- `repair_graph` is refused only for a broken collection; there is no separate read-only or follower state on a `Collection`.
- Not checked by the review: authority-scoped callers, hybrid search and rebuild racing a repair, PQ under concurrency, real memory exhaustion, multi-node replication, lock hold time on large collections.

## R69: the lossless 8-bit skip wired into the engine (T123, L43, L47; `ANNEX_S5=1` with a kernel built with `--features s5`; `benchmarks/experiments/perf/s5_engine_ab.py`, `s5-engine-ab.json`/`.txt`, `s5-engine-ab-2.json`/`.txt`): identical answers, about 1.1 to 1.4x the query speed at 384 dimensions, nothing measurable at 128

The graph now keeps its own codes: built when the index is created, updated by `add` and `add_batch`, wiped by `purge`, and dropped (never silently kept) when a write or an erasure fails. Off by default.

| data (20,000 rows) | paired speed-up, run 1 | run 2 | exact distances skipped |
|---|---|---|---|
| bge-small 384-d, cosine | 1.14x to 1.38x | 1.16x to 1.36x | 63 to 69% (of 619 to 1,671 evaluations a query) |
| clustered 128-d, L2 | 0.93x to 1.05x | 0.91x to 1.15x | 29 to 47% |

`search` and `search_many`, ef 32, 64 and 128; alternating on/off runs; every answer identical. The machine was unsteady (single ratios ran from 0.37 to 2.7 within a condition, and absolute times are not comparable across rows), so only the medians of paired ratios mean anything and no single cell is precise. Not measured: SIFT, 1M rows, the book's embedding sets, several threads.

Cost: the codes add d + 32 bytes a row (R61).

### R69 addendum: independent review (Opus 5.5)

It could not make a coded search differ from an uncoded one through `Collection` (7.0 million kernel comparisons, about 26,000 collection-level cases, 2,839 checks under concurrent writes, more than 5,000 injected interrupts).

Found and fixed, each with a test: a graph lock left broken by a panic kept the codes while the erasure still reported itself verified; a kernel panic was hidden behind "graph is broken".

Found and not fixed (in L47): overwriting an existing key directly on the index class (not reachable through `Collection`, which always uses new keys) has a window where a concurrent search reads the old code; a rejected direct `add` (wrong width) turns the codes off for that index's life; NaN rows fed straight to the index class panic the kernel's result sort, with or without codes (`Collection` refuses NaN). Not examined by the review: the bound's proof, fuzzing with non-finite values, replication faults, CPUs without AVX2, large data.

## R70: rejected design for derived erasure, direct links walked at erase time (T125, L55; review by Opus 5.5 at high effort)

The first draft stored on each derived record its direct sources and the version stamp of each, and an erasure walked
those links through every stored version. Its own tests and a randomised model test passed. An independent review
broke it with scripts:

- A link lived only inside the content it described. Once a record in the middle was deleted or rewritten and then
  vacuumed, compacted or reopened, the chain was cut, and a summary of a summary survived an erasure that reported
  `verified`. Two replicas, one restarted, disagreed.
- A restored backup applied the journaled ids but not the links, so derived data came back, and an innocent earlier
  record that shared a cascaded id was dropped.
- A client could filter on the link fields and read, character by character, ids in scopes it could not read.
- A link took the version current at write time, not the one the writer had read.

Replaced by storing the whole ancestry on each record at write time, so an erasure is one intersection test per stored
version and depends on nothing in between. The price is the ids carried by each record (at most 10,000) and possible
over-erasure when a source is named without the version read. The review's scripts no longer find a survivor or the
leak; its model test, with batches, ran 191 random histories with no survivor, leftover byte, error or unverified
receipt. No timing was done.

### R70 addendum: the replacement, reviewed again (same reviewer)

No survivor and no over-erasure in 405 live erasures and 488 restores without a crash. With crashes and a hostile
caller it found: recovery journaled the cascaded ids, so a later open erased older innocent records that had shared
one; a crash in a restore left the erased record readable for good (the second half predates this work); a rolling
summary written twice in one batch lost its ancestry; one batch could cost minutes of lock time and gigabytes; a
damaged use log stopped the collection opening. All are fixed, each with a test that failed first except the
restore crashes at two of three points, which were already safe. Left open by choice and recorded in L56: an
unversioned link can be steered by whoever rewrites a shared source.
