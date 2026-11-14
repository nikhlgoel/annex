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
- TLC was not run: Maven Central rate-limited the download (HTTP 429) on both attempts. The explicit-state
  Python checkers are the checked artefacts.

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

# Round 6: erasure end to end, the remaining checks, and the book (2026-10-27)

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
| TLA+ | `docs/framework/tla/EdgeSync.tla` restates the sync model with four configurations. TLC was downloaded but its execution was blocked by the session's permission policy, so it has **not been run** |

All 37 new tests (20 erasure, 17 interfaces) fail on the engine before this round. Full suite: 340 passed.

## R6-B: the book

Ten chapters added (PROVE, proofs, the tuner, determinism, memory semantics, erasure, edge sync, attacks,
defects, checking), with diagrams and charts drawn from the result files by `scripts/book_charts.py`
(palette validated for colour-vision deficiency on the paper colour). Building them exposed a reader bug:
in single-page mode (phones, narrow windows) **every odd page was blank**, because the back face kept its
180° rotation after the slide animation. `check_book.js` measured overflow but not visibility; it now
checks that each page is what the reader sees, and that no code block or SVG label is cut off.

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
  descriptors as canonical JSON (`b40780b7...b4ecf` at this version). `tools/list` returns the same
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
The unindexed `$or` filter stays slow because every version still meets the predicate; it is open.

**A defect found in review: stored metadata was aliased.** The engine kept the caller's dict. A caller that
changed its dict after a write changed nested values of the stored record in memory. Worse, changing the
metadata of a *returned hit* changed the stored record itself and left the payload index stale: a record
written with `g = 1` stopped matching `filter g = 1` after a reader set `hit.metadata["g"] = 7`. The disk
was untouched, so memory and disk disagreed until the next restart. **Fix:** the engine keeps its own copy at
write (the JSON round trip that recovery would read) and returns copies. Regression test in
`tests/test_fast_paths.py` (`test_stored_metadata_is_not_aliased_with_callers_or_hits`).

**Two measurements that motivate the next step** (findings, work in progress, no result claimed):
- NumPy's matrix-vector product through OpenBLAS with all cores took **7,881 us** for 20,000 x 128 on a
  4-core machine with one busy core, against **205-369 us** with one or two BLAS threads.
- With the optional Rust kernel installed, the same query and vector gave **different float32 score bits**
  depending on the code path: 14 of 40 L2 scores and 31 of 40 cosine scores, because small candidate sets
  used Rust and large ones NumPy. Scores that differ in the last bits can reorder near ties.

The planned fix is one canonical score definition (float64, index order) with the fast pass used only as a
bound, as in the proof-scan prototype. In progress.

Full suite after these rounds: 823 passed, 27 skipped.
