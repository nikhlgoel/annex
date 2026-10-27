# Feasibility experiments for the PROVE framework

Models and microbenchmarks, not engine code. They test what the framework's bets depend on before the
engine is rebuilt. Data: ann-benchmarks HDF5 (SIFT-128, GloVe-100) and BEIR (SciFact, NFCorpus, Quora)
encoded with `BAAI/bge-small-en-v1.5` (384-d) by `encode_beir.py`; none of it is committed.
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
