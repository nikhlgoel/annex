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
