# Feasibility experiments for the PROVE framework

NumPy models, not engine code. They measure what the framework's bets depend on, before any
engine code is written. Data: ann-benchmarks HDF5 files (not committed). Run on 2026-10-27.
k = 10 throughout; "refine" means the vector's lower bound does not exclude it, so its next
bit plane (or the float32 original) must be read to decide.

## H1: bit-plane lower bounds can certify the exact top-10 cheaply

`h1_bit_bounds.py`, `h1b_cells_and_bytes.py`, `h1c_scale_1m.py`. Each dimension is cut into
cells; reading the first p bits of a vector bounds every coordinate to a cell, which gives a
guaranteed lower bound on its distance to the query. A vector whose lower bound exceeds the
true 10th-nearest distance can never be in the answer.

Fraction of the collection that must be refined, by bits read per dimension:

| Dataset | Cells | 1 bit | 2 bits | 3 bits | 4 bits | 5 bits |
|---|---|---|---|---|---|---|
| SIFT 100k (L2) | uniform | 49.1% | 13.3% | 1.60% | 0.23% | 0.06% |
| SIFT 100k (L2) | quantile | 36.7% | 13.1% | 1.95% | 0.28% | 0.07% |
| GloVe-100 100k (angular) | uniform | 99.7% | 95.6% | 49.4% | 5.00% | 0.39% |
| GloVe-100 100k (angular) | quantile | 99.5% | 74.9% | 11.6% | 0.93% | 0.14% |
| SIFT 1M (L2) | quantile | | 9.4% | 0.82% | 0.070% | |

Progressive cost (read 2 bits for all, one more plane only for survivors, float32 only for the last
survivors): 3.5 MB per query on SIFT 100k against 51.2 MB for a float32 scan (14.7x less); 3.65 MB
against 40 MB on GloVe (11.0x less) with quantile cells. A random rotation made bounds *looser* with
uniform cells (SIFT 4 bits: 0.87% vs 0.23%). The refined fraction falls as n grows (0.28% to 0.07%
at 4 bits from 100k to 1M), because the 10th-nearest distance shrinks.

**Verdict: holds.** An exact, proven top-10 needs about one tenth of the memory traffic of brute force.

## H2: partition bounds can skip whole regions

`h2_partition_bounds.py`. k-means partitions with ball and bounding-box lower bounds; fraction of
vectors in partitions that cannot be ruled out at the exact 10th-nearest distance:

| Dataset | 256 partitions | 1024 partitions |
|---|---|---|
| SIFT 100k | 77.0% | 61.1% |
| GloVe-100 100k | 100% | 100% |

**Verdict: fails.** In 100+ dimensions, region-level bounds are too loose to prune (the curse of
dimensionality). A proof must come from per-vector bounds, so proven search is linear in the number
of vectors in scope, and its speed comes from reading few bytes per vector, not from skipping vectors.
