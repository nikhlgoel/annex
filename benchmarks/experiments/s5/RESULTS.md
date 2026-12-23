# S5 (limit L43): lossless 8-bit skip in the layer-0 beam search - results, 2026-12-18

Status: prototype, cargo feature `s5` (off by default), nothing committed. Code and proof: `kernel/src/lvq8.rs`,
`kernel/src/lvq8_search.rs`, `kernel/S5-NOTES.md`. Logs in this folder; every number below is in one of them
(`python3 summarise.py <log>` prints the paired ratios).

## Verdict

**The kill condition is met on one dataset and missed on the other.** At ef 64 the skip makes queries
**26-31 % faster on bge-small 384-d cosine** (paired medians 1.314 and 1.272, two runs) but only **6-9 % faster on the
clustered 128-d L2 set** (paired medians 1.086, 1.093, 1.062, three runs), below the 10 % bar. A 200k-row synthetic
128-d set (out of the 20 MB L3) gives 8 % (1.077, one run). The returned lists were identical to the baseline in every
run (200/200 queries, `(key, f64 bits)`, checked before timing; recall vs baseline 100 %).

The first implementation (bound computed per neighbour inside `retain`, no prefetch) was **slower or level**
(paired base/skip: clustered 0.79-1.02, bge 0.90-1.03, synthetic 0.67-0.79; table below). The version measured above changes one thing, motivated by
the breakdown below: it prefetches the codes of all fresh neighbours first, then decides every skip and compacts the
list without a data-dependent branch. Both versions are recorded; nothing else was tuned.

## Setup

* Machine: WSL Ubuntu on the owner's laptop, i5-13450HX (L2 10 MiB over 8 instances, L3 20 MiB), not idle-gated. Search
  single thread, pinned (`taskset -c 3`); the graph is built beforehand with `add_batch` on all cores.
* Graph: M = 16, M_max0 = 32, efConstruction = 200, levels from the same LCG as the kernel's `build_time` test.
* Timed: the whole `Graph::search` (A) vs `Graph::search_lvq8` (B), k = 10, 200 queries per pass, 11 alternations
  A B A B ... (runs marked abcd: A B C D, with C = bound computed and counted but every distance gathered, D = the first
  implementation). Per-query time = pass time / 200. "Paired" = median over the 11 alternations of A_i / B_i.
* Data:
  * clustered: `/home/datan/lme-out/clustered20k.f32` (sha256 293b0a5a...), rows 0..19,800 indexed, last 200 queries, L2.
  * bge: 20,200 rows sampled from `/home/datan/lme-out/emb-bge-small.npz` by `export_bge.py` (seed 20261218, rows
    normalised in f64) into `/home/datan/s5-data/bge20k.f32` (sha256 3c4c8636...), 20,000 indexed, 200 queries, cosine.
  * synth200k: generated in the test (1,000 uniform centres in [-1,1]^128, points = centre + uniform [-0.8,0.8]),
    200,000 indexed, 200 queries, L2. `synth200k-run1.txt` used an earlier generator with well-separated clusters
    (graph walks trapped in clusters, 275-393 evaluations per query even at ef 128) and the first implementation; it is
    kept but not comparable.
* Driver: `run_bench.sh <dataset> <log>` runs the ignored test `graph::lvq8_search::tests::s5_bench`.

## Final version (prefetch + branch-free compaction)

us per query, median of 11 (min in brackets); paired = median of per-alternation ratios base/skip.

| data | ef | evals/query | skipped | not full | base us | skip us | paired base/skip | log |
|---|---|---|---|---|---|---|---|---|
| clustered 128-d L2 | 32 | 525.4 | 74.9 % | 7.9 % | 38.82 (37.77) | 37.24 (35.03) | 1.059 | clustered-run3-abcd |
| | | | | | 44.68 (41.69) | 41.20 (39.16) | 1.092 | clustered-run5-ab |
| | | | | | 41.64 (37.20) | 42.59 (35.13) | 1.061 | clustered-run6-ab |
| clustered 128-d L2 | 64 | 810.8 | 75.2 % | 9.3 % | 62.53 (60.23) | 58.23 (55.10) | 1.086 | clustered-run3-abcd |
| | | | | | 67.69 (62.93) | 62.40 (57.91) | 1.093 | clustered-run5-ab |
| | | | | | 63.91 (53.84) | 57.97 (49.35) | 1.062 | clustered-run6-ab |
| clustered 128-d L2 | 128 | 1361.0 | 77.2 % | 10.1 % | 104.62 (100.64) | 93.03 (90.38) | 1.126 | clustered-run3-abcd |
| | | | | | 114.02 (98.35) | 98.93 (90.81) | 1.167 | clustered-run5-ab |
| | | | | | 97.61 (92.89) | 88.01 (83.31) | 1.111 | clustered-run6-ab |
| bge 384-d cosine | 32 | 533.9 | 72.7 % | 7.3 % | 88.97 (82.79) | 68.57 (64.30) | 1.298 | bge-run3-abcd |
| | | | | | 91.28 (85.13) | 74.79 (63.76) | 1.223 | bge-run4-ab |
| bge 384-d cosine | 64 | 922.0 | 73.8 % | 8.1 % | 145.79 (135.57) | 115.64 (106.53) | 1.314 | bge-run3-abcd |
| | | | | | 154.29 (127.56) | 119.88 (105.99) | 1.272 | bge-run4-ab |
| bge 384-d cosine | 128 | 1585.3 | 73.1 % | 8.6 % | 266.90 (245.54) | 204.20 (180.99) | 1.337 | bge-run3-abcd |
| | | | | | 242.80 (218.59) | 183.08 (173.60) | 1.315 | bge-run4-ab |
| synth200k 128-d L2 | 32 | 497.5 | 68.2 % | 7.8 % | 75.74 (59.75) | 75.61 (62.27) | 1.024 | synth200k-run2-abcd |
| synth200k 128-d L2 | 64 | 692.0 | 67.6 % | 10.7 % | 97.99 (91.79) | 91.18 (87.16) | 1.077 | synth200k-run2-abcd |
| synth200k 128-d L2 | 128 | 1023.8 | 69.5 % | 13.6 % | 142.36 (135.42) | 127.55 (122.32) | 1.142 | synth200k-run2-abcd |

"skipped" and "not full" are fractions of all layer-0 neighbour evaluations; no skip is allowed while the result set is
not full. The spike (`spike1/`, run 2026-12-18) predicted 75-78 % skippable; the executed skip reaches 73-77 % on the same
two datasets, with zero differences in the results.

Extra memory: `d + 32` bytes per row (code + four f64): 160 B at 128-d (+31 % over the 512 B float32 row), 416 B at
384-d (+27 % over 1,536 B). The four f64 could be packed to about 12 bytes; not done.

## Where the time goes (arm C, final version)

C computes and counts the bound exactly as B does, then gathers every distance anyway, so C - A is the cost of the bound
pass. Medians, us per query:

| data, ef 64 | A base | B skip | C bound, no skip | C - A | bounds/query | per bound |
|---|---|---|---|---|---|---|
| clustered (run3) | 62.53 | 58.23 | 85.63 | 23.1 | ~735 | ~31 ns |
| bge (run3) | 145.79 | 115.64 | 199.66 | 53.9 | ~847 | ~64 ns |
| synth200k (run2) | 97.99 | 91.18 | 139.58 | 41.6 | ~618 | ~67 ns |

(bounds/query = evaluations x (1 - not full).) Solving A - B = skipped x e - bounds x b for the cost e of one exact
distance in the gather gives roughly e = 45 ns at 128-d (clustered) and e = 124 ns at 384-d (bge): an inference from
the medians, not a direct measurement. So one bound costs about 0.7 of an exact distance at 128-d and about 0.5 at
384-d; skipping three quarters of the exact distances then nets ~7-9 % at 128-d and ~27 % at 384-d.

Why the bound is that expensive (inference, consistent with the numbers above but not profiled instruction by
instruction): every candidate's code is its own random memory access (2-3 cache lines at 128-d, plus the line of its
four f64), so the skip removes the remaining lines of the float32 row and the f64 arithmetic, **not the first touch of
each candidate**, which is what a random walk pays for. The first version computed the bound in `retain`, a branch per
neighbour that mispredicts about one time in four and serialises those misses; prefetching all codes first and
compacting without a branch is what turned 0.84 / 0.91 / 1.02 (arm D) into 1.06 / 1.09 / 1.13 (arm B) at ef
32 / 64 / 128 in clustered-run3-abcd. The gain
follows the dimension (the exact f64 sum costs in proportion to d, the integer part of the bound is cheap), and leaving
the L3 (synth200k, 100 MB of float32) did not change the 128-d picture: at 128-d the walk is not bound by the bytes per
row, which is what the spike's byte model assumed.

## First version (no prefetch, `retain`)

| data | ef 32 | ef 64 | ef 128 | logs |
|---|---|---|---|---|
| clustered, paired base/skip | 0.836, 0.790 | 0.907, 0.892 | 0.964, 0.963 | clustered-run1, clustered-run2-abc |
| bge, paired base/skip | 0.915, 0.944 | 0.983, 1.008 | 1.029, 0.921 | bge-run1, bge-run2-abc |
| arm D in the abcd runs (clustered / bge / synth200k) | 0.841 / 0.904 / 0.674 | 0.914 / 0.962 / 0.731 | 1.021 / 0.912 / 0.788 | *-run3-abcd, synth200k-run2-abcd |

(synth200k-run1: 0.697 / 0.735 / 0.898, earlier generator, not comparable.)

## Soundness evidence

* `cargo test --features s5`: 62 passed, 4 ignored (feature off: 51 passed, 2 ignored, as before).
* Bound level: 126,000 adversarial (row, query) pairs x 3 metrics; a skip at `worst = next_up(canonical)` never fires.
  With every allowance removed it fires 8,075 times (`margin-removed-demo.txt`: `Margins::FULL` temporarily set to
  no allowance, the soundness test failed with "8075 unsound skips in 126000 pairs", then restored).
  `margins-explore.txt` is the grid of allowance settings: removing only the gamma factors or only KAPPA/TAU is not
  caught (each covers the other on this data); without gamma, KAPPA shrunk to 8u is caught (24+19 unsound), 16u is not.
  The rounding allowance costs almost nothing: pairs skippable at `worst = canonical` are 14,085 with every allowance
  vs 14,110 without KAPPA/TAU.
* Search level: identical lists, heap order, `distance_calls` and filter-callback sequences against
  `search_layer_core` on clustered and awkward data (duplicates, constant rows, last-ulp neighbours, grid rows, huge
  dynamic range, one-outlier rows), L2/cosine/dot, d = 1..128, ef = 1..128, All/Mask/Callback filters, deleted keys,
  several entries; skip rate in those tests 11-25 % (small graphs, many evaluations before the set is full). These graph-level tests do **not** catch a removed margin (an
  unsound skip changes a result only when the skipped row would have been accepted); the bound-level test does.

## Machine drift

The laptop drifts: across five clustered runs the baseline median at ef 64 ranged 59.4-67.7 us, and single
alternations swing (paired ratios within one run span e.g. 0.95-1.98 in clustered-run6, 1.08-1.60 in bge-run3). A
pytest run by someone else was active during some runs (load average up to 3.9 at the start of run2). The verdict uses
paired medians of several runs; the clustered ef 64 result (1.06-1.09) is consistent across three runs and below 10 %
in all of them. The clustered-run4 log was overwritten by run5 through a path bug in the driver (fixed); its numbers
are not used.

## Not verified

* SIFT (not on this machine), 1M rows, other CPUs (only the AVX2 integer kernel and its scalar twin were run; NEON /
  AVX-512 have no special path), multi-threaded search, the Python suite with the skip (no `maturin develop` allowed).
* The proof in `S5-NOTES.md` is by hand, not machine-checked; tests cover it adversarially, not exhaustively.
* Timings are of the code before `rustfmt` and two clippy-only edits (an attribute and `!(x <= y)` rewritten as
  `x.is_nan() || x > y`, same behaviour); not re-timed after those.

## Possible next steps (not done)

Interleave the four f64 with the code (one access per candidate instead of two) and pack them; prefetch codes one
expansion ahead (the neighbours of the next candidate, as the baseline already prefetches its list); compute the bound
for a whole expansion in SIMD lanes; a 1-bit first stage. Each needs its own A/B; the 128-d result says the bound pass,
not the float32 bytes, is now the cost to beat.
