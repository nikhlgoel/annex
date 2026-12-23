# Spike 1 (2026-12-18): rejection rate of the layer-0 beam search and what a deterministic bound could skip

Status: measurement only. Nothing in the annex tree was changed. Not committed. Raw data: `results-raw.jsonl`,
logs `run-*.log`, script `spike1.py` (run with the annex venv in WSL: `python spike1.py --dataset clustered --n 19800 --queries 200 --out results-raw.jsonl`,
then `--dataset bge --n 20000`). Machine: the WSL Ubuntu on the owner's laptop, not idle-gated (counts, not timings, so drift does not matter).

## What was measured
`spike1.py` builds the graph with annex's own `HNSWIndex` (Python spec, M=16, efConstruction=200, ef_search 64) and replays
layer 0 with a line-for-line copy of `_search_layer` plus counters. Per neighbour evaluated: was it rejected
(results full and distance >= worst)? Would a lower bound LB from a quantised copy, LB = max(0, ||q - x_hat|| - eps_x [- eps_q]),
have been >= worst (so the exact distance could have been skipped)? eps_x is the f64 norm of x - x_hat, rounded up.
Per-vector min/max scaling (LVQ-style). Distances are the engine's own (`space.distances_ctx`).

Checks: the copy returned exactly the same result list as the real `_search_layer` on every query (0 mismatches in all runs).
Soundness: `unsound` counts evaluations where LB said "skip" but the true distance was accepted; it is 0 everywhere.
Caveat: the skip was counted, not executed, so "identical results" is not demonstrated by running a skipping search; it follows from
unsound = 0 plus the acceptance rule in the loop (accept only if distance < worst, once full).

## Data
- `clustered`: `/home/datan/lme-out/clustered20k.f32`, 20,000 x 128 float32 (the synthetic clustered set used by earlier perf work), 19,800 indexed, 200 held-out queries, L2.
- `bge`: 20,000 rows sampled from `/home/datan/lme-out/emb-bge-small.npz` (181,116 x 384 LongMemEval turn embeddings, normalised), 200 held-out queries, cosine.
- SIFT is not on this machine (the ann-benchmarks file is ~0.5 GB and was not downloaded).

## Result (200 queries each)
| dataset | ef | variant | evals/query | rejected | skippable of all | skippable of rejected | unsound | modelled bytes vs float32 |
|---|---|---|---|---|---|---|---|---|
| clustered 128-d | 64 | 8-bit, float query | 800 | 78.1% | 77.0% | 98.7% | 0 | 0.48 |
| clustered 128-d | 64 | 8-bit, 8-bit query | 800 | 78.1% | 75.8% | 97.1% | 0 | 0.49 |
| clustered 128-d | 64 | 4-bit, float query | 800 | 78.1% | 54.9% | 70.3% | 0 | 0.58 |
| bge 384-d | 64 | 8-bit, float query | 938 | 82.7% | 78.5% | 94.9% | 0 | 0.46 |
| bge 384-d | 64 | 8-bit, 8-bit query | 938 | 82.7% | 73.2% | 88.5% | 0 | 0.52 |
| bge 384-d | 64 | 4-bit, float query | 938 | 82.7% | 2.7% | 3.3% | 0 | 1.10 |

ef 32 and 128 give the same picture (see `results-raw.jsonl`). "Modelled bytes" = 0.25 (read the 8-bit code for every evaluation)
+ the fraction not skipped (read the float32 row): a model, not a measurement of the kernel.

## What it does and does not show
- Shows: about four in five layer-0 distance evaluations are rejections, and an 8-bit bound with a stored error radius would have skipped about three in four of all evaluations, with no unsound skip in roughly 0.5 million evaluations per variant.
- Does not show: any speed-up (no kernel change, no timing); behaviour at 1M rows or on SIFT; the cost of computing the bound; interaction with filters/deletes (this run has none).
- 4-bit is useless on the 384-d cosine embeddings (2.7% skippable): the radius is too big against the gaps between distances. 8-bit is the only variant worth pursuing.
