# Plan 0003: Stage 1, filtered search

## Measured problem (before)
`benchmarks/filtered_search.py`, SIFT 20k, k=10, uniform filters. The current
traversal applies the filter to the result heap only, so it never loses
connectivity and keeps recall at 1.0, but it pays for every rejected node:

| Selectivity | traverse ef=64 (q/s) | distance calls/query | exact scan (q/s) |
|---|---|---|---|
| 0.5 | 380 | 1,442 | 468 |
| 0.1 | 114 | 3,718 | 2,093 |
| 0.02 | 23 | 7,950 | 9,389 |
| 0.005 | 7.7 | 19,804 (the whole graph) | 36,219 |

Cost grows as selectivity falls, until the walk visits every node.

## Change
Add `filter_mode="acorn"` to `HNSWIndex.search`: a query-time, ACORN-1-style walk.
- Only nodes that pass the filter get distances computed, enter the frontier or the result set.
- When a node has fewer than `M` passing neighbours, expand to the neighbours of its
  failing neighbours (two hops) so a selective filter does not strand the walk.
- The entry point from the upper-layer descent may fail the filter; it is used for navigation only.
- `traverse` stays the default and the reference for recall.

Planner: graph cost for `acorn` no longer carries the 1/selectivity blow-up; calibrate
the new term from measurement, not from the paper's constants.

## Invariants (tested)
1. Every returned key passes the filter and is not deleted.
2. With a trivial filter, `acorn` equals `traverse`.
3. Results are sorted by distance and contain at most `k` items.
4. Recall of `acorn` is within a stated margin of `traverse` at selectivity >= 0.02 on a seeded dataset.
5. A filter that matches nothing returns an empty list without error.

## Risks
- Two-hop expansion costs Python time; it must stay conditional.
- Very selective filters can strand the walk. The planner must still choose an exact
  scan there, and the benchmark must show where the crossover is.
- Pure-Python filter calls may dominate; measure `allow()` calls per query as well.

## Out of scope
Index-time extra edges (Qdrant-style filterable HNSW); that is a 3x build-time cost.

## Findings after the first implementation (index level, SIFT 20k, ef=64)
| Selectivity | traverse calls | acorn calls | traverse recall | acorn recall |
|---|---|---|---|---|
| 0.5 | 1,442 | 1,766 | 1.000 | 1.000 |
| 0.1 | 3,718 | 689 | 1.000 | 1.000 |
| 0.02 | 7,950 | 226 | 1.000 | 0.991 |
| 0.005 | 19,804 | 99 | 1.000 | 0.506 |
| 0.001 | 20,081 | 82 | 1.000 | 0.061 |

- `acorn` cuts distance work 5x at s=0.1 and 35x at s=0.02 with recall intact.
- Below about s=0.02 the walk strands (regional filters strand at s=0.02). Result: `acorn` must be
  guarded by a starvation fallback to an exact scan, and the planner must not choose it below a threshold.
- Wall-clock gain is smaller than the distance saving (135 vs 120 q/s at s=0.1) because
  Python filter calls and two-hop bookkeeping now dominate.
- At 20k vectors a pre-masked exact scan beats every graph mode below s=0.5, so `acorn`
  pays off only at larger n or with costlier distances.

## Discovery: the end-to-end filtered path is the real bottleneck
Measured through `Collection.search` (20k vectors, ef=64):

| Query | ms/query | q/s |
|---|---|---|
| no filter | 1.9 | 522 |
| `half = 0` (true s=0.5) | 30.9 | 32 |
| `bucket = 3` (true s=0.01) | 21.8 | 46 |
| `bucket < 10` (true s=0.1) | 23.7 | 42 |

Two causes, both in code before the index is reached:
1. `Collection._live_keys` evaluates the Python filter predicate on every live version (O(n) Python calls) before every exact scan.
2. `Filter.estimated_selectivity` is a fixed prior (x0.1 per equality clause), not a measurement: it said 0.1 for a filter whose true selectivity was 0.5 and 0.01, so the planner chooses blind.

## Revised steps
1. `filter_mode="acorn"` in the index, with tests (done).
2. Collection integration: starvation fallback to exact scan.
3. Sampled selectivity estimate (evaluate the predicate on a random sample of live versions).
4. Equality/`$in` payload index so a selective filter yields candidate keys without scanning every version.
5. Planner: three-way cost choice (scan, traverse, acorn) calibrated from the measurements above.
6. Re-run both benchmarks; record before/after; book chapter.

## Outcome
All six steps shipped (plus a numeric range index, added after measurement showed range filters still
scanned every version). Results and caveats are in `docs/BENCHMARKS.md`. Index-level `acorn` recall at
selectivity >= 0.02 is within 0.01 of `traverse`; end-to-end filtered queries are 7-56x faster at recall 1.000.
Open: re-fit the cost constants at 100k+ vectors; investigate `acorn` stranding on regional filters;
correlated-filter benchmarks.

