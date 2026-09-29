# ADR 0004: Choose between exact scan and graph traversal with a cost model

- **Status**: Accepted
- **Date**: 2026-09-08
- **Deciders**: @nikhlgoel

## Context

Vector databases almost universally hard-code "use the ANN index". Two
measurements say that is wrong often enough to matter:

1. At n = 4,000 vectors, a flat BLAS-backed scan runs at 2,751 queries/second
   against the graph's 2,025 — both at perfect recall. A graph walk in Python
   cannot beat a single `sgemv` until the corpus is large enough to amortise it.
2. Under a filter that keeps ~1% of the corpus, the graph spends almost all of
   its distance computations on nodes that are then rejected, while a
   pre-filtered scan touches only survivors *and* is exact.

## Decision

Estimate the cost of each strategy in "distance-computation equivalents" and
pick one per query:

```
survivors  = live × selectivity(filter)
scan_cost  = survivors / scan_speedup
graph_cost = graph_factor × ef × log2(live)
if filter: graph_cost /= selectivity
```

Return the chosen plan, both cost estimates, the selectivity estimate and a
one-sentence reason in `SearchResult.plan`.

## Alternatives considered

| Option | Why not |
|---|---|
| Always use the graph | Measurably slower on small collections and selective filters |
| Let the user choose per query | Pushes an implementation detail into the API; users do not know `live` or the filter's selectivity |
| Full histogram-based estimation | The right end state, but the decision boundary here is broad and a fixed prior gets it right in the cases that matter. Tracked as roadmap work |

## Consequences

- Small collections are fast without the user configuring anything.
- The plan is inspectable, which makes the planner debuggable rather than
  magical — and makes a wrong decision a bug report with evidence attached.
- **Accepted cost:** selectivity uses a fixed prior (each equality clause ≈ 10×
  reduction, each range clause ≈ 3×). It will misjudge a filter on a
  low-cardinality field. The remedy is histograms, not removing the planner.
- Two more tunables (`small_collection_threshold`, `scan_speedup`) exist and are
  machine-dependent. They are attributes on `Collection.planner`, so a
  deployment can re-tune them from its own benchmark.
