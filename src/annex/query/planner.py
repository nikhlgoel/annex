"""Cost-based query planner.

Most vector databases hard-code "always use the graph".  That is the wrong call
in two common regimes:

* **Tiny collections.** Below a few thousand vectors a single BLAS-backed scan
  beats a Python graph walk outright.
* **Highly selective filters.** If a filter keeps 0.5% of the corpus, the graph
  wastes almost all of its distance computations on rejected nodes, and a
  pre-filtered exact scan is both faster *and* exact.

So Annex estimates the cost of each strategy and picks one, then reports the
decision back to the caller in ``SearchResult.plan`` - the query plan is a
first-class, inspectable object, like ``EXPLAIN`` in a relational database.

Cost units are "distance-computation equivalents".
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .filter import Filter


class Strategy(str, Enum):
    EXACT_SCAN = "exact_scan"
    ANN_GRAPH = "ann_graph"
    HYBRID = "hybrid"
    LEXICAL_ONLY = "lexical_only"


@dataclass(slots=True)
class PlannedQuery:
    strategy: Strategy
    k: int
    ef: int
    fetch_k: int
    use_filter: bool
    explain: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy.value,
            "k": self.k,
            "ef": self.ef,
            "fetch_k": self.fetch_k,
            "use_filter": self.use_filter,
            **self.explain,
        }


@dataclass(slots=True)
class QueryPlanner:
    """Chooses an execution strategy from collection statistics.

    Costs are in "distance-computation equivalents".  The constants were first fitted
    to ``benchmarks/filtered-sift-n20000.json`` and the end-to-end measurements in
    ``docs/plans/0003-filtered-search.md`` for a graph walked from Python; since the
    graph moved into the kernel (RESULTS R22) the two that depend on it
    (``small_collection_threshold`` and ``graph_factor``, which scales both graph
    walks and so leaves the choice between them as it was) were refitted on a
    measured grid (``benchmarks/experiments/perf/planner_fit.py``, RESULTS R30) and
    checked on a holdout grid.  They are starting points, not laws, and
    every one is a public attribute so a deployment can re-fit it.
    """

    #: below this many live vectors an exact scan always wins (and is exact). The cost model already prefers it there;
    #: this is a floor, kept so that a tiny collection never depends on the constants below.
    small_collection_threshold: int = 500
    #: graph traversal constant: distances evaluated ~= graph_factor * ef * log2(n)
    graph_factor: float = 0.5
    #: a scan is this many times cheaper per candidate (vectorised, cache friendly)
    scan_speedup: float = 12.0
    #: one ``Collection`` predicate evaluation (visibility + metadata), in distance
    #: equivalents: 27 ms to test 20,000 versions is 1.35 microseconds
    predicate_cost: float = 1.5
    #: the traverse/acorn constants below were fitted with a ~0.15 microsecond
    #: predicate (a mask lookup); a dearer predicate scales the walk's cost
    reference_predicate_cost: float = 0.17
    #: a full-graph walk when the filter rejects almost everything
    traverse_discount: float = 0.65
    #: ``acorn`` tests ~(a + b*log10(0.5/s)) * base nodes against the filter
    acorn_base: float = 2.7
    acorn_slope: float = 3.9
    #: below this selectivity the two-hop walk strands and ``acorn`` is not offered
    acorn_min_selectivity: float = 0.02
    #: an exact answer is worth this much extra work over an approximate one
    exact_preference: float = 1.5

    def plan(
        self,
        *,
        k: int,
        live: int,
        filt: Filter,
        has_vector: bool,
        has_text: bool,
        ef: int | None,
        default_ef: int,
        index_kind: str,
        oversample: float = 1.0,
        selectivity: float | None = None,
        candidates: int | None = None,
        versions: int | None = None,
    ) -> PlannedQuery:
        """``selectivity`` overrides the compiler's fixed prior with a measurement;
        ``candidates`` is how many keys the payload index narrowed the scan to;
        ``versions`` is how many versions a full scan must test (defaults to ``live``)."""
        if not has_vector and has_text:
            return PlannedQuery(
                Strategy.LEXICAL_ONLY,
                k,
                0,
                k,
                not filt.is_trivial,
                {"reason": "no query vector supplied", "live": live},
            )

        trivial = filt.is_trivial
        if selectivity is None:
            selectivity = filt.estimated_selectivity()
        survivors = max(1.0, live * selectivity)
        ef_eff = max(ef or default_ef, k)
        fetch_k = max(k, int(math.ceil(k * oversample)))

        tested = candidates if candidates is not None else (versions or live)
        scan_cost = tested * self.predicate_cost + survivors / self.scan_speedup
        base = self.graph_factor * ef_eff * math.log2(max(live, 2))
        traverse_cost = base
        acorn_cost = math.inf
        walk = (1.0 + self.predicate_cost) / (1.0 + self.reference_predicate_cost)
        if not trivial:
            # rejected nodes are still walked: cost grows as 1/s until the whole graph is visited
            traverse_cost = min(
                self.traverse_discount * base / max(selectivity, 1e-6) * walk,
                float(max(live, 1)) * (1.0 + self.predicate_cost),
            )
            if selectivity >= self.acorn_min_selectivity:
                acorn_cost = (
                    base
                    * (self.acorn_base + self.acorn_slope * math.log10(max(0.5 / selectivity, 1.0)))
                    * walk
                )
        filter_mode = "acorn" if acorn_cost < traverse_cost else "traverse"
        graph_cost = min(traverse_cost, acorn_cost)

        exact = (
            index_kind == "flat"
            or live <= self.small_collection_threshold
            or scan_cost <= graph_cost * (1.0 if trivial else self.exact_preference)
        )
        explain: dict[str, Any] = {
            "live": live,
            "selectivity": round(selectivity, 4),
            "estimated_survivors": int(survivors),
            "scan_cost": round(scan_cost, 1),
            "graph_cost": round(graph_cost, 1),
            "index": index_kind,
        }
        if candidates is not None:
            explain["payload_candidates"] = candidates
        if not trivial:
            explain["traverse_cost"] = round(traverse_cost, 1)
            explain["acorn_cost"] = None if math.isinf(acorn_cost) else round(acorn_cost, 1)
            if not exact:
                explain["filter_mode"] = filter_mode
        if has_text:
            return PlannedQuery(
                Strategy.HYBRID,
                k,
                ef_eff,
                fetch_k,
                not trivial,
                {
                    **explain,
                    "reason": "vector + text query -> RRF hybrid",
                    "vector_stage": "exact_scan" if exact else "ann_graph",
                },
            )
        if exact:
            reason = (
                "flat index"
                if index_kind == "flat"
                else "collection below small-collection threshold"
                if live <= self.small_collection_threshold
                else "a pre-filtered scan is cheaper"
            )
            return PlannedQuery(
                Strategy.EXACT_SCAN,
                k,
                0,
                fetch_k,
                not trivial,
                {**explain, "reason": reason},
            )
        reason = (
            "graph traversal cheaper than a scan"
            if trivial
            else f"filtered graph walk ({filter_mode}) cheaper than a scan"
        )
        return PlannedQuery(
            Strategy.ANN_GRAPH,
            k,
            ef_eff,
            fetch_k,
            not trivial,
            {**explain, "reason": reason},
        )
