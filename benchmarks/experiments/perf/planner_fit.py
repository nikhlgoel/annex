"""Replay the planner on measured grids (`planner_grid.py`) and refit its constants.

    python benchmarks/experiments/perf/planner_fit.py train.jsonl [holdout.jsonl] [--tune name,name,...]

`--tune` restricts the search to the named constants (all of them by default). Constants that decide between the two graph
walks (`traverse_discount`, `acorn_base`, `acorn_slope`) are only as good as the grid's graph timings, which were taken with
whichever walk the planner then chose; tune them only on data that measured both.

For every measured point the planner is asked, with the numbers the engine gave it then (live count, selectivity, payload
candidates), which strategy it picks; the cost of a decision is how much slower the chosen strategy was than the faster one
(`log(chosen / best)`, summed), and a decision is wrong when the chosen one was more than 15% slower. Constants are searched
on the training grid by coordinate descent from their current values and checked on a holdout grid the search never saw."""

import json
import math
import sys
from dataclasses import fields, replace

from annex.config import HNSWConfig
from annex.query.planner import QueryPlanner

EF = HNSWConfig().ef_search
TUNABLE = (
    "small_collection_threshold",
    "graph_factor",
    "scan_speedup",
    "predicate_cost",
    "traverse_discount",
    "acorn_base",
    "acorn_slope",
    "exact_preference",
)


class _Filter:
    def __init__(self, trivial: bool, selectivity: float) -> None:
        self.is_trivial = trivial
        self._s = selectivity

    def estimated_selectivity(self) -> float:
        return self._s


def load(path: str) -> list[dict]:
    return [json.loads(line) for line in open(path)][1:]


def picks(planner: QueryPlanner, row: dict) -> str:
    plan = row["plan"]
    trivial = row["filter"] == "none"
    out = planner.plan(
        k=10,
        live=row["n"],
        filt=_Filter(trivial, plan["selectivity"]),
        has_vector=True,
        has_text=False,
        ef=None,
        default_ef=EF,
        index_kind="hnsw",
        selectivity=plan["selectivity"],
        candidates=plan["payload_candidates"],
        versions=row["n"],
    )
    return out.strategy.value


def score(planner: QueryPlanner, rows: list[dict]) -> tuple[float, int]:
    cost, wrong = 0.0, 0
    for r in rows:
        chosen = r["exact_ms"] if picks(planner, r) == "exact_scan" else r["graph_ms"]
        best = min(r["exact_ms"], r["graph_ms"])
        cost += math.log(chosen / best)
        wrong += chosen / best > 1.15
    return cost, wrong


def search(start: QueryPlanner, rows: list[dict], names: tuple[str, ...] = TUNABLE) -> QueryPlanner:
    best, best_score = start, score(start, rows)
    steps = (0.5, 0.7, 0.85, 1.2, 1.4, 2.0)
    for _ in range(4):
        improved = False
        for name in names:
            base = getattr(best, name)
            candidates = (
                [0, 250, 500, 1000, 1500, 2000]
                if name == "small_collection_threshold"
                else [base * s for s in steps]
            )
            for v in candidates:
                trial = replace(
                    best, **{name: int(v) if name == "small_collection_threshold" else v}
                )
                s = score(trial, rows)
                if s < best_score:
                    best, best_score, improved = trial, s, True
        if not improved:
            break
    return best


def show(title: str, planner: QueryPlanner, rows: list[dict]) -> None:
    c, w = score(planner, rows)
    print(f"{title}: wrong {w} of {len(rows)}, summed log-slowdown {c:.3f}")


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    names = TUNABLE
    if "--tune" in sys.argv:
        names = tuple(sys.argv[sys.argv.index("--tune") + 1].split(","))
        args = [a for a in args if a != sys.argv[sys.argv.index("--tune") + 1]]
    train = load(args[0])
    hold = load(args[1]) if len(args) > 1 else []
    current = QueryPlanner()
    show("current constants, training grid", current, train)
    if hold:
        show("current constants, holdout grid ", current, hold)
    fitted = search(current, train, names)
    print("\nfitted constants (changed ones):")
    for f in fields(QueryPlanner):
        a, b = getattr(current, f.name), getattr(fitted, f.name)
        if a != b:
            print(f"  {f.name}: {a} -> {b}")
    show("fitted constants, training grid", fitted, train)
    if hold:
        show("fitted constants, holdout grid ", fitted, hold)
    print("\nwhere the fitted planner is still wrong:")
    for name, rows in (("train", train), ("holdout", hold)):
        for r in rows:
            chosen = picks(fitted, r)
            t = r["exact_ms"] if chosen == "exact_scan" else r["graph_ms"]
            best = min(r["exact_ms"], r["graph_ms"])
            if t / best > 1.15:
                print(
                    f"  {name}: n={r['n']} filter={r['filter']} picks {chosen}, {t / best:.2f}x slower than the best"
                )


if __name__ == "__main__":
    main()
