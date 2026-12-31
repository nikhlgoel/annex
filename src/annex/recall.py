"""A signed, checkable statement of how much of the exact answer the graph search returns.

Approximate search is only as good as its recall, and the usual way to know it is a benchmark nobody can check. Here
the ground truth of every query is the engine's own *certified exact* answer (``search(..., certify=True)``, whose
certificate any verifier can recompute), the approximate answer is the normal search with the same filter and ``ef``,
both on one pinned snapshot, and the report carries what is needed to recompute its numbers: the per-query counts, the
digest of the queries, the snapshot and the resampling seed. With the collection's signing key the report is signed
exactly as a certificate is.

What the number means, and what it does not:

* It is the recall of these queries. It is an estimate of the recall on other queries only to the extent that these are
  a random sample of them; the interval is the interval of the *mean over queries* of this set, resampled with
  replacement (percentile bootstrap), and says nothing about a query unlike them.
* Recall is counted as ``|approximate answer ∩ exact answer| / |exact answer|`` per query and summed over queries
  (a micro average). The exact answer breaks ties by key, so a row with the same distance as the k-th exact row that
  the graph returned instead counts as a miss.
* The report is a statement about one snapshot. Writes after it change the graph and the numbers.

The resampling uses ``numpy.random.RandomState`` (its stream is frozen by numpy's compatibility policy, unlike
``Generator``) so that a verifier on another machine draws the same resamples.
"""

from __future__ import annotations

import hashlib
import math
from typing import TYPE_CHECKING, Any

import numpy as np

from .errors import QueryError, SchemaError

if TYPE_CHECKING:
    from .db import Collection

FORMAT = "annex-recall-report/2"  # 2: scopes are named as annex-certificate/2 names them
FORMAT_1 = "annex-recall-report/1"  # still verified
MAX_QUERIES = 10_000
MIN_RESAMPLES, MAX_RESAMPLES = 200, 20_000


def _integer(value: Any) -> int:
    """``value`` if it is a whole number as JSON wrote one; 1.9 or ``true`` must not be read as a count."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"not an integer: {value!r}")
    return value


def _interval(found: np.ndarray, truth: np.ndarray, level: float, resamples: int, seed: int):
    """Percentile interval of ``sum(found)/sum(truth)`` over queries resampled with replacement. Pure integer sums, so the
    same on every machine; the percentile positions are fixed by the formulas below."""
    n = int(found.size)
    rng = np.random.RandomState(seed)  # noqa: NPY002 - frozen stream, on purpose (see module docstring)
    f = np.empty(resamples, dtype=np.int64)
    t = np.empty(resamples, dtype=np.int64)
    step = max(
        1, (1 << 20) // max(n, 1)
    )  # blocks draw the same stream as one call, in bounded memory
    for start in range(0, resamples, step):
        idx = rng.randint(0, n, size=(min(step, resamples - start), n))
        f[start : start + len(idx)] = found[idx].sum(axis=1, dtype=np.int64)
        t[start : start + len(idx)] = truth[idx].sum(axis=1, dtype=np.int64)
    ratio = np.where(t > 0, f / np.maximum(t, 1), 1.0)
    ratio.sort(kind="stable")
    alpha = 1.0 - level
    lo = ratio[int(math.floor(alpha / 2 * resamples))]
    hi = ratio[min(resamples - 1, int(math.ceil((1 - alpha / 2) * resamples)) - 1)]
    return float(lo), float(hi)


def _summary(found: list[int], truth: list[int], level: float, resamples: int, seed: int):
    f = np.asarray(found, dtype=np.int64)
    t = np.asarray(truth, dtype=np.int64)
    total = int(t.sum())
    mean = float(f.sum()) / total if total else 1.0
    lo, hi = _interval(f, t, level, resamples, seed)
    per = np.where(t > 0, f / np.maximum(t, 1), 1.0)
    return {
        "mean": mean,
        "interval": {
            "method": "percentile bootstrap over queries (numpy RandomState)",
            "level": level,
            "resamples": resamples,
            "seed": seed,
            "lo": lo,
            "hi": hi,
        },
        "worst_query": float(per.min()),
        "queries_with_full_recall": int((f == t).sum()),
    }


def recall_report(
    col: Collection,
    vectors: Any,
    *,
    k: int = 10,
    ef: int | None = None,
    filter: dict | None = None,  # noqa: A002 - mirrors the query DSL name
    level: float = 0.95,
    resamples: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Measure the recall of ``col.search`` on ``vectors`` against the certified exact answer, on one snapshot.

    Returns a JSON-able report (see the module docstring for what it states). Signed if the collection has a signing key.
    Raises :class:`QueryError` for a collection that cannot certify (product-quantised codes) and :class:`SchemaError` for
    bad parameters.
    """
    q = np.asarray(vectors)
    if q.ndim != 2 or q.shape[1] != col.config.dim or not np.issubdtype(q.dtype, np.number):
        raise SchemaError(f"vectors must be a numeric matrix of shape (n, {col.config.dim})")
    n = int(q.shape[0])
    if not 1 <= n <= MAX_QUERIES:
        raise SchemaError(f"between 1 and {MAX_QUERIES} queries, got {n}")
    q = np.ascontiguousarray(q, dtype=np.float32)
    if not np.isfinite(q).all():
        raise SchemaError("vectors must be finite")
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= 1000:
        raise SchemaError("k must be an integer from 1 to 1000")
    if ef is not None and (isinstance(ef, bool) or not isinstance(ef, int) or ef < 1):
        raise SchemaError("ef must be a positive integer")
    if not (isinstance(level, float) and 0.5 <= level < 1.0):
        raise SchemaError("level must be a float from 0.5 up to (not including) 1")
    if (
        isinstance(resamples, bool)
        or not isinstance(resamples, int)
        or not MIN_RESAMPLES <= resamples <= MAX_RESAMPLES
    ):
        raise SchemaError(f"resamples must be an integer from {MIN_RESAMPLES} to {MAX_RESAMPLES}")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise SchemaError("seed must be an integer from 0 to 2**32 - 1")

    from .certify import require_certifiable
    from .coverage import graph_coverage

    require_certifiable(col, q[0], None)

    found: list[int] = []
    truth: list[int] = []
    scope: dict[str, Any] | None = None
    snapshot = -1
    with col.snapshot() as snap:
        snapshot = int(snap.seq)
        # does the graph reach every visible row at this snapshot? (a missing row costs recall without a trace)
        coverage = graph_coverage(col, snapshot=snapshot)
        for row in q:
            exact = col.search(row, k=k, filter=filter, snapshot=snap, certify=True, explain=False)
            approx = col.search(row, k=k, filter=filter, ef=ef, snapshot=snap, explain=False)
            want = {h.id for h in exact.hits}
            got = {h.id for h in approx.hits}
            truth.append(len(want))
            found.append(len(want & got))
            if scope is None and exact.certificate is not None:
                scope = exact.certificate["scope"]
    if scope is None:  # certify always attaches one; guard rather than assume
        raise QueryError("the exact search returned no certificate")
    from .certify import certificate_filter

    report: dict[str, Any] = {
        "format": FORMAT,
        "claim": "recall_of_graph_search_on_these_queries",
        "metric": col.metric.value,
        "dim": col.config.dim,
        "k": k,
        "ef": ef if ef is not None else col.config.hnsw.ef_search,
        "filter": certificate_filter(filter),
        "snapshot": snapshot,
        "scope": {"rows": scope["rows"], "digest": scope["digest"]},
        "queries": {"count": n, "sha256": hashlib.sha256(q.tobytes()).hexdigest()},
        "graph_coverage": {
            name: coverage[name]
            for name in (
                "rows",
                "in_graph",
                "reachable",
                "missing",
                "unreachable",
                "digest",
                "scope_digest",
                "ok",
            )
        },
        "per_query": {"found": found, "truth": truth},
        "recall": _summary(found, truth, level, resamples, seed),
        "note": (
            "Recall of these queries only; the interval resamples these queries and says nothing about queries unlike "
            "them. Ties at the k-th distance count against the approximate search. One snapshot: later writes change it."
        ),
    }
    key = getattr(col, "signing_key", None)
    if key is not None:
        from .signing import sign_certificate

        report = sign_certificate(report, key)
    return report


def _with_format_1_digests(col: Collection, fresh: dict[str, Any]) -> dict[str, Any]:
    """A re-run's scopes, named as a version 1 report named them, so that the two can be compared."""
    from .certify import FORMAT_1 as CERTIFICATE_1
    from .certify import read_scope, scope_digest
    from .coverage import graph_coverage
    from .query.filter import compile_filter

    filt = compile_filter(fresh["filter"])
    pairs = read_scope(
        col,
        fresh["snapshot"],
        lambda items: [(v.doc_id, v.born) for _, v in items if filt.predicate(v.metadata)],
    )
    coverage = graph_coverage(col, fresh["snapshot"], certificate_format=CERTIFICATE_1)
    return fresh | {
        "scope": {"rows": len(pairs), "digest": scope_digest(pairs, CERTIFICATE_1)},
        "graph_coverage": {name: coverage[name] for name in fresh["graph_coverage"]},
    }


def verify_recall_report(
    report: Any,
    *,
    col: Collection | None = None,
    vectors: Any = None,
    trusted_keys: list[str] | None = None,
) -> dict[str, Any]:
    """Check a report. Always: the format, the counts, the summary recomputed from the per-query counts (same seed,
    same resamples), and the signature. With ``vectors``: their digest. With ``col`` and ``vectors`` and a database still
    at the report's snapshot: the measurement itself, run again. Returns ``{"ok", "checks"}`` where each check is
    ``(name, ok, detail)``; a check that could not run says so and does not fail the report."""
    checks: list[tuple[str, bool, str]] = []

    def add(name: str, ok: bool, detail: str = "") -> bool:
        checks.append((name, bool(ok), detail))
        return bool(ok)

    def done() -> dict[str, Any]:
        return {"ok": all(ok for _, ok, _ in checks), "checks": checks}

    if not isinstance(report, dict) or report.get("format") not in (FORMAT, FORMAT_1):
        add("format", False, f"expected {FORMAT}")
        return done()
    add("format", True, report["format"])
    try:
        found = [_integer(x) for x in report["per_query"]["found"]]
        truth = [_integer(x) for x in report["per_query"]["truth"]]
        count = _integer(report["queries"]["count"])
        k = _integer(report["k"])
        stated = report["recall"]
        iv = stated["interval"]
        level, resamples, seed = float(iv["level"]), _integer(iv["resamples"]), _integer(iv["seed"])
    except (KeyError, TypeError, ValueError, OverflowError):
        add("shape", False, "a required member is missing or has the wrong type")
        return done()
    sane = (
        len(found) == len(truth) == count >= 1
        and all(0 <= f <= t <= k for f, t in zip(found, truth, strict=True))
        and 0.5 <= level < 1.0
        and MIN_RESAMPLES <= resamples <= MAX_RESAMPLES
        and 0 <= seed < 2**32
        and count <= MAX_QUERIES
    )
    if not add("shape", sane, f"{count} queries, k={k}"):
        return done()
    cov = report.get("graph_coverage")
    if isinstance(
        cov, dict
    ):  # information, not a verdict: a true report on a damaged graph is still a true report
        detail = f"{cov.get('reachable')} of {cov.get('rows')} visible rows reachable in the graph"
        if cov.get("ok") is not True:
            detail += (
                f"; NOT covered: missing {cov.get('missing')}, unreachable {cov.get('unreachable')}"
            )
        add("graph coverage (information)", True, detail)
    again = _summary(found, truth, level, resamples, seed)
    same = (
        again["mean"] == stated.get("mean")
        and again["interval"]["lo"] == iv.get("lo")
        and again["interval"]["hi"] == iv.get("hi")
        and again["worst_query"] == stated.get("worst_query")
        and again["queries_with_full_recall"] == stated.get("queries_with_full_recall")
    )
    add(
        "summary",
        same,
        f"mean {again['mean']:.6f}, {level:.0%} interval [{again['interval']['lo']:.6f}, {again['interval']['hi']:.6f}]",
    )

    from .signing import check_signature

    sig = check_signature(report, trusted_keys)
    if sig["present"] or trusted_keys is not None:
        ok = bool(sig["valid"]) and (trusted_keys is None or bool(sig["trusted"]))
        add("signature", ok, f"key {sig['key_id']}" if sig["present"] else "not signed")
    else:
        add(
            "signature",
            True,
            "not signed (integrity of the numbers only against the report itself)",
        )

    if vectors is not None:
        q = np.ascontiguousarray(np.asarray(vectors), dtype=np.float32)
        digest = hashlib.sha256(q.tobytes()).hexdigest()
        add("queries", digest == report["queries"].get("sha256"), "digest of the given vectors")
        if col is not None and digest == report["queries"].get("sha256"):
            if col.current_seq != report.get("snapshot"):
                add(
                    "rerun",
                    True,
                    f"skipped: the database is at sequence {col.current_seq}, the report at {report.get('snapshot')}",
                )
            else:
                fresh = recall_report(
                    col, q, k=k, ef=report.get("ef"), filter=_filter_of(report), level=level,
                    resamples=resamples, seed=seed,
                )  # fmt: skip
                if report["format"] == FORMAT_1:
                    fresh = _with_format_1_digests(col, fresh)
                add(
                    "rerun",
                    fresh["per_query"] == report["per_query"]
                    and fresh["scope"] == report["scope"]
                    and fresh["graph_coverage"] == report.get("graph_coverage"),
                    "the measurement and the graph coverage repeated on the same snapshot",
                )
    return done()


def _filter_of(report: dict[str, Any]) -> dict | None:
    flt = report.get("filter")
    return flt if isinstance(flt, dict) else None
