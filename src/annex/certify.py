"""Certified search: an exact answer that carries what is needed to check it.

``Collection.search(vector, k=..., certify=True)`` returns the usual hits and a *certificate*: a plain,
JSON-serialisable record of the claim ("these are the exact ``k`` nearest, by the canonical score, of this scope,
at this snapshot"), of what was read to establish it, and of the numbers the proof rests on. ``Collection.verify``
checks a certificate **without using the search path**: no planner, no index, no fast pass and no kernel. It
rebuilds the scope from the version table, recomputes the returned distances from their definition (a sequential
float64 chain, in plain Python), recomputes *every other row's* distance a second way, and fails if any row outside the
answer is nearer than the k-th hit by more than rounding could explain. So a bug in the engine's pruning, in an index
or in a kernel cannot pass: it is caught by arithmetic the engine did not do.

What a certificate does and does not say (PROVE rules R1, R3, R6):

* It speaks for the **dense stage** of one query: a vector, a filter, a snapshot. A hybrid (text) query is refused
  rather than certified in part.
* "Exact" is relative to the canonical score (``annex.kernel`` docstring), identical on every machine. Rows whose
  distances lie within float64 rounding of the k-th hit are reported as ``ties_within_rounding`` and are not failures:
  their order is decided by the canonical definition, which the verifier re-evaluates exactly for the returned rows.
* The scope is named by a digest of ``(document id, birth sequence)`` of every visible row, so a certificate cannot be
  replayed against a different set of rows.
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, Any

import numpy as np

from .errors import QueryError
from .index.space import ExactSpace
from .query.filter import compile_filter
from .types import Metric

if TYPE_CHECKING:  # pragma: no cover
    from .db import Collection

FORMAT = "annex-certificate/1"
CANONICAL = "annex-canonical-f64-v1"
_U64 = 2.0**-53


def _gamma64(n: int) -> float:
    return n * _U64 / (1.0 - n * _U64)


def scope_digest(pairs: list[tuple[str, int]]) -> str:
    """Digest of the scope: every visible row as ``(document id, birth sequence)``, in sorted order."""
    h = hashlib.sha256()
    for doc_id, born in sorted(pairs):
        h.update(repr((doc_id, int(born))).encode())
        h.update(b"\n")
    return h.hexdigest()


def vectors_digest(rows_in_order: np.ndarray) -> str:
    """Digest of the scope's vectors as stored (float32, little endian), rows in the order of :func:`scope_digest`."""
    return hashlib.sha256(np.ascontiguousarray(rows_in_order, dtype="<f4").tobytes()).hexdigest()


def build_certificate(
    col: Collection,
    proof: dict[str, Any],
    dense: list[tuple[int, float]],
    query: np.ndarray,
    k: int,
    snap: int,
    flt: dict | None,
    keys: np.ndarray,
) -> dict[str, Any]:
    """The certificate of an exact search that has just run (``proof`` comes from :func:`annex.kernel.exact_topk`)."""
    from . import kernel  # local: kernel imports nothing from here

    versions = col._versions
    pairs = [(versions[int(key)].doc_id, versions[int(key)].born) for key in keys.tolist()]
    order = sorted(range(len(pairs)), key=pairs.__getitem__)
    space = col._index.space
    assert isinstance(space, ExactSpace)  # certify=True is refused for other spaces
    stored = space.data[keys[order]] if keys.size else np.empty((0, col.config.dim), np.float32)
    rows = int(keys.size)
    per_row = int(proof.get("bytes_per_row", col.config.dim * 4))
    fast = proof.get("method") == "fast_pass_with_bound"
    return {
        "format": FORMAT,
        "claim": "exact_top_k",
        "canonical": CANONICAL,
        "metric": col.metric.value,
        "dim": col.config.dim,
        "k": int(k),
        "returned": len(dense),
        "snapshot": int(snap),
        "filter": flt,
        "query_sha256": hashlib.sha256(
            np.ascontiguousarray(query, dtype=np.float32).tobytes()
        ).hexdigest(),
        "scope": {
            "rows": rows,
            "digest": scope_digest(pairs),
            "vectors_sha256": vectors_digest(stored),
        },
        "method": proof.get("method", "every_row_canonical"),
        "work": {
            "fast_pass_bytes": rows * per_row if fast else 0,
            "canonical_rows": int(proof.get("candidates", rows)),
            "skipped_by_bound": rows - int(proof.get("candidates", rows)),
            "full_scan_bytes": rows * per_row,
        },
        "bound": {
            "g": proof.get("g"),
            "a": proof.get("a"),
            "threshold": proof.get("threshold"),
        },
        "hits": [
            {"id": versions[int(key)].doc_id, "distance": float(dist).hex()} for key, dist in dense
        ],
        "kernel": {
            k_: v for k_, v in kernel.info().items() if k_ in ("backend", "isa", "native_version")
        },
    }


def _canonical_py(x: np.ndarray, q: np.ndarray, metric: Metric) -> float:
    """The canonical distance by its definition, in plain Python floats: a sequential float64 chain."""
    s = 0.0
    if metric is Metric.L2:
        for a, b in zip(x.tolist(), q.tolist(), strict=True):
            t = float(a) - float(b)
            s += t * t
        return s
    for a, b in zip(x.tolist(), q.tolist(), strict=True):
        s += float(a) * float(b)
    return -s if metric is Metric.DOT else 1.0 - s


def verify_certificate(
    col: Collection, cert: dict[str, Any], vector, confine: dict | None = None
) -> dict[str, Any]:
    """Check ``cert`` for ``vector`` against the rows of ``col``, without the search path. Returns a report;
    ``report["ok"]`` is true only if every check passed. A certificate is untrusted input: whatever is wrong with
    it (missing fields, wrong types) gives ``ok`` false and a reason, never an exception."""
    checks: list[tuple[str, bool, str]] = []
    try:
        return _verify(col, cert, vector, checks, confine)
    except (
        KeyError,
        TypeError,
        AttributeError,
        ValueError,
        IndexError,
        OverflowError,
        RecursionError,
    ) as exc:
        checks.append(("well-formed", False, f"{type(exc).__name__}: {exc}"))
        return {"ok": False, "checks": checks}


def _verify(
    col: Collection,
    cert: dict[str, Any],
    vector,
    checks: list[tuple[str, bool, str]],
    confine: dict | None = None,
) -> dict[str, Any]:

    def check(name: str, ok: bool, detail: str = "") -> bool:
        checks.append((name, bool(ok), detail))
        return bool(ok)

    report: dict[str, Any] = {"ok": False, "checks": checks}
    if not check(
        "format",
        cert.get("format") == FORMAT and cert.get("claim") == "exact_top_k",
        str(cert.get("format")),
    ):
        return report
    if not check(
        "canonical definition", cert.get("canonical") == CANONICAL, str(cert.get("canonical"))
    ):
        return report
    metric = Metric(cert["metric"])
    dim = int(cert["dim"])
    if not check("same collection shape", metric is col.metric and dim == col.config.dim):
        return report
    q = col._prepare(vector)
    check(
        "query matches",
        hashlib.sha256(np.ascontiguousarray(q, dtype=np.float32).tobytes()).hexdigest()
        == cert["query_sha256"],
    )
    snap = int(cert["snapshot"])
    if not check(
        "snapshot is not in the future",
        0 <= snap <= col.current_seq,
        f"{snap} against {col.current_seq}",
    ):
        return report
    filt = compile_filter(cert.get("filter"))
    # a confined verifier (a tenant's) only ever sees the rows it may read, whatever filter the certificate names
    fence = compile_filter(confine) if confine else None

    # the scope, from the version table alone
    with col._lock:
        rows: list[tuple[str, int, np.ndarray]] = []
        for key, ver in col._versions.items():
            if (
                ver.born <= snap < ver.dead
                and (filt.is_trivial or filt.predicate(ver.metadata))
                and (fence is None or fence.predicate(ver.metadata))
            ):
                rows.append(
                    (ver.doc_id, ver.born, np.array(col._index.space.get(key), dtype=np.float32))
                )
    check(
        "scope size",
        len(rows) == int(cert["scope"]["rows"]),
        f"{len(rows)} rows now, {cert['scope']['rows']} certified",
    )
    check("scope digest", scope_digest([(d, b) for d, b, _ in rows]) == cert["scope"]["digest"])
    ordered = sorted(rows, key=lambda r: (r[0], r[1]))
    check(
        "the scope's vectors are the certified ones",
        vectors_digest(
            np.stack([v for _, _, v in ordered]) if ordered else np.empty((0, dim), np.float32)
        )
        == cert["scope"]["vectors_sha256"],
    )

    hits = cert["hits"]
    k = int(cert["k"])
    check(
        "count", len(hits) == min(k, len(rows)), f"{len(hits)} hits for k={k} over {len(rows)} rows"
    )
    by_id = {d: (b, v) for d, b, v in rows}
    if not check("hits are distinct", len({h["id"] for h in hits}) == len(hits)):
        return report
    if not check("hits are in scope", all(h["id"] in by_id for h in hits)) or not rows:
        report["ok"] = all(ok for _, ok, _ in checks)
        return report

    # returned distances: from their definition, bit for bit
    returned: list[float] = []
    exact_all = True
    for h in hits:
        d = _canonical_py(by_id[h["id"]][1], q, metric)
        returned.append(d)
        exact_all &= d.hex() == h["distance"]
    check("returned distances are the canonical values", exact_all)
    check("order", all(returned[i] <= returned[i + 1] for i in range(len(returned) - 1)))

    # completeness: every other row, a second way (float64, numpy's own summation order)
    if hits:
        kth = returned[-1]
        got = {h["id"] for h in hits}
        X = np.stack([v for _, _, v in rows]).astype(np.float64)
        q64 = q.astype(np.float64)
        if metric is Metric.L2:
            d_all = ((X - q64) ** 2).sum(axis=1)
            scale = d_all
        else:
            p = X @ q64
            d_all = -p if metric is Metric.DOT else 1.0 - p
            scale = np.linalg.norm(X, axis=1) * float(np.linalg.norm(q64))
        tol = 4.0 * _gamma64(dim + 3) * np.abs(scale) + dim * 2.0**-100 + 4.0 * _U64 * np.abs(d_all)
        nearer = 0
        ties = 0
        worst = None
        for i, (doc_id, _, _) in enumerate(rows):
            if doc_id in got:
                continue
            if d_all[i] < kth - tol[i]:
                nearer += 1
                worst = doc_id if worst is None else worst
            elif d_all[i] <= kth + tol[i]:
                ties += 1
        check(
            "no row outside the answer is nearer than the k-th hit",
            nearer == 0,
            f"{nearer} nearer, first: {worst}" if nearer else "",
        )
        report["ties_within_rounding"] = ties
        report["rows_checked"] = len(rows)
    report["ok"] = all(ok for _, ok, _ in checks)
    return report


def export_proof_bundle(
    col: Collection, cert: dict[str, Any], vector, confine: dict | None = None
) -> dict[str, Any]:
    """Everything ``tools/verify_certificate.py`` needs, as plain JSON: the certificate, the query as stored, and every row of
    the certified scope (id, birth sequence, the stored float32 vector). The standalone verifier imports nothing from ANNEX."""
    q = col._prepare(vector)
    snap = int(cert["snapshot"])
    filt = compile_filter(cert.get("filter"))
    fence = compile_filter(confine) if confine else None
    rows = []
    with col._lock:
        for key, ver in col._versions.items():
            if (
                ver.born <= snap < ver.dead
                and (filt.is_trivial or filt.predicate(ver.metadata))
                and (fence is None or fence.predicate(ver.metadata))
            ):
                vec = np.array(col._index.space.get(key), dtype=np.float32)
                rows.append(
                    {"id": ver.doc_id, "born": int(ver.born), "vector": [float(v) for v in vec]}
                )
    return {"certificate": cert, "query": [float(v) for v in q], "rows": rows}


def require_certifiable(col: Collection, vector, text) -> None:
    """``certify=True`` applies to a dense query over exact vectors."""
    from .index.space import ExactSpace

    if vector is None or text:
        raise QueryError(
            "certify=True needs a vector query and no text: only the dense stage is certified"
        )
    if not isinstance(col._index.space, ExactSpace):
        raise QueryError(
            "certify=True needs exact (float32) vectors; this collection stores product-quantised codes"
        )
