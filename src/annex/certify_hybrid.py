"""Certified hybrid search: the text stage and the fusion, on top of the certified dense stage.

``Collection.search(vector, text=..., certify=True)`` answers exactly and attaches a certificate with ``claim: "exact_hybrid"``.
It says: *the answer is the reciprocal-rank fusion of the exact top-F dense hits and the exact top-F BM25 hits of this scope,
at this snapshot*. Three parts, each checkable without the search path:

* **dense**: an ordinary ``exact_top_k`` certificate with ``k = F`` (see :mod:`annex.certify`);
* **lexical**: the BM25 top-F. BM25 needs corpus statistics (the number of documents, their average length, the document
  frequency of each query word), so the certificate names the *corpus* they come from (every visible document with text
  that the caller may read, whatever the query's filter) by a digest of ``(id, birth)`` and of the texts, and the *candidates*
  (corpus rows that also pass the filter) by a digest of ``(id, birth)``. The verifier recomputes every candidate's score from
  its text, and fails if any candidate left out of the list scores higher than the F-th;
* **fusion**: the answer is recomputed from the two certified lists by the stated rule (the arithmetic is exact: sums and
  quotients of the ranks), including the cases where one stage is empty.

BM25 is defined here, not by the index: ``annex-bm25-v1`` with the tokenizer ``annex-tok-v2`` (lowercase and word characters from tables frozen from Unicode 16.0.0, the stop list and light suffix stripper of :mod:`annex.text.tokenizer`; independent of the runtime, ``spec/TOKENIZER.md``), ``k1 = 1.2``, ``b = 0.75``, ``idf = ln(1 + (N - df +
0.5) / (df + 0.5))``, terms added in query order. Scores are compared with a relative tolerance of 1e-12 (``math.log`` may
differ by an ulp between C libraries); ties within it are reported, as for the dense stage.
"""

from __future__ import annotations

import hashlib
import math
from typing import TYPE_CHECKING, Any

import numpy as np

from .certify import CANONICAL, FORMAT, _verify, scope_digest
from .query.filter import compile_filter
from .text import Tokenizer
from .types import Metric
from .util.math import score_from_distance

if TYPE_CHECKING:  # pragma: no cover
    from .db import Collection

BM25 = "annex-bm25-v1"
TOKENIZER = "annex-tok-v2"
K1, B = 1.2, 0.75
RTOL = 1e-12


def texts_digest(rows: list[tuple[str, int, str]]) -> str:
    """Digest of the corpus texts, rows sorted by ``(id, birth)``, each framed by its length so no two corpora collide."""
    h = hashlib.sha256()
    for _, _, text in sorted(rows, key=lambda r: (r[0], r[1])):
        raw = text.encode("utf-8")
        h.update(len(raw).to_bytes(8, "little"))
        h.update(raw)
    return h.hexdigest()


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= RTOL * max(1.0, abs(b))


def bm25_scores(
    corpus: list[tuple[str, int, str]],
    candidates: set[str],
    query: str,
    tok: Tokenizer | None = None,
) -> dict[str, float]:
    """Score of every candidate that contains a query word, from the corpus texts alone (the definition, not the index)."""
    tok = tok or Tokenizer()
    terms = tok.tokenize(query)
    toks = {d: tok.tokenize(t) for d, _, t in corpus}
    n = len(toks)
    if not terms or n == 0:
        return {}
    total = sum(len(t) for t in toks.values())
    avgdl = ((total / n) or 1.0) if n else 1.0
    df: dict[str, int] = {}
    for t in toks.values():
        for w in set(t):
            df[w] = df.get(w, 0) + 1
    out: dict[str, float] = {}
    for term in terms:
        d_f = df.get(term, 0)
        if d_f == 0:
            continue
        idf = math.log(1.0 + (n - d_f + 0.5) / (d_f + 0.5))
        for doc in candidates:
            tf = toks[doc].count(term)
            if tf == 0:
                continue
            dl = len(toks[doc])
            out[doc] = out.get(doc, 0.0) + idf * (tf * (K1 + 1.0)) / (
                tf + K1 * (1.0 - B + B * dl / avgdl)
            )
    return out


def fuse(
    dense: list[tuple[str, float]] | None,
    lexical: list[tuple[str, float]],
    k: int,
    rrf_k: float,
    weights: list[float],
    metric: Metric,
) -> list[tuple[str, float]]:
    """The engine's merge rule, over document ids: what ``Collection._merge`` does with the two lists."""
    if dense is None:
        return lexical[:k]
    if not lexical:
        return [(d, float(score_from_distance(dist, metric))) for d, dist in dense[:k]]
    if not dense:
        return lexical[:k]
    fused: dict[str, float] = {}
    for w, ranking in zip(weights, (dense, lexical), strict=True):
        for rank, (doc, _) in enumerate(ranking):
            fused[doc] = fused.get(doc, 0.0) + w / (rrf_k + rank + 1.0)
    return sorted(fused.items(), key=lambda kv: -kv[1])[:k]


def build_hybrid_certificate(
    col: Collection,
    *,
    dense_cert: dict[str, Any] | None,
    text: str,
    lexical: list[tuple[int, float]],
    ranked: list[tuple[int, float]],
    corpus_keys: list[int],
    candidate_keys: list[int],
    snap: int,
    flt: dict | None,
    corpus_filter: dict | None,
    k: int,
    fetch_k: int,
    rrf_k: float,
    weights: list[float],
    query: np.ndarray | None,
) -> dict[str, Any]:
    v = col._versions
    corpus = [(v[x].doc_id, v[x].born, v[x].text or "") for x in corpus_keys]
    cands = [(v[x].doc_id, v[x].born) for x in candidate_keys]
    return {
        "format": FORMAT,
        "claim": "exact_hybrid",
        "canonical": CANONICAL,
        "metric": col.metric.value,
        "dim": col.config.dim,
        "k": int(k),
        "snapshot": int(snap),
        "filter": flt,
        "text": text,
        "query_sha256": None
        if query is None
        else hashlib.sha256(np.ascontiguousarray(query, dtype=np.float32).tobytes()).hexdigest(),
        "fusion": {
            "rule": "annex-rrf-v1",
            "rrf_k": float(rrf_k),
            "weights": [float(x) for x in weights],
            "fetch_k": int(fetch_k),
        },
        "dense": dense_cert,
        "lexical": {
            "definition": BM25,
            "tokenizer": TOKENIZER,
            "k1": K1,
            "b": B,
            "corpus_filter": corpus_filter,
            "corpus": {
                "rows": len(corpus),
                "digest": scope_digest([(d, b) for d, b, _ in corpus]),
                "texts_sha256": texts_digest(corpus),
            },
            "candidates": {"rows": len(cands), "digest": scope_digest(cands)},
            "hits": [{"id": v[x].doc_id, "score": float(s).hex()} for x, s in lexical],
        },
        "hits": [{"id": v[x].doc_id, "score": float(s).hex()} for x, s in ranked],
    }


def _rows(col: Collection, cert: dict[str, Any], confine: dict | None):
    """Corpus rows ``(id, born, text)`` and candidate ids, rebuilt from the version table by the certificate's own filters,
    confined to what the verifier may read."""
    snap = int(cert["snapshot"])
    filt = compile_filter(cert.get("filter"))
    cfilt = compile_filter(cert["lexical"].get("corpus_filter"))
    fence = compile_filter(confine) if confine else None
    corpus: list[tuple[str, int, str]] = []
    cands: list[tuple[str, int]] = []
    with col._lock:
        for ver in col._versions.values():
            if not (ver.born <= snap < ver.dead) or not ver.text:
                continue
            if fence is not None and not fence.predicate(ver.metadata):
                continue
            if not cfilt.is_trivial and not cfilt.predicate(ver.metadata):
                continue
            corpus.append((ver.doc_id, int(ver.born), ver.text))
            if filt.is_trivial or filt.predicate(ver.metadata):
                cands.append((ver.doc_id, int(ver.born)))
    return corpus, cands


def verify_hybrid(
    col: Collection,
    cert: dict[str, Any],
    vector,
    checks: list[tuple[str, bool, str]],
    confine: dict | None,
) -> dict[str, Any]:
    report: dict[str, Any] = {"ok": False, "checks": checks}

    def check(name: str, ok: bool, detail: str = "") -> bool:
        checks.append((name, bool(ok), detail))
        return bool(ok)

    if not check("format", cert.get("format") == FORMAT and cert.get("claim") == "exact_hybrid"):
        return report
    if not check("canonical definition", cert.get("canonical") == CANONICAL):
        return report
    lex, fusion = cert["lexical"], cert["fusion"]
    if not check(
        "lexical definition",
        lex.get("definition") == BM25
        and lex.get("tokenizer") == TOKENIZER
        and lex.get("k1") == K1
        and lex.get("b") == B,
    ):
        return report
    if not check("fusion rule", fusion.get("rule") == "annex-rrf-v1"):
        return report
    text = cert["text"]
    if not check("the query text is a string", isinstance(text, str)):
        return report
    snap, k, fetch_k = int(cert["snapshot"]), int(cert["k"]), int(fusion["fetch_k"])
    if not check("snapshot is not in the future", 0 <= snap <= col.current_seq):
        return report
    check("fetch depth covers k", fetch_k >= k >= 1, f"fetch_k={fetch_k}, k={k}")
    metric = Metric(cert["metric"])
    check(
        "same collection shape",
        metric is col.metric and int(cert["dim"]) == col.config.dim,
    )

    corpus, cands = _rows(col, cert, confine)
    cand_ids = {d for d, _ in cands}
    check(
        "corpus size and digest",
        len(corpus) == int(lex["corpus"]["rows"])
        and scope_digest([(d, b) for d, b, _ in corpus]) == lex["corpus"]["digest"],
        f"{len(corpus)} rows now, {lex['corpus']['rows']} certified",
    )
    check(
        "corpus texts are the certified ones", texts_digest(corpus) == lex["corpus"]["texts_sha256"]
    )
    check(
        "candidates are the corpus rows that pass the filter",
        len(cands) == int(lex["candidates"]["rows"])
        and scope_digest(cands) == lex["candidates"]["digest"],
    )

    # the lexical stage, from the texts alone
    scores = bm25_scores(corpus, cand_ids, text)
    claimed = [(h["id"], float.fromhex(h["score"])) for h in lex["hits"]]
    ids = [d for d, _ in claimed]
    if not check(
        "lexical hits are distinct candidates", len(set(ids)) == len(ids) and set(ids) <= cand_ids
    ):
        return report
    check(
        "lexical count",
        len(claimed) == min(fetch_k, len(scores)),
        f"{len(claimed)} hits, {len(scores)} candidates match, depth {fetch_k}",
    )
    check(
        "lexical scores are the recomputed values",
        all(d in scores and _close(scores[d], s) for d, s in claimed),
    )
    check(
        "lexical order",
        all(claimed[i][1] >= claimed[i + 1][1] * (1 - RTOL) for i in range(len(claimed) - 1)),
    )
    if claimed:
        kth = min(scores.get(d, math.inf) for d, _ in claimed)
        got = set(ids)
        if len(claimed) < fetch_k:
            worse = [d for d in scores if d not in got]
        else:
            worse = [d for d, s in scores.items() if d not in got and s > kth * (1 + RTOL) + RTOL]
        check(
            "no candidate left out scores above the last lexical hit",
            not worse,
            f"{len(worse)} left out, first: {worse[:1]}",
        )
        report["lexical_ties_within_rounding"] = sum(
            1 for d, s in scores.items() if d not in got and _close(s, kth)
        )
    else:
        check("no candidate matches the query when the lexical list is empty", not scores)

    # the dense stage
    dense_cert = cert.get("dense")
    dense_list: list[tuple[str, float]] | None = None
    if dense_cert is not None and vector is None:
        check("a query vector is needed for the dense stage", False)
        return report
    if dense_cert is not None:
        sub: list[tuple[str, bool, str]] = []
        sub_report = _verify(col, dense_cert, vector, sub, confine)
        checks.extend((f"dense: {n}", ok, d) for n, ok, d in sub)
        check(
            "the dense stage is an exact top-F of the same query, filter and snapshot",
            sub_report["ok"]
            and int(dense_cert["k"]) == fetch_k
            and dense_cert["filter"] == cert.get("filter")
            and int(dense_cert["snapshot"]) == snap
            and dense_cert["query_sha256"] == cert["query_sha256"],
        )
        dense_list = [(h["id"], float.fromhex(h["distance"])) for h in dense_cert["hits"]]
    else:
        check("a text-only claim has no query vector", cert.get("query_sha256") is None)

    # the fusion
    want = fuse(
        dense_list,
        claimed,
        k,
        float(fusion["rrf_k"]),
        [float(x) for x in fusion["weights"]],
        metric,
    )
    got_hits = [(h["id"], h["score"]) for h in cert["hits"]]
    check(
        "the answer is the fusion of the two certified lists",
        got_hits == [(d, float(s).hex()) for d, s in want],
    )
    report["ok"] = all(ok for _, ok, _ in checks)
    report["rows_checked"] = len(corpus)
    return report


def export_hybrid_bundle(
    col: Collection, cert: dict[str, Any], vector, confine: dict | None
) -> dict[str, Any]:
    """Everything ``tools/verify_certificate.py`` needs for a hybrid claim. Every row of the corpus, and of the dense scope,
    once, with flags saying which sets it belongs to."""
    q = col._prepare(vector) if vector is not None else None
    snap = int(cert["snapshot"])
    filt = compile_filter(cert.get("filter"))
    cfilt = compile_filter(cert["lexical"].get("corpus_filter"))
    fence = compile_filter(confine) if confine else None
    rows = []
    with col._lock:
        for key, ver in col._versions.items():
            if not (ver.born <= snap < ver.dead):
                continue
            meta = ver.metadata
            if fence is not None and not fence.predicate(meta):
                continue
            passes = filt.is_trivial or filt.predicate(meta)
            in_corpus = bool(ver.text) and (cfilt.is_trivial or cfilt.predicate(meta))
            in_dense = cert.get("dense") is not None and passes
            if not (in_corpus or in_dense):
                continue
            rows.append(
                {
                    "id": ver.doc_id,
                    "born": int(ver.born),
                    "dense": in_dense,
                    "corpus": in_corpus,
                    "candidate": in_corpus and passes,
                    "text": ver.text if in_corpus else None,
                    "vector": [
                        float(x) for x in np.array(col._index.space.get(key), dtype=np.float32)
                    ]
                    if in_dense
                    else None,
                }
            )
    return {
        "certificate": cert,
        "query": None if q is None else [float(x) for x in q],
        "rows": rows,
    }
