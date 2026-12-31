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
0.5) / (df + 0.5))``, terms added in query order. The engine computes the same expression in the same order, so on one
machine its scores and the verifier's agree bit for bit; then the check is exact, and equal scores must keep the engine's
tie rule (ascending birth sequence, the engine's row order). Only ``math.log`` may differ between C libraries, by an ulp or so; when a claimed score is not
the recomputed one bit for bit, it must be within :func:`lexical_slack` of it (a few dozen ulps, what such a ``log`` can
move a score). Even then rows that *score alike* (the same length, and the same counts of query words of the same
document frequencies) get one score from any logarithm, so a claim must give them one score and rank them by the tie rule.
What stays open is a row left out whose score is within the slack of the last hit's and not alike any hit: it is reported
as a tie. That window is the one place a certificate does not pin the answer exactly: closing it needs a BM25 definition
with a portable logarithm.
"""

from __future__ import annotations

import hashlib
import math
from operator import itemgetter
from typing import TYPE_CHECKING, Any

import numpy as np

from .certify import (
    CANONICAL,
    FORMAT,
    FORMATS,
    CertifiedRows,
    _verify,
    bundle_vector,
    certificate_filter,
    count_field,
    framed_digest,
    number_field,
    read_scope,
    read_snapshot,
    scope_digest,
)
from .errors import QueryError
from .query.filter import compile_filter
from .text import Tokenizer
from .text.tokenizer import stem
from .types import Metric
from .util.math import score_from_distance

if TYPE_CHECKING:  # pragma: no cover
    from .db import Collection

BM25 = "annex-bm25-v1"
TOKENIZER = "annex-tok-v2"
K1, B = 1.2, 0.75


def texts_digest(rows: list[tuple[str, int, str]]) -> str:
    """Digest of the corpus texts, rows sorted by ``(id, birth)``, each framed by its length so no two corpora collide."""
    return framed_digest([text for _, _, text in sorted(rows, key=lambda r: (r[0], r[1]))])


def lexical_slack(score: float, n_terms: int) -> float:
    """How far a BM25 score can move when another C library's ``math.log`` gives each idf an ulp or so differently:
    that error carried through the few correctly rounded operations per query term, with a wide margin. Nothing else in
    the definition depends on the platform."""
    return 64.0 * (n_terms + 2) * 2.0**-53 * abs(score)


def bm25_scores(
    corpus: list[tuple[str, int, str]],
    candidates: set[str],
    query: str,
    tok: Tokenizer | None = None,
) -> tuple[dict[str, float], dict[str, tuple]]:
    """Score of every candidate that contains a query word, from the corpus texts alone (the definition, not the index), and
    everything that score depends on but the logarithm: two rows equal in it have equal scores on every machine."""
    tok = tok or Tokenizer()
    terms = tok.tokenize(query)
    n = len(corpus)
    if not terms or n == 0:
        return {}, {}
    # each distinct word is stemmed once (the stemmer is most of the work, and a pure function of the word)
    words = Tokenizer(
        lowercase=tok.lowercase,
        stopwords=tok.stopwords,
        use_stemmer=False,
        min_length=tok.min_length,
    )
    wanted = set(terms)
    asked: dict[str, str | None] = {}  # word -> the query term it counts for, if any
    total = 0
    df = dict.fromkeys(wanted, 0)
    matching: list[
        tuple[str, int, dict[str, int]]
    ] = []  # candidates: (id, length, tf of the terms)
    for doc_id, _, text in corpus:
        found = words.tokenize(text)
        total += len(found)
        tf: dict[str, int] = {}
        for word in found:
            try:
                term = asked[word]
            except KeyError:
                base = stem(word) if tok.use_stemmer else word
                term = asked[word] = base if base in wanted else None
            if term is not None:
                tf[term] = tf.get(term, 0) + 1
        for term in tf:
            df[term] += 1
        if tf and doc_id in candidates:
            matching.append((doc_id, len(found), tf))
    avgdl = (total / n) or 1.0
    idf = {t: math.log(1.0 + (n - d_f + 0.5) / (d_f + 0.5)) for t, d_f in df.items() if d_f}
    out: dict[str, float] = {}
    alike: dict[str, tuple] = {}
    for doc_id, dl, tf in matching:
        score = 0.0
        for t in terms:  # in query order, a repeated term again
            f = tf.get(t)
            if f:
                score += idf[t] * (f * (K1 + 1.0)) / (f + K1 * (1.0 - B + B * dl / avgdl))
        out[doc_id] = score
        alike[doc_id] = (dl, *((df[t], tf[t]) for t in terms if t in tf))
    return out, alike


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
    corpus_keys: np.ndarray,
    candidate_keys: np.ndarray,
    snap: int,
    flt: dict | None,
    corpus_filter: dict | None,
    k: int,
    fetch_k: int,
    rrf_k: float,
    weights: list[float],
    query: np.ndarray | None,
    name: int | None = None,
) -> dict[str, Any]:
    v = col._versions
    corpus = CertifiedRows(col, corpus_keys, numbered=name is not None)
    cands = CertifiedRows(col, candidate_keys, numbered=name is not None)
    return {
        "format": FORMAT,
        "claim": "exact_hybrid",
        "canonical": CANONICAL,
        "metric": col.metric.value,
        "dim": col.config.dim,
        "k": int(k),
        "snapshot": int(snap) if name is None else name,
        **({} if name is None else {"numbering": "scope"}),
        "filter": certificate_filter(flt),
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
            "corpus_filter": certificate_filter(corpus_filter),
            "corpus": {
                "rows": len(corpus),
                "digest": corpus.scope(),
                "texts_sha256": corpus.texts(),
                **({} if name is None else {"order_sha256": corpus.insertion_order()}),
            },
            "candidates": {"rows": len(cands), "digest": cands.scope()},
            "hits": [{"id": v[x].doc_id, "score": float(s).hex()} for x, s in lexical],
        },
        "hits": [{"id": v[x].doc_id, "score": float(s).hex()} for x, s in ranked],
    }


def _rows(col: Collection, cert: dict[str, Any], confine: dict | None):
    """Corpus rows ``(id, born, text)`` and candidate ids, rebuilt from the version table by the certificate's own filters,
    confined to what the verifier may read."""
    snap, number = read_snapshot(col, cert)
    filt = compile_filter(cert["filter"])  # null when there was none, never absent
    cfilt = compile_filter(cert["lexical"].get("corpus_filter"))
    fence = compile_filter(confine) if confine else None

    def scope(
        items: list[tuple[int, Any]],
    ):  # (each predicate is run: a filter with no clauses may match nothing)
        corpus: list[tuple[str, int, str]] = []
        cands: list[tuple[str, int]] = []
        for _, ver in sorted(items, key=itemgetter(0)):  # in insertion order, the tie rule
            if not ver.text:
                continue
            if fence is not None and not fence.predicate(ver.metadata):
                continue
            if not cfilt.predicate(ver.metadata):
                continue
            corpus.append((ver.doc_id, number(ver), ver.text))
            if filt.predicate(ver.metadata):
                cands.append((ver.doc_id, number(ver)))
        return corpus, cands

    return read_scope(col, snap, scope)


def check_lexical(
    check,
    scores: dict[str, float],
    claimed: list[tuple[str, float]],
    fetch_k: int,
    n_terms: int,
    births: dict[str, int] | None,
    alike: dict[str, tuple] | None = None,
) -> int:
    """The lexical top-F against every candidate's recomputed score. ``births`` (id to birth sequence) is the
    engine's tie rule, the older row first; without it equal scores are accepted in any order. ``alike`` comes with the
    scores (:func:`bm25_scores`). Returns the number of ties left out of the list."""
    rec = [scores.get(d) for d, _ in claimed]
    if not check(
        "lexical scores are the recomputed values",
        all(
            r is not None and abs(r - s) <= lexical_slack(r, n_terms)
            for r, (_, s) in zip(rec, claimed, strict=True)
        ),
    ):
        return 0
    recomputed = [r for r in rec if r is not None]  # none is None here: the check above passed
    # bit for bit: the verifier's arithmetic is the engine's (same logarithm), so nothing is left to rounding
    same = all(r == s for r, (_, s) in zip(rec, claimed, strict=True))

    def first(a: str, sa: float, b: str, sb: float) -> bool | None:
        """Does ``a`` rank before ``b``, by scores of one machine? ``None``: they are equal and there is no tie rule."""
        if sa != sb:
            return sa > sb
        return None if births is None else births[a] < births[b]

    # the claimed scores are all of the machine that searched, whatever its logarithm: their order is exact
    check(
        "lexical order",
        all(first(*claimed[i], *claimed[i + 1]) is not False for i in range(len(claimed) - 1)),
    )
    of: dict[tuple, float] = {}  # and what it gave one row it gave every row that scores alike
    if alike is not None:
        check(
            "lexical hits that score alike have one score",
            all(of.setdefault(alike[d], s) == s for d, s in claimed),
        )
    ties = 0
    if claimed:
        got = {d for d, _ in claimed}
        worse = []
        if len(claimed) < fetch_k:
            worse = [d for d in scores if d not in got]
        else:
            low = min(recomputed)
            for d, s in scores.items():
                if d in got:
                    continue
                there = s if same else None if alike is None else of.get(alike[d])
                verdict: bool | None
                if there is not None:
                    verdict = first(d, there, *claimed[-1])
                elif abs(s - low) > lexical_slack(s, n_terms) + lexical_slack(low, n_terms):
                    verdict = s > low
                else:
                    verdict = None  # too close to say
                if verdict:
                    worse.append(d)
                elif verdict is None:
                    ties += 1
        check(
            "no candidate left out scores above the last lexical hit",
            not worse,
            f"{len(worse)} left out, first: {worse[:1]}",
        )
    else:
        check("no candidate matches the query when the lexical list is empty", not scores)
    return ties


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

    if not check("format", cert.get("format") in FORMATS and cert.get("claim") == "exact_hybrid"):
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
    snap, _ = read_snapshot(col, cert)
    k = count_field(cert["k"], "k", least=1)
    fetch_k = count_field(fusion["fetch_k"], "fusion.fetch_k", least=1)
    rrf_k = number_field(fusion["rrf_k"], "fusion.rrf_k")
    weights = fusion["weights"]
    if type(weights) is not list or len(weights) != 2:
        raise TypeError(f"fusion.weights must be a list of two numbers, got {weights!r}")
    weights = [number_field(x, "fusion.weights") for x in weights]
    dim = count_field(cert["dim"], "dim", least=1)
    corpus_rows = count_field(lex["corpus"]["rows"], "lexical.corpus.rows")
    cand_rows = count_field(lex["candidates"]["rows"], "lexical.candidates.rows")
    if not check("snapshot is not in the future", 0 <= snap <= col.current_seq):
        return report
    check("fetch depth covers k", fetch_k >= k >= 1, f"fetch_k={fetch_k}, k={k}")
    metric = Metric(cert["metric"])
    check("same collection shape", metric is col.metric and dim == col.config.dim)

    corpus, cands = _rows(col, cert, confine)
    cand_ids = {d for d, _ in cands}
    check(
        "corpus size and digest",
        len(corpus) == corpus_rows
        and scope_digest([(d, b) for d, b, _ in corpus], cert["format"]) == lex["corpus"]["digest"],
        f"{len(corpus)} rows now, {corpus_rows} certified",
    )
    check(
        "corpus texts are the certified ones", texts_digest(corpus) == lex["corpus"]["texts_sha256"]
    )
    if (
        cert.get("numbering") is None
    ):  # (a claim that signs an order is numbered by versions, and says so)
        check("numbering is stated", "order_sha256" not in cert["lexical"]["corpus"])
    else:
        check(
            "insertion order is the certified one",
            framed_digest([d for d, _, _ in corpus]) == cert["lexical"]["corpus"]["order_sha256"],
        )
    check(
        "candidates are the corpus rows that pass the filter",
        len(cands) == cand_rows
        and scope_digest(cands, cert["format"]) == lex["candidates"]["digest"],
    )

    # the lexical stage, from the texts alone
    tok = Tokenizer()
    scores, alike = bm25_scores(corpus, cand_ids, text, tok)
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
    report["lexical_ties_within_rounding"] = check_lexical(
        check,
        scores,
        claimed,
        fetch_k,
        len(tok.tokenize(text)),
        {d: i for i, (d, _, _) in enumerate(corpus)},  # insertion order
        alike,
    )

    # the dense stage
    dense_cert = cert.get("dense")
    dense_list: list[tuple[str, float]] | None = None
    if dense_cert is not None and vector is None:
        check("a query vector is needed for the dense stage", False)
        return report
    if dense_cert is not None and dense_cert.get("numbering") != cert.get("numbering"):
        check("the dense stage is numbered as the claim is", False)
        return report
    if dense_cert is not None and dense_cert.get("format") != cert["format"]:
        check("the dense stage has the claim's format", False)
        return report
    if dense_cert is not None:
        sub: list[tuple[str, bool, str]] = []
        sub_report = _verify(col, dense_cert, vector, sub, confine)
        checks.extend((f"dense: {n}", ok, d) for n, ok, d in sub)
        check(
            "the dense stage is an exact top-F of the same query, filter and snapshot",
            sub_report["ok"]
            and count_field(dense_cert["k"], "dense.k") == fetch_k
            and dense_cert["filter"] == cert["filter"]
            and count_field(dense_cert["snapshot"], "dense.snapshot")
            == count_field(cert["snapshot"], "snapshot")
            and dense_cert["query_sha256"] == cert["query_sha256"],
        )
        dense_list = [(h["id"], float.fromhex(h["distance"])) for h in dense_cert["hits"]]
    else:
        check("a text-only claim has no query vector", cert.get("query_sha256") is None)

    # the fusion
    want = fuse(dense_list, claimed, k, rrf_k, weights, metric)
    got_hits = [(h["id"], h["score"]) for h in cert["hits"]]
    check(
        "the answer is the fusion of the two certified lists",
        got_hits == [(d, float(s).hex()) for d, s in want],
    )
    report["ok"] = all(ok for _, ok, _ in checks)
    report["rows_checked"] = len(corpus)
    return report


def export_hybrid_bundle(
    col: Collection, cert: dict[str, Any], vector, confine: dict | None, *, compact: bool = False
) -> dict[str, Any]:
    """Everything ``tools/verify_certificate.py`` needs for a hybrid claim. Every row of the corpus, and of the dense scope,
    once, with flags saying which sets it belongs to."""
    q = col._prepare(vector) if vector is not None else None
    snap, number = read_snapshot(col, cert)
    if snap < 0:
        raise QueryError("the certificate names a snapshot this collection never issued")
    filt = compile_filter(cert.get("filter"))
    cfilt = compile_filter(cert["lexical"].get("corpus_filter"))
    fence = compile_filter(confine) if confine else None

    def scope(items: list[tuple[int, Any]]) -> list[dict[str, Any]]:
        found = []
        for key, ver in sorted(items, key=itemgetter(0)):  # in insertion order, the tie rule
            meta = ver.metadata
            if fence is not None and not fence.predicate(meta):
                continue
            passes = filt.predicate(meta)
            in_corpus = bool(ver.text) and cfilt.predicate(meta)
            in_dense = cert.get("dense") is not None and passes
            if not (in_corpus or in_dense):
                continue
            found.append(
                {
                    "id": ver.doc_id,
                    "born": number(ver),
                    "dense": in_dense,
                    "corpus": in_corpus,
                    "candidate": in_corpus and passes,
                    "text": ver.text if in_corpus else None,
                    "vector": bundle_vector(col._index.space.get(key), compact)
                    if in_dense
                    else None,
                }
            )
        return found

    rows = read_scope(col, snap, scope)
    return {
        "certificate": cert,
        "query": None if q is None else bundle_vector(q, compact),
        "rows": rows,
    }
