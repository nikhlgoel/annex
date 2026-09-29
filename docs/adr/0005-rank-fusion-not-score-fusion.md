# ADR 0005: Fuse hybrid results by rank, not by calibrated score

- **Status**: Accepted
- **Date**: 2026-09-08
- **Deciders**: @nikhlgoel

## Context

Hybrid retrieval has to combine a dense ranking and a lexical ranking. Cosine
similarity lives in `[-1, 1]`; BM25 lives in `[0, ∞)` and its scale moves with
corpus statistics — the same document scores differently after an unrelated
document is added, because `idf` changed.

Linear interpolation (`α·dense + (1-α)·bm25`) therefore needs normalisation,
and normalisation needs a stable reference. Neither is available at query time.

## Decision

Fuse ranks with Reciprocal Rank Fusion:

```
RRF(d) = Σ_r  w_r / (K + rank_r(d)),  K = 60
```

`weighted_fusion()` (min-max normalise, then interpolate) stays available for
callers who genuinely have calibrated scores.

## Alternatives considered

| Option | Why not |
|---|---|
| Weighted sum of raw scores | Incomparable scales; BM25 silently dominates |
| Min-max normalise per query, then interpolate | Normalising over the returned top-k, not the corpus, makes the mapping depend on `k` |
| Train a reranker to combine them | Correct and better, but requires labelled data and a model — see the late-interaction item on the roadmap |

## Consequences

- No calibration parameter to tune, and none to break when the corpus changes.
- Degrades gracefully: if one retriever returns nothing, the fusion is just the
  other one's ranking.
- **Accepted cost:** rank fusion discards score *margins*. A document the dense
  retriever is overwhelmingly confident about is treated the same as its
  merely-first-place neighbour. For applications with a strong, well-calibrated
  scorer, `weighted_fusion` will do better.
- Fused scores are RRF scores (small numbers near `1/K`), not similarities. The
  API documents this rather than rescaling them into a misleading `[0, 1]`.
