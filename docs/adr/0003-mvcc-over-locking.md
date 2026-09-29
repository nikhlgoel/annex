# ADR 0003: Use MVCC versions rather than reader/writer locks

- **Status**: Accepted
- **Date**: 2026-09-08
- **Deciders**: @nikhlgoel

## Context

A vector search engine has a badly asymmetric workload: queries are frequent and
read-only, writes are less frequent but touch the graph structure. A
reader/writer lock would make every query wait behind an insert that is
rewriting neighbour lists.

There is also a capability question. "What would this query have returned before
last week's re-index?" is a question users of retrieval systems genuinely need
answered — for evaluation, for debugging a regression, for reproducibility — and
almost no vector database can answer it.

## Decision

Never mutate a stored vector. An update allocates a new key and stamps the
previous version dead at the committing sequence number. A snapshot is an
integer; a version is visible at snapshot `s` iff `born <= s < dead`.
`vacuum()` reclaims versions below the oldest open snapshot.

## Alternatives considered

| Option | Why not |
|---|---|
| Reader/writer lock | Queries block behind writes; no point-in-time reads at all |
| Copy-on-write of the whole index | Memory doubles on every write batch |
| Append-only with no reclamation | Simple, but memory grows without bound under churn |

## Consequences

- Readers take no lock. The read path's only synchronisation is reading one
  integer.
- Point-in-time reads are free, which turns reproducible retrieval evaluation
  into a feature rather than a research project.
- **Accepted cost:** dead versions occupy graph nodes and vector rows until
  vacuum, and a long-held snapshot pins them. This is the same trade PostgreSQL
  makes, and it has the same failure mode — a forgotten open snapshot bloats
  the index.
- Deletes are tombstones, so a "the bytes are gone" guarantee requires a
  scheduled full compaction. Noted in the roadmap as compliance work.
