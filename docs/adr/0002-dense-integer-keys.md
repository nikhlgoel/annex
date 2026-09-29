# ADR 0002: Address every subsystem by a dense integer key

- **Status**: Accepted
- **Date**: 2026-09-08
- **Deciders**: @nikhlgoel

## Context

The engine has four subsystems that must agree on what a document is: the HNSW
graph, the BM25 inverted index, the MVCC version table, and the storage layer.
Documents are identified externally by a user-supplied string id.

If every subsystem keys on the string, then every graph hop, every posting-list
entry and every visibility check does a Python dict lookup and a hash of a
string — on the hot path, thousands of times per query.

## Decision

Assign each *document version* a dense integer key, allocated in order from
zero. The graph, the inverted index and the version table all address that
integer. The vector store is a NumPy matrix indexed by it, so a gather is a
fancy-index rather than a lookup loop. String ids exist only at the API surface,
in one `dict[str, int]`.

## Alternatives considered

| Option | Why not |
|---|---|
| Key everything on the string id | Hashing and dict lookups on every graph hop; no vectorised gather is possible |
| Key on a hash of the id | Collisions, and no contiguity, so the vector store stays a dict |
| Key on the storage sequence number | Sequence numbers are sparse after deletes, so the vector matrix would be full of holes |

## Consequences

- Distances for a whole neighbourhood are one NumPy call, which is what makes a
  pure-Python graph walk viable at all.
- Visibility (`born <= snapshot < dead`) is two integer comparisons, so it can
  run *inside* the traversal rather than as a post-filter.
- **Accepted cost:** keys are per *version*, not per document, so an updated
  document leaves its old key behind until `vacuum()` reclaims it. The vector
  matrix therefore grows with the update rate, not the document count.
- `rebuild_index()` exists specifically to re-densify after heavy churn.
