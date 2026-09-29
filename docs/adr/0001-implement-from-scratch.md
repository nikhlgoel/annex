# ADR 0001: Implement every layer from scratch rather than wrapping FAISS

- **Status**: Accepted
- **Date**: 2026-09-08
- **Deciders**: @nikhlgoel

## Context

The obvious way to build a vector database is: FAISS or hnswlib for the index,
SQLite or RocksDB for storage, Elasticsearch or `rank_bm25` for the lexical
side. That is the right call for a product with users and a deadline.

This project has a different goal: the artefact is the *understanding* of how
these systems work, demonstrated by a working implementation. A wrapper around
FAISS demonstrates that you can read FAISS's README.

## Decision

Implement the graph index, the quantiser, the write-ahead log, the segment
format, the MVCC layer, the inverted index, the rank fusion, the query planner
and the consensus protocol directly. NumPy is the only runtime dependency of the
core engine; it provides array storage and BLAS, not algorithms.

## Alternatives considered

| Option | Why not |
|---|---|
| Wrap FAISS + SQLite | Fast to build, but the interesting parts become opaque, and every design question has already been answered by someone else |
| Implement the index, buy the storage | The MVCC/snapshot design is entangled with the storage layer; buying half means inheriting the other half's model |
| Implement in C++ from the start | Slower to iterate; the design is the artefact and Python makes the design legible. See [ADR-0007](0007-rust-kernel-scope.md) for where native code did earn its place |

## Consequences

- **Accepted cost:** throughput sits one to two orders of magnitude below a SIMD
  C++ engine. This is stated in the README rather than hidden.
- Every layer is readable and independently testable, which is why the test
  suite can assert things like "a torn WAL write is truncated, not applied".
- Correctness has to be *demonstrated*, not inherited: recall is measured
  against exact brute force in the test suite, not assumed from a library's
  reputation.
- No upstream to blame, and no upstream to wait for.
