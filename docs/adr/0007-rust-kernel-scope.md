# ADR 0007: Put a Rust kernel only where measurement says it wins

- **Status**: Accepted
- **Date**: 2026-09-08
- **Deciders**: @nikhlgoel

## Context

Phase 6 is performance. The obvious plan was "rewrite the distance computations
in Rust with SIMD and get an order of magnitude". Before committing to that, the
operations were measured individually against NumPy.

The result contradicted the plan (`benchmarks/backend_compare.py`, n = 50,000,
dim = 128):

| Operation | NumPy | Rust | Speedup |
|---|---:|---:|---:|
| gather 8 rows | 3.4 µs | 1.6 µs | **2.16×** |
| gather 16 rows | 3.7 µs | 2.2 µs | **1.68×** |
| gather 64 rows | 5.3 µs | 5.8 µs | 0.92× |
| gather 256 rows | 13.3 µs | 19.4 µs | 0.69× |
| scan 50,000 rows | 311 µs | 3,881 µs | **0.08×** |
| top-10 of 50,000 | 96.2 µs | 40.3 µs | **2.38×** |

NumPy's dense scan is a BLAS `sgemv`: multi-threaded, blocked for cache,
hand-tuned AVX. Scalar Rust is not going to beat it, and writing one that could
is a much larger project than this phase. But for the 16–32 neighbours an HNSW
expansion actually touches, `data[keys] @ query` spends most of its time
allocating and filling a temporary that the Rust kernel never creates.

## Decision

Ship `annex-kernel` (PyO3, `kernel/`) and route **only** small gathers
(≤ 48 keys) and top-k selection through it. Dense scans stay on NumPy. The
extension is optional; `annex.kernel` falls back to NumPy, and the test suite
asserts the two backends return identical results.

## Alternatives considered

| Option | Why not |
|---|---|
| Rewrite everything in Rust | Loses to BLAS on the operation that dominates the scan path; large effort for a negative result |
| Use `numba` / Cython | Similar wins, but adds a compiler dependency at *install* time rather than an optional pre-built wheel |
| Do nothing, stay pure Python | Leaves a measured 37% on the table at `ef=128` |
| Hand-write AVX intrinsics | Non-portable, and `std::simd` is still unstable. LLVM's auto-vectoriser gets most of it from four independent accumulators |

## Consequences

- End-to-end: **+15% queries/second at `ef=32`, +37% at `ef=128`**, with recall
  identical to seven decimal places (0.977 and 0.994 either way).
- The pure-Python install keeps working, so the project stays `pip install`-able
  with no toolchain.
- **Accepted cost:** two implementations of the same arithmetic must stay in
  sync. This is mitigated by `tests/test_kernel.py`, which asserts equality
  across the dispatch threshold in both directions.
- Index *construction* is untouched — it is dominated by the Python
  neighbour-selection heuristic, not by distance computation. That is the next
  piece of Phase 6, and it needs the graph itself to cross the FFI boundary.
