# ADR 0009: Let the HNSW graph live in the Rust kernel, behind one call per operation

- **Status**: Accepted (steps 1 to 4 built and measured: RESULTS R22)
- **Date**: 2026-12-03
- **Deciders**: @nikhlgoel

## Context

[ADR 0007](0007-rust-kernel-scope.md) put Rust where measurement said it wins: small gathers and top-k. That
decision stands. A profile taken on 2026-12-03 ([RESULTS R21](../../benchmarks/experiments/RESULTS.md)) shows what
it left behind. Building an HNSW index of 3,000 vectors spends **13% of its time inside the kernel**; the other
87% is Python: the loops of the neighbour heuristic and of the in-graph search, and the conversion of arrays on
**546 kernel calls per insert**. Against hnswlib and FAISS on the same data (`benchmarks/baseline-sift-n20000.json`)
Annex queries 24 times slower and builds 37 times slower.

The kernel is not the problem and is not too small: it has three files (bindings, portable core, SIMD paths).
The **boundary** is too fine. Python asks Rust for a handful of distances, hundreds of times per operation.

One property must survive any change. The graph is built from **canonical float64 distances** (sequential sum,
no FMA), so the graph itself, not only the final scores, is identical on every backend and CPU
([PROVE R1](../framework/PROVE.md)). hnswlib and FAISS do not offer that.

## Decision

1. The graph operations **insert, search, remove and purge** run in Rust as one call each. A native `Graph`
   object owns the adjacency lists, the levels, the entry point and the deleted flags. Python keeps what is
   database semantics: vector storage and growth (`ExactSpace`), transactions, MVCC visibility, filters, scopes,
   erasure orchestration, hybrid search, the planner.
2. **The determinism contract does not change in this step.** The native graph uses the same canonical distance
   functions (`core::canon_distance`) that Python reaches through `canon_gather`, with the same tie-breaking:
   heaps ordered by `(distance, key)` exactly as Python's `heapq` orders tuples, the first minimal element in the
   greedy descent, a stable choice of entry point after a removal. Under this contract **the native graph must
   equal the Python graph neighbour list for neighbour list**. The Python implementation stays in the tree as the
   reference, the NumPy-only fallback, and the oracle of the differential tests.
3. **What crosses the boundary:** the vector matrix (a read-only view of `ExactSpace`'s array), the query, the key
   and its level. The level is drawn in Python from the existing `random.Random(seed)`, so the random stream is
   unchanged and no Mersenne Twister is reimplemented. Visibility and filters cross as a callback for now (a
   Python callable, called only for result candidates); bitsets come in a later step.
4. **Scope of the first step:** exact (`float32`) spaces only. Product-quantised spaces keep the Python graph.
   The GIL is held during graph calls, as it effectively is today; releasing it is a separate decision, because
   readers and writers share the object.
5. A **faster construction distance** (a fixed-lane float32 reduction that every instruction set emulates exactly,
   so it is still bit-identical on x86 and ARM) is *not* part of this decision. It changes every graph once, so it
   is decided after the native graph exists and its cost is measured.

## Alternatives considered

| Option | Why not |
|---|---|
| Keep optimising the Python loops (for example, one pairwise matrix per neighbour selection) | Worth one cheap measurement, but 87% of the time is interpreter overhead and conversion on 1.6 million tiny calls. It cannot approach the C++ libraries. |
| Replace the graph with an existing Rust crate (`hnsw_rs`, `usearch` bindings) | It would give up the canonical-distance contract and the dense-key design, and add a dependency the project cannot audit the way it audits its own arithmetic. |
| Change the construction distance to float32 SIMD at the same time | Two changes at once: the graphs would differ from the Python ones, so the differential test, which is the proof the port is faithful, would be lost. |
| Release the GIL in graph calls now | Readers and writers share one object; releasing the GIL turns an interleaving that is harmless today into a data race or a borrow error. Needs its own design. |

## Consequences

- **Easy:** the speed-up the profile predicts (most of the 87%) without changing any result; a differential test
  against the existing implementation; every existing test and digest suite keeps its meaning.
- **Hard:** two implementations of the same graph to keep equal. The cost is accepted on purpose: the Python one
  is the specification, and a test fails if they ever diverge.
- **Cost knowingly accepted:** the first step will not reach the C++ libraries. The target in
  [issue #42](https://github.com/nikhlgoel/annex/issues/42) is a build within 3x of hnswlib and a third of its
  queries per second at equal recall, in a committed result file; the SIMD distance (point 5) is how the rest is
  closed.
- **If reversed:** the Python path never went away; switching off the native graph is one environment variable
  (`ANNEX_NATIVE_GRAPH=0`).

## Outcome (2026-12-03)

Built as decided and measured in [RESULTS R22](../../benchmarks/experiments/RESULTS.md): the native graph equals the
Python graph (22 differential tests, each checked against a deliberate mistake), builds the benchmark index 8.2 times
faster (9.48 s against 77.6 s) and answers 5.9 to 6.9 times faster at identical recall. The first step did not need the
SIMD construction distance to get most of the gain, which supports having left it out. What the step also settled:
the mutex that guards a graph is waited on with the GIL released, because the engine searches without its collection
lock; a search whose predicate is a boolean mask (the common, unfiltered case) never calls back into Python.

Follow-up, same day (T056, [RESULTS R24](../../benchmarks/experiments/RESULTS.md)): the port had evaluated neighbour
distances one row at a time where the Python index evaluates a batch; using `canon_gather` (the same bits, eight rows
interleaved) took the build from 9.52 s to 8.24 s and ef = 32 queries from 11,753 to 16,185 per second, medians of an
alternating old-against-new run. Against hnswlib the build is still 4.0 times slower (the target was 3), because an
insert makes 5,627 distance evaluations at 72 ns each. Decision (b), the fixed-lane float32 construction distance,
stays deferred. The AVX2 canonical gather (T057, RESULTS R25) followed: the same bits and the same graph, the build
8.37 s to 5.98 s and ef = 64 queries +30% in an alternating run, and the build 2.84 times hnswlib's in two same-run
comparisons, inside the target of 3. It is `canon_groups` in `kernel/src/core.rs`, selected at run time, and
`ANNEX_KERNEL_ISA=scalar` still gives the reference arithmetic. Decision (b) is not needed for the target and stays
deferred.
