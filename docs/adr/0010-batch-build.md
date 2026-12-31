# ADR 0010: Build the graph in planned batches, committed in key order

- **Status**: Accepted (built and measured: RESULTS R50, R51)
- **Date**: 2026-12-09
- **Deciders**: @nikhlgoel

## Context

A profile of the build (measurement R50) showed where the time goes once the graph lives in Rust
([ADR 0009](0009-native-hnsw-graph.md)). Of 4.7 s for 20,000 SIFT vectors, 4.6 s are inside the kernel (the Python layer costs
nothing); 94.5 million canonical distances are evaluated, 71% of the cycles; the neighbour-selection heuristic alone is 43%; and the
build runs on one thread of a machine that has sixteen. The distance is the canonical float64 one, which is the engine's contract and
stays. After the exact improvements of R50 (the same graph, 17% faster) the one large lever left that keeps the contract is to use
the cores. But an HNSW insert reads the graph the previous insert wrote, so inserting one key at a time cannot be spread over cores
without changing the answer: the libraries that do it take per-node locks and give a different graph on every run.

## Decision

1. `add_many` (kernel: `Graph::add_batch`) inserts keys in **batches**. A batch is **planned all at once against the graph as it stood
   when the batch began** (each point searches it, which is read-only and runs on every core), each point is also measured, exactly,
   against the earlier points of its own batch (so it does not miss a near neighbour inside the batch), and each chooses its neighbours
   with the same heuristic as `add`. The plans are then **committed in key order**: each point's own links; then the links back to it,
   grouped by the node they go to (a node's list over its cap is chosen again once, not after every link; parallel over nodes); then
   the entry point.
2. **The result is a function of the graph before the call, the keys, their levels and the batch plan, and of nothing else.** Not of the
   thread count, not of which thread took which point. It is the same on every machine and every run. Nothing in a plan or a commit
   depends on the order in which threads finish: results are gathered by index and applied in index order.
3. **A batch of one point is `add`**, neighbour list for neighbour list. This is tested for the machinery itself (`commit_batch` on one
   point at a time equals the sequential graph, with the same distance count), not only for the shortcut.
4. **The plan** (`BatchPlan`): a batch holds at most 1/8 of the nodes already in the graph and at most 512 points, so a small graph is
   built one point at a time and a large one in batches that are a small part of it. The same two numbers are in the Python reference
   (`annex.index.hnsw`), compared by a test.
5. **The Python graph stays the specification.** `HNSWIndex.add_many` implements the same algorithm in plain Python; the native build must equal it,
   neighbour list for neighbour list, on data that ties on purpose, in every metric and under several plans.
6. **Where it is used**: `Collection.upsert_many` (more than one document), the rebuild when a database is opened, `NativeHNSWIndex.add_many`.
   A single `upsert` is `add`, as before. The vector rows of a bulk write are in the index before any version of it is visible.
7. Threads: `ANNEX_BUILD_THREADS` or the `threads` argument; 0 is every core. The graph does not depend on it.

## Alternatives considered

| Option | Why not |
|---|---|
| Per-node locks, as the C++ libraries do | Different graph on every run. The engine's graphs are identical on every machine; a build whose result depends on the scheduler would end that. |
| Speculate: run inserts ahead on a snapshot and redo those that a nearer insert changed | Keeps the sequential graph exactly, but a search reads about 150 neighbour lists and an insert rewrites about 30 nodes, so with a window of 8 most speculations conflict. Little gain for a lot of machinery. Not ruled out for a later window-of-two. |
| Build shards and merge them | The merged graph's quality depends on the merge; a second algorithm to specify and to test. |
| A faster construction distance (fixed-lane float32 that every instruction set emulates exactly) | Still open ([ADR 0009](0009-native-hnsw-graph.md) point 5): it changes every graph once and is a second, orthogonal lever. It composes with this one. Registered as L17. |
| Keep the sequential build and only make it faster | Done first (R50, 17%); the ceiling of one thread is the single-thread throughput of the canonical distance. |

## Consequences

- **Easy:** 20,000 SIFT vectors in 0.57 s on sixteen threads against 3.9 s (and 4.7 s before R50), at equal recall; a reopened database rebuilds
  its graph the same way; determinism holds across thread counts, which hnswlib and FAISS do not offer.
- **Hard:** two graphs exist for the same data: the one `add` makes and the one `add_many` makes. Both are valid, both deterministic, and
  the second depends on how a caller splits its writes (the batch plan is a function of the nodes already present and the size of each
  call). A database reopened after being built by single upserts gets the bulk graph. Recall is the same; the neighbour lists are not.
  (Since 2026-12-31 a reopened database loads the graph it saved, whichever of the two that is, and builds only when it cannot:
  `docs/STORAGE.md`.)
- **Cost accepted:** bulk-built graphs answered queries 2% to 6% slower in alternating runs, with the same degree and the same number of distances
  per query (RESULTS R51); the cause (memory layout of the neighbour lists) is not proven. Registered as L16.
- **If reversed:** `add_many` on a kernel without `add_batch` adds one by one; `ANNEX_BUILD_THREADS=1` still plans in batches (the graph is the
  same), so to get the one-at-a-time graph, call `add`.
