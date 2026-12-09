# Direction: ANNEX is its own system

This is a research project. It is not a faster copy of FAISS, hnswlib or any other vector library, and it is not a
tuning exercise against them. Read this before choosing any task.

## What we are building

A new kind of retrieval engine for AI systems, whose value comes from things the others do not have and cannot easily
add, because they are consequences of how ANNEX works:

- **Answers that can be checked.** An exact answer together with a proof of what was read, what was skipped and why
  (PROVE). Not "probably these".
- **The same answer on every machine.** One canonical definition of a score, bit-identical across CPUs and backends.
- **Data that can really be forgotten.** Erasure from memory, files, replicas and backups, tested on the disk itself.
- **Isolation by construction.** Scopes, principals, quotas; attacks reproduced and closed.
- **Time and history as first-class.** Snapshots, supersede-never-overwrite, event time, who said it (PROVE-M).
- **Merging across devices without losing or resurrecting anything.**
- **Easy to adopt.** Import from other systems, an API that reads naturally, `EXPLAIN` and the proof as standard
  output, and every function a retrieval library has to provide in one place.

The index structure (today an HNSW graph) is one replaceable part. It is a borrowed technique, and the engine's
identity does not depend on it.

## How to choose work

1. Ask first: *what can a user of ANNEX do, or trust, that they cannot with the others?* Prefer work that creates or
   deepens such a capability, even when it makes no benchmark faster.
2. Peers are a **yardstick**, not a blueprint. Compare to see where we stand (speed, recall, build time), record the
   figures with their caveats, and move on. "Within Nx of library X" is never the goal of a task, and a task that is
   only "match library X" is reframed or dropped.
3. Do not adopt a technique because a peer uses it. Adopt it only if it fits ANNEX's own contracts (canonical
   float64 scores, the Python graph as specification, the PROVE rules, filters inside the search, transactions,
   erasure) and the reason is written down. Understand the mechanism before optimising it.
4. Small parts of other systems may be used where they improve ANNEX without changing how it works at its core.
5. Compatibility is part of the product: someone using another system should be able to move to ANNEX, and use it,
   without rewriting their application.

## What the comparison numbers are for

`docs/COMPARISON.md` and the `perf/compare-*` files say how far along the engineering is. They are a progress
reading. They do not decide what to build.

Every change still follows the project rules: a fix lands with a test that fails on the old code, a number must come from a
committed file, rejected experiments are recorded (RESULTS), and the owner decides when to commit.
