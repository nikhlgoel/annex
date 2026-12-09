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

## The ambition, and what a limit is (owner, 2026-12-09)

ANNEX is meant to become the retrieval and memory layer that anyone building AI systems reaches for first: agent
memory, platforms, research, products, in any industry. The model is what Transformers is to models: the library the
field builds on. So the work is judged against "what would a team building serious AI systems need from this, and is it
the best that exists", not against "what do the peers ship".

Consequences, which are rules:

1. **A limit is a work item, not a footnote.** Every limit we write in a record (RESULTS, a README, a report) goes in
   the limits register in `docs/PHASES.md` with the way we intend to break it, and stays there until it is broken or
   until it is shown, with a reason written down, to be inherent. "Documented" is not "done".
2. **Any tool is allowed.** Another language where it is the right tool (Rust, C, JavaScript for verifiers and
   clients), our own specification languages and formats where the existing ones cannot say what we need (a portable
   definition of a tokenizer, of a score, of a certificate, a query language), our own algorithms. We choose by what
   the capability needs and by how well we can prove it, not by what is convenient or conventional.
3. **Time and size do not decide what is worth building.** Importance does: does a builder of AI systems need it, and
   does it deepen what only ANNEX can do. Large work is broken into verified steps, not avoided.
4. **Everything a builder might need belongs here eventually**: every retrieval function, every integration, every
   migration path, every deployment shape (embedded, server, cluster, edge), every guarantee that can be stated and
   checked. When we learn of a need, it enters the register or `TASKS.md`; it is not dismissed as out of scope.
5. **Nothing is taken lightly.** The rules in `CLAUDE.md` (a failing test for every fix, every number from a committed
   file, A/B measurements, rejected experiments recorded) hold for all of it, because the product is a promise that
   answers can be trusted.
6. **Spend reasoning where it pays.** The session's own model does the routine work. Problems that reward better reasoning
   (the construction distance of register L17, a certified graph search, a design with many interacting invariants, an
   independent adversarial review) are delegated to a subagent on a stronger model at a chosen effort, so the cost of the
   better model is paid for that task and not for the whole session. What comes back is checked like any other change:
   tests, measurements, a read of the diff.

