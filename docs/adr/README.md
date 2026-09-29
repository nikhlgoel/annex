# Architecture Decision Records

Each file records one decision that would be expensive to reverse: what was
decided, what the alternatives were, and what it costs.

ADRs are immutable once merged. A decision that turns out to be wrong gets a new
ADR that supersedes it — the record of having been wrong is part of the value.

| # | Decision | Status |
|---|---|---|
| [0001](0001-implement-from-scratch.md) | Implement every layer from scratch rather than wrapping FAISS | Accepted |
| [0002](0002-dense-integer-keys.md) | Address every subsystem by a dense integer key | Accepted |
| [0003](0003-mvcc-over-locking.md) | Use MVCC versions rather than reader/writer locks | Accepted |
| [0004](0004-cost-based-planner.md) | Choose between exact scan and graph traversal with a cost model | Accepted |
| [0005](0005-rank-fusion-not-score-fusion.md) | Fuse hybrid results by rank, not by calibrated score | Accepted |
| [0006](0006-pure-state-machine-raft.md) | Implement Raft as a pure, tick-driven state machine | Accepted |
| [0007](0007-rust-kernel-scope.md) | Put a Rust kernel only where measurement says it wins | Accepted |
| [0008](0008-static-site-no-build-step.md) | Ship the project site as static files with no build step | Accepted |

## Writing one

Copy [`template.md`](template.md). Keep it to one page. The "Consequences"
section is the important one — it is what a future contributor reads when the
decision starts hurting.
