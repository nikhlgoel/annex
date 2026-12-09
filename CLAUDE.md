# Instructions for AI sessions working on ANNEX

Read in this order: `docs/DIRECTION.md`, `docs/PHASES.md`, `docs/HANDOVER.md`, `docs/TASKS.md`.
When the owner says "continue working", follow `docs/PHASES.md`: say which phase we are in and what is next, then do it. Do not ask what to work on.

1. **ANNEX is a research project that builds its own system, not a copy of FAISS or hnswlib.** Choose work by what it lets
   users do or trust that no other system offers (checkable answers, identical scores everywhere, real erasure,
   isolation, history, easy migration). Peer benchmarks are a yardstick only; never make "match library X" a task.
   Details and reasons: `docs/DIRECTION.md`.
2. **Commit and push only when the owner says so**, each time. When told: one commit per round of related work, its
   message starting with all the task ids it touches, no trailers, author `NikhlGoel`, no faked dates.
3. Zero trust: a fix has a test that fails on the old code; every number traces to a committed file; benchmarks are
   alternating A/B runs on this drifting machine; rejected experiments are recorded in `benchmarks/experiments/RESULTS.md`.
4. State what is uncommitted at the end of every report.
