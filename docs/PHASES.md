# How work proceeds: phases

The owner says "continue working on the project". Then:

1. Read `docs/DIRECTION.md`, this file and `docs/TASKS.md`; say in two lines what phase we are in and what is next.
2. Do the next step of the cycle below. Do not ask what to work on.
3. End every report with: what was done, what is uncommitted, what the next phase is. Commit and push only when told.

## The cycle

| Phase | What it is | Done when |
|---|---|---|
| **B. Build** | A new capability chosen by `DIRECTION.md` (what ANNEX can do that others cannot; moving to ANNEX; every function a library must offer) | tests, a record in RESULTS, a TASKS row |
| **H. Hunt** | Look for bugs in what exists, with patterns that differ from the ones that wrote the code (below) | each finding has a failing test, a fix, and a check that the fix holds |
| **S. Security** | Treat the new surface as hostile: inputs, paths, ids, sizes, tenants, certificates, files an importer reads | each finding fixed and recorded in `SECURITY.md` |
| **D. Data** | Check the data the system ingests, migrates and is tested on: fresh each time (new seeds, new shapes), real files from other systems, damaged and odd files | no test depends on one lucky dataset |

Normal order: B, then H on that build, then S on its surface, then D, then the next B. When a hunt finds nothing it says
which patterns it used, so a clean result is evidence and not silence.

## Hunting patterns (use several, not one)

1. **Differential**: the same question put to two independent implementations (the engine and brute force; a facade and the real library; the Python graph and the native graph).
2. **Property-based**: random shapes, metrics, duplicates, sizes, with the property stated (the answer equals brute force; a certificate verifies; save then load changes nothing).
3. **Adversarial inputs**: NaN, infinity, zero vectors, huge or negative numbers, empty and very long ids, unicode, k = 0, k larger than the data, wrong dimensions, wrong types.
4. **Mutation**: break the code on purpose and check a test fails (a test that cannot fail proves nothing).
5. **Boundaries and state**: empty collection, one row, deleted rows, old snapshots, reopen after a crash, two writers.
6. **Static reading**: a different reader on the new code (look for `except: pass`, unchecked casts, integer overflow, paths built from input, state shared between instances).
7. **Round trip**: export then import then compare; save then load then compare.

## Where we are

Phase log (newest last). Update it at the end of each phase.

| Date | Phase | Result |
|---|---|---|
| 2026-12-09 | B | certified search (T066), facades and importers (T067) |
| 2026-12-09 | H | new code hunted: 12 defects fixed, 750 property trials and 60 model-based histories clean (R37, T068) |
| 2026-12-09 | S | importers, verifier and dimension limit as hostile surface: 6 defects fixed (R38, T069) |
| 2026-12-09 | D | 12 fresh property seeds and 6 model-based seeds clean |
| 2026-12-09 | B | standalone verifier and data-committing certificates (T070); a tamper test found the gap and it was closed |
| 2026-12-09 | B+H | certify and verify over HTTP; hostile bodies against them clean after one verifier fix (T071) |
| 2026-12-09 | H | older code: HTTP API (18,000 hostile requests) and storage (11,000 damaged copies) clean; Raft explorer found 2 safety bugs, fixed (T072) |
| 2026-12-09 | S | cluster peer and principals file as hostile input: 5 defects fixed (T073) |
| 2026-12-09 | H | filters, text index and planner: three differential and property hunts, no defects (T074) |
| 2026-12-09 | B | certified search for scoped callers: certificate and verification confined to the caller's own rows (T075) |
| next | B | certified hybrid results; then D with real embedding files (SIFT, text embeddings); then H on ACORN and hybrid fusion |
