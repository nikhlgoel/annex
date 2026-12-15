# How work proceeds: phases

The owner says "continue working on the project". Then:

1. Read `docs/DIRECTION.md`, this file (including the limits register) and `docs/TASKS.md`; say in two lines what phase we are in and what is next.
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

## Limits register

Every limit found or written in a record is listed here with the way we will break it. A limit leaves this table when it
is broken (say where: RESULTS id, T-id) or when it is shown to be inherent (say why). Order is by how much a builder of AI
systems needs it, not by effort. Last reviewed 2026-12-15.

| # | Limit (as stated in the record) | Plan to break it | Status |
|---|---|---|---|
| L1 | A certificate for old snapshots verifies only while the snapshot stays pinned: a vacuum removes the rows | self-contained bundles made at certify time | **broken** (`bundle=True`, R47, T078) |
| L2 | Certificates are unsigned: anyone who can reach the certificate can forge a claim about it | Ed25519 signatures, checked against the RFC vectors and OpenSSL | **broken** (R47, T078); issuer trust needs `trusted_keys` / `--trust` |
| L3 | The tokenizer is defined by Python's `re` and `str.lower`, so text outside ASCII needs the same Python minor version to verify | a portable tokenizer specification with pinned tables and test vectors, implemented in more than one language | **broken** (`annex-tok-v2`, R49, T080; engine, stdlib verifier, JavaScript, reference loop) |
| L4 | A certified query runs the exact dense stage: the approximate (graph) stage is not certified | a certified graph search (a bound-carrying traversal whose completeness can be checked), or a certificate of the candidate set plus an exactness proof over a bounded remainder; research item | open |
| L5 | `prior_weight > 0` (activation-weighted rerank) is not certified | certify the exact pool, include the caller's activation inputs in the certificate, recompute the rerank | open |
| L6 | Certify costs about 5x a plain query (hybrid) and the standalone verifier needs a bundle of every row (33 MB at 20,000 rows) | per-row hashes cached at write time and a Merkle commitment over the scope, so certify costs the answer plus a small proof and bundles can be streamed or sharded | open |
| L7 | Certified queries cannot cover product-quantised collections | an exact re-rank of the quantised candidates with a certified bound on the quantisation error | open |
| L8 | BM25 parameters, the stop list and the stemmer are fixed in the certificate definition | parameters named in the certificate; analyzers chosen by registered, versioned definitions (other languages, other stemmers) | open (the tokenizer itself is now a specification: L3) |
| L9 | A scoped caller learns the collection-wide sequence number through `snapshot` | per-scope sequence numbers in scoped certificates, mapped to the global one only for administrators | open |
| L10 | All replicas of a cluster share one credential | per-node keys and mutual authentication between nodes | open |
| L11 | Importers were not tested with a concurrent writer or a crash in the middle of an import | crash and concurrency tests for every importer, atomic import | open |
| L12 | Hybrid fusion supports only reciprocal-rank fusion of two stages | a registry of fusion rules with certificate definitions (weighted, learned, more than two stages) | open |
| L13 | Pure-Python signing is not constant time | sign through OpenSSL or an HSM when available (a signer interface with backends), keep the pure implementation as the portable fallback | open |
| L14 | No key rotation, revocation or trust distribution for signing keys | a published key set with validity periods, rotation records signed by the previous key, a revocation list; `--trust` accepting a key set | open |
| L15 | Building the index takes 2.9x hnswlib's and 2.3x FAISS's time on SIFT (RESULTS R48); a builder loading a large corpus feels this | exact kernel work (R50), then a deterministic parallel build (ADR 0010, R51) | **mostly broken**: 4.7 s -> 0.57 s (8x), faster on 16 threads than either library on 1; on equal threads still 2.3x hnswlib and 1.5x FAISS: what is left is L17 |
| L16 | A bulk-built graph answers queries 2% to 6% slower than a sequentially built one at the same recall and the same work per query (R51); cause unproven (memory layout of the neighbour lists) | a contiguous adjacency layout (one arena, not a vector per node), which should speed every graph; then re-measure | open |
| L17 | The per-distance cost of the canonical float64 arithmetic (widening, transposes, unfused arithmetic: about 70 cycles a row) is what separates the build, and the beam search, from the libraries' float32 SIMD | ADR 0009 point 5: a fixed-lane float32 construction distance that every instruction set emulates exactly, so the graph stays identical on every CPU; scores stay canonical. Prototype and measure recall first | research done, not adopted: a 16-lane fixed-order float32 distance (`f32x16`) built the graph in 0.55 to 0.64 of the time, queries 1.1 to 1.3x faster, recall identical (prototype, ADR draft and raw results kept outside the repo, 2026-12-11); owed before adoption: an independent review (the review agent hit the usage limit) and a golden digest on an ARM machine |
| L18 | A graph overwrite (a key written again with another level) now scans for incoming links, O(n x M), like erasure (R52); the engine never overwrites a key, so this is paid only by a library caller who does | a reverse-link index (in-edges per node), which makes overwrite and erasure O(M) | open |
| L19 | The standalone verifier cannot check the tie order of equal distances: bundles carry no row keys, so an equal-distance row swapped out of the engine's key order verifies there and not in the library (R52) | carry the row order (the keys) in the certificate and the bundle | open |
| L20 | The lexical stage of a certificate allows a window of about 64 x (terms + 2) ulps when the claimed BM25 scores are not bit-identical to the recomputed ones (another machine's `math.log`); a forger can use it to swap near-equal rows (R52) | a BM25 definition with a portable logarithm (annex-bm25-v2), then exact comparison everywhere | open |
| L21 | A replicated upsert with the wrong vector dimension passes the wire checks and fails in `apply` on every replica (R52) | give the wire layer the collection's dimension, or validate at the leader before the entry is appended | open |
| L22 | After an I/O error (a full disk) writes are refused until the collection is reopened, even when the rollback of the log succeeded (R52): chosen because a failed fsync can silently drop earlier unsynced data on Linux | verify the log tail by reading it back, then resume in place | open |
| L23 | `compat/hnswlib.py` lists the live ids without the collection lock, and `BM25Index.idf()` reads live counters unlocked (unused in `src`) (R52) | take the lock in both, test beside a writer | open |
| L24 | An unpinned text search, while a writer holds the lock, computes its statistics from the visible keys, O(visible documents); the old-against-new latency of the read-path fix was measured by its author but the raw output was not kept (R52) | keep per-snapshot statistics incrementally; repeat the alternating measurement and commit it | open |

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
| 2026-12-09 | B+H | preparing certified hybrid results found that lexical scores depended on write history; fixed, scores are now a function of the visible documents (T076) |
| 2026-12-09 | B | certified hybrid and text search: BM25 stage and fusion checked by two verifiers; hostile inputs found two holes, fixed (T077) |
| 2026-12-09 | direction | the ambition and the no-permanent-limits rule written into DIRECTION.md; limits register created (L1 to L12) |
| 2026-12-09 | B | limits L1 (self-contained bundles) and L2 (Ed25519 signatures) broken; Ed25519 checked against RFC 8032 and OpenSSL in both directions (T078) |
| 2026-12-09 | D | the book's filtered table re-measured on real SIFT: 1.6x to 5.9x faster, 33.6x on `$or`; build time vs hnswlib and FAISS measured once, registered as L15 (T079). The book's table is stale and must be regenerated from these files before the next deploy |
| 2026-12-09 | B | limit L3 broken: `annex-tok-v2`, a runtime-independent tokenizer specification checked in four implementations including JavaScript; a 3x slowdown found by measuring and fixed (T080) |
| 2026-12-09 | B+H | build time: profiled (R50), exact kernel work 17% (T081), deterministic parallel build 4.7 s -> 0.57 s at equal recall (T082), two kernel defects found by its tests and fixed (T083). L15 mostly broken; L16 and L17 registered |
| 2026-12-15 | H | hunt across the engine (the three runs of 19 finders were stopped by the usage limit, so the findings were salvaged from their printed probes and each re-confirmed by a fix agent): about 25 defects fixed in six areas, each with a test that fails on the old code (R52, T084 to T090); L18 to L24 registered. Importers, migration, documentation and performance were not hunted |
| next | B | L17 faster construction distance (prototype, measure recall), L16 contiguous adjacency, L6 cheaper certificates (cached row hashes, Merkle commitment), L5 certified rerank; then D with real embedding files; then H on ACORN and hybrid fusion |
