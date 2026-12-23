# Lock and security audit of ANNEX, 2026-12-16

Tree audited: HEAD `5da0f08` plus the uncommitted `src/ tests/ docs/ tools/ README.md SECURITY.md` of the working
checkout as copied at the start (baseline tree object `3bd514887a2f954ed47da793ad968d32d58b00eb`). Fixes are in
`/home/datan/fixes/lockaudit.patch`; the lock inventory is the new `docs/CONCURRENCY.md` in that patch.

Line numbers: "old" is the baseline, "new" the patched tree. Every FIXED item has a test that fails on the baseline
and passes on the patch (run with `PYTHONPATH=<baseline src>`; 17 of the 19 new tests fail on the baseline, the other
two are a regression guard and a test that needs a case-insensitive directory, which fails on the baseline on NTFS).

Severity: High = data loss or an authority/erasure guarantee broken; Medium = a stated security property not held, or
a side channel; Low = hardening, or an error on a narrow race.

## Findings

| # | Sev | Status | Finding | Where | Evidence |
|---|---|---|---|---|---|
| 1 | High | FIXED, confirmed | On a case-insensitive filesystem (NTFS, default APFS) a collection name differing only in case (`M` for `m`) opened a **second `Collection` on the same files**: two logs and two memories; an acknowledged write was lost on reopen (repro: wrote `a` via `m`, `b` via `M`, reopen held only `b`). The same path let `drop_collection("M")` delete the live `m`, and passed a principal's `--collections` check made for the other spelling (any principal with the default `*` could trigger it over HTTP by naming `M`). Now a collection directory is used only under its exact on-disk spelling (case and NFC folded), on every filesystem | old `db.py:2117-2198` (`_create_collection`, `_open_collection`, `drop_collection`); new `db.py:2119` `_spelling_clash`, used at `:2166`, `:2219`, `:2240` | `tests/test_lock_hunt.py::test_a_name_that_differs_only_in_case_is_refused` (fails on baseline, Linux); `::test_a_case_variant_never_opens_a_second_collection_on_one_store` (skips on a case-sensitive dir; on NTFS via `--basetemp` under a Windows-created directory: fails on baseline, passes on patch) |
| 2 | High | FIXED, confirmed | A `Collection` kept after its `Database` closed could still write into the directory that another `Database` held by then: a second `close()` rewrote the manifest with its old segment list (reopen then shredded the newer segments as orphans: 6 records -> 0), and `flush()` wrote a segment, a manifest, and emptied the live log. A closed store now refuses writes (`DatabaseLockedError`) and `close()` runs once | old `lsm.py:656-658`, `db.py:1934-1940`; new `lsm.py:253` `_check_usable`, `:664` `close`; `db.py:1941` | `tests/test_lock_hunt.py::test_a_stale_close_does_not_rewrite_a_store_another_database_holds`, `::test_a_stale_handle_cannot_flush_into_or_truncate_the_new_holders_log` |
| 3 | High | FIXED, confirmed | Erasure (R19) raced promotion: `promote` read its source outside the collection lock, and `erase` looked up promoted copies outside it, so a promotion overlapping an erasure left a **copy of the erased record** (both orders reproduced). Both now run in one hold of the write lock | old `authority.py:893` (source read), `:745-748` (copies lookup); new `authority.py:908`, `:748` | `tests/test_security_hunt.py::test_an_erasure_during_a_promotion_leaves_no_copy`, `::test_a_promotion_during_an_erasure_is_erased_with_it` |
| 4 | Medium | FIXED, confirmed | A scoped caller's erasure receipt carried `seq` (the collection-wide commit sequence, the T041 side channel: 9 after the caller's 1 write and another tenant's 7), `redacted_snapshots` (other tenants' open readers), `files_rewritten`, `files_shredded`. Removed for non-administrators | old `authority.py:748-751`; new `authority.py:748-760`, `_RECEIPT_OPERATOR_ONLY` | `tests/test_security_hunt.py::test_a_scoped_erasure_receipt_does_not_show_other_tenants_writes` |
| 5 | Medium | FIXED, confirmed | The `$regex` work budget was per pattern, not per query as `SECURITY.md` and the code comment state: a filter of N patterns had N budgets (measured rate 85,211 steps in 0.023 s, about 3.7 M steps/s, so one budget is about 1.35 s; a 32 MiB body holds thousands of patterns; estimate, not run at scale). And cached automaton steps (the start state and the last character) were charged on every document: the `$regex` the engine adds for a prefix read scope cost 1 to 4 units per row (measured 1.01, 2.0, 4.0), so a legitimate scan of about 1.25 M to 5 M rows by a prefix principal was refused. Now one budget per compiled filter, cached steps free | old `safe_regex.py:326`, `:375`, `:386`, `filter.py:448`; new `safe_regex.py` `WorkBudget`, `filter.py` `compile_filter` | `tests/test_security_hunt.py::test_the_regex_budget_is_one_budget_per_query`, `::test_cached_regex_steps_cost_no_budget`, `::test_a_large_scan_by_a_prefix_reader_is_not_refused` (budget scaled down in the tests) |
| 6 | Medium | FIXED, confirmed | A promotion writes a record but was not charged to `write_records_per_minute` (HTTP and MCP) | old `server/app.py:538-549`, `mcp.py:689-693`; new `server/app.py` `promote`, `mcp.py` `_promote` | `tests/test_security_hunt.py::test_a_promotion_is_charged_to_the_write_rate` (HTTP), `::test_an_mcp_promotion_is_charged_to_the_write_rate` |
| 7 | Low | FIXED, confirmed | `annex principal new` opened `principals.json.tmp` with `O_CREAT|O_TRUNC` (no `O_EXCL`/`O_NOFOLLOW`) and `chmod`-ed it by path: a symlink planted there (a shared sticky directory such as `/tmp`) was written through, chmod-ed, and renamed into place, so the principals file became a link to a file the planter controls. Now the name is unlinked, created with `O_EXCL|O_NOFOLLOW`, and `fchmod`-ed | old `cli.py:489-493`; new `cli.py:487-502` | `tests/test_security_hunt.py::test_principal_new_does_not_follow_a_planted_temporary_file` |
| 8 | Low | FIXED, confirmed | A `Transaction` or a `Collection.snapshot()` dropped without commit/rollback/close kept its pin in the snapshot registry for the life of the process: vacuum never reclaimed past it (unbounded growth). Now released by `weakref.finalize` | old `db.py:211-216`, `:801-805`, `mvcc.py:114`; new `db.py:218`, `:811`, `mvcc.py:114` (`__weakref__` slot) | `tests/test_lock_hunt.py::test_an_abandoned_transaction_does_not_pin_vacuum_forever`, `::test_an_abandoned_snapshot_does_not_pin_vacuum_forever` (`::test_a_closed_snapshot_stays_closed_and_a_live_one_stays_pinned` guards the other side) |
| 9 | Low | FIXED, confirmed | `Database.signing_key = key` walked the open collections without the registry lock: a collection being created at that moment read the old key and was registered after the walk, so its certificates went out unsigned (also a possible "dictionary changed size during iteration") | old `db.py:2077-2081`; new `db.py:2093-2101` | `tests/test_lock_hunt.py::test_a_signing_key_set_while_a_collection_opens_reaches_it` |
| 10 | Low | FIXED, confirmed | `promote` and `supersede` read their answer back after releasing the lock and `assert`ed it existed: an erasure in between turned a successful write into `AssertionError` (HTTP 500, MCP "internal error"). Now read inside the lock | old `authority.py:810-811`, `:924-925` | `tests/test_security_hunt.py::test_a_promotion_answers_even_if_its_copy_is_erased_at_once`, `::test_a_correction_answers_even_if_it_is_erased_at_once` |
| 11 | Medium | OPEN (L31), confirmed by reading, impact not measured | Verification and bundle export hold the collection lock while they evaluate the certificate's own filter over every version: any caller allowed to verify stalls all writers of the collection for the scan (bounded now by finding 5's per-query budget and the body size) | `certify.py:313`, `:434`; `certify_hybrid.py:199`, `:409` | plan in L31 |
| 12 | Medium | OPEN (L32), suspected | Synchronous HTTP handlers share the server's worker pool; requests queued on one collection lock (long erase, rebuild, verify) can occupy every worker, stalling other collections and `/health` | `server/app.py` (all routes are `def`) | not measured; plan in L32 |
| 13 | Medium | OPEN (L36), confirmed by reading | Data directory and files are created with the process umask (typically world-readable): on a shared host any local account reads every tenant. Out of the stated threat model (filesystem access), but the engine grants that access by default | `db.py:2079` (`mkdir`), `sealed.py:28`, `wal.py:162`, `segment.py` | plan in L36 |
| 14 | Low | OPEN (L37), confirmed by reading | `prior_weight > 0` ranks a pool of up to max(4k, 50), at most 1,000, whatever `max_k` | `authority.py` `search` (`pool = ...`) | plan in L37 |
| 15 | Low | OPEN (L38), confirmed by reading | Deletes, erasures and `mark_used` (an fsync each) are charged only as requests, not as writes | `server/app.py` `delete_document`, `erase`, `used`; `mcp.py` `_delete`, `_mark_used` | plan in L38 |
| 16 | Low | OPEN (L39), confirmed by reading | Signing key file: permission check POSIX only, existing path followed through symlinks, concurrent creation fails one server with `FileExistsError` | `signing.py:85-97` | plan in L39 |
| 17 | Low | OPEN (L40), suspected | Collection names accept any Unicode letter or digit and Windows device names (`CON`, `NUL`); untested on Windows | `config.py:17-25` | plan in L40 |
| 18 | Medium | OPEN (existing L9, extended) | Besides a certificate's `snapshot`, a bundle's `born` values and the verify report's "snapshot is not in the future" detail (`f"{snap} against {col.current_seq}"`) show a scoped caller the collection-wide sequence | `certify.py:300-305`, `:434-447` | L9 row extended |
| 19 | Low | OPEN (L33), design remark (kernel) | A native search borrows the whole vector matrix as `&[f32]` with the GIL released while Python writes rows of new keys into the same buffer outside the graph lock; rows are disjoint, but outside Rust's aliasing rules | `kernel/src/lib.rs:305-351`, `index/hnsw_native.py:123` | design only |
| 20 | Low | OPEN (L34), design remark (kernel) | A poisoned graph mutex is taken over silently; a half-updated graph after a panic in `add`/`purge` keeps serving | `kernel/src/lib.rs:211` | design only |
| 21 | Low | OPEN (L35), design remark (kernel) | Readers wait for writers by spinning on `yield_now` (busy wait) | `kernel/src/lib.rs:191-193` | design only |

Checked and found sound (no finding): the lock order is acyclic (`docs/CONCURRENCY.md`); every acquisition is a `with`
or `try/finally`; the Raft service sends outside its lock (`cluster/service.py:66-77`); the kernel releases the GIL on
every wait (`lib.rs:207-216`), so the callback path cannot deadlock against another thread; the engine's `allow` and
`scope_visible` callables take no lock; the directory lock survives `fork` correctly (`db.py:1997-2005`); quota
check-and-write and `mark_used` check-and-record are single lock holds; API-key and principal-key comparison are
constant time (`hmac.compare_digest`, every principal compared, `authority.py:292-302`, `server/app.py:246`);
Ed25519 signing is deterministic per RFC 8032 (nonce `r = H(prefix || M)`, `ed25519.py:113-120`), verification rejects
non-canonical `s` and off-curve points (`:123-139`), and the not-constant-time signer is stated (L13); no `pickle`,
`yaml`, or `allow_pickle=True` on input paths (`migrate.py:377` uses `allow_pickle=False`); bodies are capped,
declared or streamed (`server/app.py:124-153`); JSON nesting is bounded in filters (64), MCP arguments (32) and
metadata (32); the signing key file is created with `O_EXCL` and 0600 (`signing.py:94`).

Benign unlocked reads, each with the reason it is safe, are listed in `docs/CONCURRENCY.md`. One is safe only under
the GIL (`PayloadIndex.lookup`'s set union): revisit before supporting free-threaded Python.

## Claims in SECURITY.md / README that were UNBACKED or false

1. **False**: "It exposes five tools" and "`DESCRIPTOR_VERSION` (now 2...)" (SECURITY.md, MCP server); README "the five
   tools". The code has eight tools and version 4 (`mcp.py:49`, `:81-220`). Corrected in the patch.
2. **False**: "a scoped caller is no longer shown the collection-wide commit sequence". The erasure receipt showed it
   (finding 4, fixed); certificates, bundles and the verify report still do (L9, open, now stated in SECURITY.md).
3. **False until this patch**: "A linear-time matcher with a per-query work budget" (`$regex`): the budget was per
   pattern (finding 5).
4. **False**: "Limits apply to HTTP, MCP and library callers that use `ScopedCollection`". Only the record quota is
   enforced in `ScopedCollection`; the request and write rates and `max_k` are applied by the HTTP and MCP layers
   (`server/app.py:213-233`, `:612-616`; `mcp.py` `_run`, `_search`). Corrected in the patch.
5. **False until this patch**: the write rate as a bound on records written: promotions escaped it (finding 6).
6. **False until this patch**: "Erasing the original also erases its promoted copies": not under a concurrent
   promotion (finding 3).
7. **Overstated**: "Validation errors never echo the offending input": true for 422 schema errors
   (`server/app.py:293-301`), not for engine refusals (400), which quote ids, scopes and patterns back to the sender
   (e.g. `authority.py` `_check_client_id`, `_check_scope`). Not a leak (it goes to the sender); wording corrected.
8. **Incomplete**: "Path traversal through a collection name: names are validated in `CollectionConfig`": traversal is
   prevented (`config.py:17-25`, `tests/test_safety.py`), but on a case-insensitive filesystem two names reached one
   directory (finding 1, fixed).
9. **Unbacked on Windows**: "A key file readable by group or others is refused at load" is checked on POSIX only
   (`signing.py:89`; L39).
10. **Code-backed, no test**: "the time taken does not say which [principal] matched" (`authority.py:292-302`; no
    timing test); "In Docker ... the container refuses every request until `ANNEX_API_KEY` is set" (follows from the
    loopback-peer check tested in `tests/test_security.py`; no container test).

## What could not be verified

- The kernel was read, not built or run (another agent owns it); kernel items are design remarks.
- Finding 12 (worker-pool starvation) and finding 11's writer stall were not measured: both need CPU-heavy runs that
  this audit was asked to avoid on a shared machine.
- Finding 5's many-pattern cost is an estimate from one measured rate, not a run at scale.
- macOS (APFS) behaviour of finding 1 is inferred from the NTFS run and the normalisation rule, not run.
