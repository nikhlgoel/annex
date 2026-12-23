# Security policy

## Supported versions

Annex is pre-1.0. Only the tip of `main` receives fixes; there are no
maintained release branches yet. When 1.0 ships this table will list them.

| Version | Supported |
|---|---|
| `main` | yes |
| `0.1.x` tags | best effort |

## Reporting a vulnerability

**Do not open a public issue.** Use
[GitHub private vulnerability reporting](https://github.com/nikhlgoel/annex/security/advisories/new),
which notifies the maintainer privately.

Please include a reproduction, the affected layer, and the impact you believe it
has. You will get an acknowledgement within 72 hours and an assessment within
seven days. If a fix is warranted, we will agree a disclosure date with you —
normally within 90 days, sooner if the issue is being exploited.

## Threat model

Annex is an **embedded engine first**. The library trusts its caller completely:
anyone who can call `Collection.upsert` can already read and write the data
directory. Bugs at that layer are correctness bugs, not vulnerabilities.

The security boundary is the **HTTP server** (`annex.server`) and the **Raft
transport** (`annex.cluster`). In scope:

| In scope | Notes |
|---|---|
| Unauthenticated access to a server started with `ANNEX_API_KEY` set | The bearer check must not be bypassable |
| Crashes or unbounded memory from a malformed request body | Including the filter DSL and the Raft wire codec |
| Path traversal through a collection name | Names are validated in `CollectionConfig` |
| A malformed segment or WAL file causing code execution | Corruption must raise `CorruptionError`, never execute |
| Raft envelopes accepted from an unauthenticated peer causing state divergence | Raft traffic carries the bearer key (limitation 2); there is no transport encryption |
| In authority mode, a caller reading, writing, erasing or inferring anything about a scope its principal does not hold | See "Principals and scopes" below, including the residual side channels |
| The MCP server (`annex mcp`) returning a tool list that varies, or text from the database reaching a tool descriptor, or a tool call reaching beyond its principal's scopes | See "MCP server" below |

Out of scope:

* Denial of service by legitimate but expensive queries (`k=1000` over a large
  collection is slow by design). A principal can be given budgets (below); a
  server without principals has none, so use a proxy to rate-limit.
* Anything reachable only by a caller who already has filesystem access to the
  data directory.
* The demo on the project website, which runs entirely client-side over a fixed
  built-in corpus.

## Known limitations, stated plainly

These are design gaps, not undisclosed vulnerabilities. Do not deploy Annex on
an untrusted network until they are closed:

1. **Without `ANNEX_API_KEY` the server runs in protected mode**, serving only
   requests that provably come from the same machine: a loopback peer, a loopback
   `Host` header (no DNS rebinding), a loopback `Origin` if one is sent (no
   cross-site browser requests) and no proxy headers (`Forwarded`,
   `X-Forwarded-*`, `X-Real-IP`, `Via`). A reverse proxy that strips those headers
   would still make remote clients look local: **set a key whenever a proxy, a
   container port mapping or another host is involved.** In Docker the published
   port arrives from the bridge address, so the container refuses every request
   until `ANNEX_API_KEY` is set (fail closed).
2. **Without a principals file the API key is the only credential.** Raft traffic
   is authenticated with the same bearer key (round 6). With a principals file
   (below) every caller has its own key and scopes. In both modes there is no
   transport encryption: run cluster and client traffic over TLS (a terminating
   proxy) on a private network.
3. **`wal_sync` defaults to `False`.** Writes are durable against a process
   crash but not against power loss. Set `StorageConfig(wal_sync=True)` for a
   system of record.
4. **No encryption at rest.** Vectors and metadata are stored in the clear.

## Automated code scanning

CodeQL runs on every push. It reports `py/path-injection` on the storage layer; these alerts were reviewed and
dismissed as false positives, and the reasoning is recorded here so a real finding is not lost among them.
Every collection name is checked by `check_name` (`src/annex/config.py`: letters, digits, `_` and `-`, at most 64
characters) at the point where it becomes a directory name (`Database._dir_for`), and
`tests/test_safety.py::test_collection_names_cannot_escape_the_data_dir` pins the escape attempts. Document ids
never become file names, and the data directory is chosen by the operator (`ANNEX_DATA_DIR` or `--data`), not by
a request. CodeQL does not model `check_name` as a sanitizer. A new finding of this kind in code that does not go
through `check_name` is real and should be reported.

## Principals and scopes

For several users, agents or tenants sharing one collection, run the server in
authority mode. Each caller is a **principal** with its own key; each record
belongs to one **scope** (`user:alice`, `patient:30789`, `shared`), chosen by the
writer and checked against what the writer's principal may write. This is how
memory injection is stopped (PROVE rule R20; `benchmarks/experiments/RESULTS.md`,
R10).

Create the principals file with the CLI. Each call adds one principal and prints
its key once; only the SHA-256 hash is stored, in a file readable by its owner
only (mode 0600).

```
annex principal new alice --write user:alice --read user:alice --read shared --file principals.json
annex principal new curator --read 'user:*' --read shared --promote shared --file principals.json
annex principal new ops --admin --file principals.json
annex principal list --file principals.json
annex serve --principals principals.json
```

`ANNEX_PRINCIPALS=principals.json` does the same as `--principals`. Setting
`ANNEX_API_KEY` as well is a configuration error. Scopes in `--write`, `--read`
and `--promote` are exact names or a prefix ending in `*`; `--collections` limits
which collections a principal may use; `--cluster` allows Raft traffic. Clients
send the key as `Authorization: Bearer KEY`. Unknown keys in the file are errors,
so a misspelt field cannot silently change what a principal may do.

What a scope confines:

* **Writes** go only to scopes the principal may write. A batch is checked before
  anything is written. Metadata keys starting with an underscore are reserved
  and refused if a client sends them (the engine uses `_scope`, `_by`,
  `_promoted_by`, `_promoted_from`, `_origin`, `_source` and `_time`).
* **Reads** are the caller's own filter AND a clause naming the scopes it may
  read. No filter can widen that clause. Every hit carries its provenance
  (scope, author, promoter), and hits never show reserved fields.
* **Ids** are per scope: the same id in two scopes is two records, and naming a
  scope the caller may not use is refused before anything is looked up, so it
  says nothing about whether the id exists elsewhere.
* **Scores and diagnostics** are computed only over what the caller may read.
  Lexical (BM25) statistics, the collection size, average length and document
  frequencies, are those of an index holding only the caller's scopes. Before
  round 10 they were collection-wide, and one probe document in its own scope
  let an attacker recover the collection size and the exact number of other
  tenants' documents containing a word. That is fixed and tested.
* **Promotion** copies a record into a shared scope under the promoter's
  authority, keeps the original author, and never overwrites. Erasing the
  original also erases its promoted copies, and the receipt counts them.
* **Source classes** (PROVE-M rule R22, `docs/framework/MEMORY.md`) record who
  stands behind a claim. Every record is `observed` (an agent perceived it, such
  as tool output), `told` (a user stated it), `inferred` (a model concluded it) or
  `summarised` (derived). The writer states the class and its principal must be
  allowed to write it: with no `sources` entry in the principals file that is
  `observed` and `inferred`, and `told` and `summarised` must be granted by name
  (`annex principal new --sources`), administrators included, because whoever may
  write a user's statement as the user's holds a trust decision. A write with no
  class is `inferred`, never `told`. The class is stored under a reserved key,
  shown in every hit's provenance, never upgraded by promotion, and a search can
  be limited to some classes; that limit is ANDed with the scope clause and the
  caller's filter, so it can only narrow. This is part of the trust model, not a
  lock: a principal granted `told` can still write a false `told` record, and a
  reader that ignores the class gets no protection from it. What it does give is
  that an injected or model-inferred claim cannot arrive labelled as a user's
  statement or an observation without a principal that was granted that class.
  In a seeded misinformation suite, 0 inferred or injected records came back as
  `told` or `observed` through the library, HTTP and MCP (RESULTS R14).
* **Event time** (R24) is optional on a write and searchable as a half-open
  range. Only RFC 3339 times with an explicit offset are accepted. It is data the
  writer states, not a clock the engine trusts.
* **Administrators** manage collections, read every scope and may delete or erase
  anywhere (an operator must be able to carry out an erasure). They cannot create
  a record without a write scope.
* A collection created in authority mode is scoped. A scoped collection is refused
  (403) by a server running without principals, and a collection that was not
  created under an authority is usable by administrators only.

Residual side channels, not closed:

* **Version numbers** (closed in T041). A scoped write now carries its scope's own
  serial as its version (`_sv`: 1, 2, 3 ... counting only that scope's writes), and a scoped
  caller is no longer shown the collection-wide commit sequence, so the gaps that
  showed other tenants' write volume are gone. Two places still show it and are open:
  a certificate's `snapshot` and a bundle's `born` values (limit L9 in
  `docs/PHASES.md`). An erasure receipt showed it too (`seq`) until 2026-12-16; a
  scoped caller's receipt now leaves out `seq`, `redacted_snapshots`,
  `files_rewritten` and `files_shredded`, which describe the whole collection. A crash can skip up to 64 serials of the
  scope that crashed (numbers are reserved from disk in blocks), which shows nothing about
  anyone else. The serial file names scopes by keyed digest, never in clear, so it holds no tenant identifier an
  erasure should have removed. Records written before this change keep their old version until rewritten.
* **Timing.** Response time is not equalised between callers or scopes.
* **Crowding within a quota.** A tenant can still fill another tenant's query
  neighbourhoods up to its own record quota. Results stay correct (recall 0.98 to
  1.0, no foreign hits in the crowding experiment) but queries get slower. An
  index per scope would remove it; that is not built.

Authority mode does not add encryption, and it does not make the library safe to
share: anyone who can open the data directory can still read every scope.

### Budgets and quotas

A principal may carry optional `limits` (flags of `annex principal new`):
`--requests-per-minute`, `--write-records-per-minute`, `--max-records` and
`--max-k`. The first two are token buckets that start full and refill
continuously; over the limit the HTTP server answers 429 with `Retry-After` (MCP
returns an error result with `retry_after_s`). A batch larger than the whole
per-minute write allowance can never succeed and is refused with 413. A
promotion is a write and is charged one record (HTTP and MCP; it was free until
2026-12-16). Deletes, erasures and `memory_mark_used` are charged only as requests
(limit L38).
`--max-records` is a quota on live records, counted per owner (the author, or the
promoter for a promoted copy); the check and the write happen under the
collection lock, so concurrent writers cannot exceed it. A cluster principal
cannot be given `requests_per_minute`, because replication shares the request
path (a configuration error). The record quota applies to every caller of
`ScopedCollection`, HTTP, MCP and library alike; the two rates and `--max-k` are
applied by the HTTP and MCP servers, so a library caller that uses `ScopedCollection`
directly applies them itself (`RateLimiter.charge`). Evidence:
`benchmarks/experiments/RESULTS.md`, R12.

What they do not do: the quota bounds the number of records, not their bytes; a
rate token is not refunded when a write is later rejected; limits are per
process, so replicas do not share them.

**Operator note.** The local CLI commands that open a database directory directly
(`ingest`, `query`, `stats` and the like) are operator tools and are not subject
to principals. Whoever can read the directory can read everything. Scope
enforcement applies to the HTTP server, the MCP server and library callers that
use `ScopedCollection`.

## MCP server

`annex mcp` serves one principal's view of a database to an agent over stdio
(newline-delimited JSON-RPC 2.0, hand-written, no extra dependency). It exposes
eight tools: `memory_search`, `memory_get`, `memory_write`, `memory_delete`,
`memory_promote`, `memory_supersede`, `memory_history` and `memory_mark_used`.

```
annex principal new agent1 --write user:alice --read user:alice --file principals.json
ANNEX_MCP_KEY=<key> annex mcp --path ./db --principals principals.json
ANNEX_MCP_KEY=<key> annex mcp --path ./db --principals principals.json --read-only
annex mcp --print-descriptors
```

Trust model:

* **The agent is not trusted to choose its identity.** One principal is
  authenticated at startup with a key read from an environment variable
  (`ANNEX_MCP_KEY`, or the one named by `--key-env`), never from the command line,
  where other users' `ps` would show it. Every call goes through the same scope
  checks as the HTTP server.
* **The tool list cannot change under the client.** Descriptors are constants in
  `src/annex/mcp.py` with `DESCRIPTOR_VERSION` (now 4) and a pinned SHA-256
  digest. The
  list is byte-identical for every principal, in read-only mode and whatever the
  database holds, and a golden test fails if a descriptor changes without a
  version bump. A stored record therefore cannot poison a tool description, and a
  description cannot be swapped after a client approved it. A tool the principal
  may not use fails when called. Compare `--print-descriptors` with what your
  client approved.
* **Arguments are checked before the database is touched.** Every schema has
  `additionalProperties: false`.
* **Stored text is data.** It comes back inside one JSON line, escaped so that a
  newline or U+2028 cannot split a message.
* **Refusals do not leak.** An unknown collection and a collection outside the
  principal's authority give byte-identical answers. An unexpected exception
  becomes `internal error` with no detail; the detail goes to stderr.

What it will not do: it never sends requests to the client (no sampling,
elicitation or roots) and sends no notifications; with `--read-only` it refuses
write, delete and promote; it serves one principal per process.

What it cannot do: stop an agent from being persuaded by text it retrieves. The
server marks retrieved text as data and fixes the tool surface, but what the
agent does with a record is outside it. Give an agent the narrowest scopes and,
where it only needs to recall, `--read-only`.

`--embedder hash` lets an agent that sends only text write and search. It is
deterministic feature hashing: a lexical-overlap stand-in, not a semantic model.
Evidence: `benchmarks/experiments/RESULTS.md`, R11.

## Limits enforced on every request

Bodies over `ANNEX_MAX_BODY_BYTES` (32 MiB by default) are refused with 413,
whether declared or streamed. Records are refused before any write when metadata
is nested deeper than 32 levels, exceeds 1 MiB as JSON, or holds NaN/Infinity
(strict JSON only), when text exceeds 1 Mi characters, or when an id exceeds 4,096
characters or contains `.`/`..` path segments. Schema validation errors (422)
never echo the offending input; an engine refusal (400) may quote part of it back
to the caller that sent it (an id, a scope, a pattern). `/health` reveals only status
and version.

### The `$regex` filter

`$regex` does not run Python's backtracking `re`. A linear-time matcher with a
per-query work budget runs it, so a hostile pattern cannot hold a request for
hours. Until 2026-12-16 the budget was per pattern, so a filter of many patterns
had many budgets, and steps already cached were charged on every document, so a
long scan by a principal with a prefix read scope (a `$regex` the engine adds)
could be refused; both are fixed (`tests/test_security_hunt.py`). Its accepted language must never be larger than `re`'s and it must agree
with `re` wherever it accepts. A differential campaign (40,000 random patterns,
284,856 pattern-text comparisons, 0 mismatches) found no disagreement, but a
review of the parser then found three defects the generator could not reach:

* `a{٣}` (an Arabic-Indic digit) was read as `a{3}`, while `re` reads it as
  literal text.
* `a{²}` (a superscript digit) passed the digit check and then made the filter
  compiler raise `ValueError`. **Through the HTTP API this was an uncaught error
  and a 500 response**, reachable by any caller allowed to search, instead of a
  400 that names the pattern.
* Invalid and duplicate group names were accepted.

Fixed: repeat counts are ASCII digits only, and every pattern is compiled by
`re` first, so whatever `re` rejects is refused with a 400. Evidence:
`benchmarks/experiments/RESULTS.md`, R15.

## Dependency hygiene

The core engine has exactly one runtime dependency (NumPy). The server, CLI and
development extras are pinned by range and updated weekly by Dependabot; the
Rust kernel's dependencies are audited on the same schedule.

## Certificates and importers (2026-12-09)

- A certificate is untrusted input to `Collection.verify`: malformed ones fail cleanly, hit ids must be distinct, and the snapshot must exist. A certificate repeating the nearest hit used to verify (fixed, RESULTS R37).
- `annex.compat` `save_index` and `write_index` replaced any directory they were given; they now refuse one that is not their own earlier save.
- Importers never trust foreign fields: names starting with an underscore (the reserved scope and provenance fields) are renamed, and every row is validated alone so one bad row cannot sink a batch.
- Importers read JSONL as bytes with a 16 MB line cap, decode strictly per line and skip (and name) a line that is too long, not UTF-8, not JSON or nested too deeply; `verify` never raises on a hostile certificate, including a filter nested to the stack limit; collections are limited to 65,536 dimensions.

## Replication safety (2026-12-09)

- A Raft follower could commit and apply entries it did not hold (a stale tail of an older term), and report them as replicated, so a leader could commit on a quorum that did not have them. Both fixed (RESULTS R41); the schedule explorer in `benchmarks/experiments/hunt/raft_explore.py` is the standing check.
- A Raft peer's messages are admitted only from members, under their own name, with a log-shaped entry list, and snapshots only if newer than the commit point; a repeated key in the principals file is an error. All replicas still share one cluster credential (a holder can impersonate any member's name; per-node keys are not built).

## Lock and security audit (2026-12-16)

Every lock, the order the code takes them in and the rules for contributors are in `docs/CONCURRENCY.md`. Fixed, each
with a test that fails on the code before (`tests/test_lock_hunt.py`, `tests/test_security_hunt.py`):

- A promotion read its source outside the collection lock, and an erasure looked for promoted copies outside it: a
  promotion racing an erasure could leave a copy of the erased record (R19). Both now run in one hold of the lock.
- On a case-insensitive filesystem (Windows, macOS) a collection name differing only in case (`M` for `m`) opened a
  second `Collection` on the same files, so acknowledged writes were lost on reopen, and passed a principal's
  `--collections` check made for the other spelling. A name is now used only in its exact on-disk spelling.
- A collection handle kept after its `Database` closed could still write the manifest and the log of a directory that
  another `Database` held by then, losing that holder's data. A closed store writes nothing.
- `annex principal new` followed a symlink planted at `principals.json.tmp` and renamed it into place as the principals
  file. The temporary file is now always created new, without following links.
- A scoped erasure receipt, promotion budgets and the regex budget: above.

Open items found by the audit are L31 to L40 in `docs/PHASES.md`; the main one for operators is L36 (new database, collection and data
directories are created owner-only, mode 0700, since T099, and the files inside 0600 whatever the umask, since T109.
A database made before that change keeps its old modes: run `chmod 700` on its root (opening one whose root is reachable by group or others logs a warning saying so); a directory you create yourself keeps your mode).

## Signing keys (certificates)

A server that signs certificates holds an Ed25519 seed (`ANNEX_SIGNING_KEY_FILE`, 64 hex digits, created with mode 0600). Anyone who reads that file can issue certificates in the server's name; keep it out of backups that others can read, out of the data directory that is shared, and out of version control. A key file readable by group or others is refused at load. A signature made with a key the certificate names itself proves only that the certificate was not altered; to prove who issued it, give verifiers the public key out of band and have them check with `--trust` or `trusted_keys`. The pure-Python signer is not constant time (register L13); rotation and revocation are not built yet (L14).

