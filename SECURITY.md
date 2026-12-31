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
| Raft envelopes accepted from an unauthenticated peer, or from one node in the name of another | See "Node keys" below. Without node keys all replicas share the bearer key (limitation 2); there is no transport encryption |
| In authority mode, a caller reading, writing, erasing or inferring anything about a scope its principal does not hold | See "Principals and scopes" below, including the residual side channels |
| The MCP server (`annex mcp`) returning a tool list that varies, or text from the database reaching a tool descriptor, or a tool call reaching beyond its principal's scopes | See "MCP server" below |

Out of scope:

* Denial of service by legitimate but expensive queries (`k=1000` over a large
  collection is slow by design). A principal can be given budgets (below); a
  server without principals has none, so use a proxy to rate-limit.
* Anything reachable only by a caller who already has filesystem access to the
  data directory. A directory received from someone else is different: see below.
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
   is authenticated with the same bearer key unless the nodes have keys of their
   own ("Node keys" below); whoever holds a shared key can speak as any replica,
   and the server logs a warning at start. With a principals file
   (below) every caller has its own key and scopes. In all modes there is no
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
memory injection is stopped (PROVE rule R20).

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
* **Derived records** (`derived_from`) are erased with the records they were made
  from, in any scope, whoever wrote them: erasure outranks the authority of the
  writer. So what a record was made from must be the writer's own statement, and
  exact. Each source is named with the `version` that was read, or `"new"` for a
  record that the same request writes; a source without one is refused (400), and one
  that is no longer the current version is a conflict (409). The record is tied to
  those versions and to what they were made from, and to nothing else its sources'
  ids ever held. Another principal can therefore make such a write fail, by replacing
  or removing what was read, but can neither cut a source off a record nor tie the
  record to one of its own. The engine does not guess a missing version: before this
  rule it counted every version it remembered, so a tenant who could rewrite a shared
  note could declare it made from a record of its own, put the note back, and later
  destroy other people's summaries of it by erasing that record.
  **Still possible:** a tenant who leaves its rewrite in place. A summary that names
  that version really is made from it, and goes with the tenant's record. So a hit
  tells its reader which scopes stand behind it: its own, `promoted_from`, and those
  of the direct sources in `derived_from` (the ones the reader may read). Whoever may
  erase in one of these can take the record away, and everything made from it.
  `hidden_sources` is true if it was also made from something in any other scope,
  however far back: one the reader may not read, or one that only a source of its
  sources names. The flag does not say whose, or what. Decline to derive from such a
  record if that matters.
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
  showed other tenants' write volume are gone. Certificates, proof bundles and verify
  reports showed it too, as `snapshot`, as each row's `born`, inside the scope digest
  (one row and a guess are enough to search it) and in the report of a failed check. A
  scoped caller's certificate now has `"numbering": "scope"`: rows are numbered by their
  record versions, and `snapshot` is an opaque number, keyed by the collection, that
  changes only when a scope the caller asked about does (a write, a delete or an erasure)
  or the collection is reopened. Two reopenings give the same number only if nothing at all
  was written between them, which is the one thing it still tells about other scopes. A snapshot
  that a library caller holds open across an erasure can keep its number while its rows lose
  the erased one. A scoped caller can no longer verify
  a certificate that carries collection-wide numbers (one issued before this change,
  or an administrator's); an administrator can verify both kinds. An erasure receipt showed it too (`seq`) until 2026-12-16; a
  scoped caller's receipt now leaves out `seq`, `redacted_snapshots`,
  `files_rewritten` and `files_shredded`, which describe the whole collection. A crash can skip up to 64 serials of the
  scope that crashed (numbers are reserved from disk in blocks), which shows nothing about
  anyone else. The serial file names scopes by keyed digest, never in clear, so it holds no tenant identifier an
  erasure should have removed. Records written before this change keep their old version until rewritten,
  and the serials of their scope start above it, so that no later version shows the same number.
* **Order across scopes.** A scoped caller's certificate signs the insertion order of the rows it covers, so it shows
  which of two readable rows was written first, as the tie rule of a search already does.
* **Promotion.** `promote` copies the current record unless the caller gives the `version` it read; without one,
  a tenant who may write the source scope can replace the text between the read and the promotion.
* **Timing.** Response time is not equalised between callers or scopes. One case to
  know: a vector that is already in the collection, bit for bit, in any scope, is
  inserted faster than a new one.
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
per-minute write allowance can never succeed and is refused with 413. A batch
search (HTTP `search_many`, MCP `memory_search_many`) costs one request per
query, and one larger than the whole per-minute request allowance is refused
outright (429 without `Retry-After`; `QuotaExceeded` over MCP). Over MCP a batch
answers with whole records, so one whose reply would pass 32 MiB is refused
(`ReplyTooLarge`) with its queries already charged; a single `memory_search` has
no such limit. A
promotion is a write and is charged one record (HTTP and MCP; it was free until
2026-12-16). A delete also costs one record of the write allowance, and an erasure
or a use mark (`memory_mark_used`) one per id.
`--max-records` is a quota on live records, counted per owner (the author, or the
promoter for a promoted copy); the check and the write happen under the
collection lock, so concurrent writers cannot exceed it. A cluster principal
cannot be given `requests_per_minute`, because replication shares the request
path (a configuration error). The record quota applies to every caller of
`ScopedCollection`, HTTP, MCP and library alike; the two rates and the refusal of a
`k` over `--max-k` are applied by the HTTP and MCP servers, so a library caller that uses
`ScopedCollection` directly applies them itself (`RateLimiter.charge`).
`--max-k` bounds the hits one search ranks and returns (a proof bundle asked for with a certified search still
carries every row the caller can read, which is what makes it checkable): a search with
`prior_weight` reranks a pool of up to `max(4k, 50)` records, and the pool is never larger
than `--max-k` (all callers). At `k` equal to `--max-k` the caller's own use can reorder the
nearest `k` but not bring in another record.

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
nine tools: `memory_search`, `memory_get`, `memory_write`, `memory_delete`,
`memory_promote`, `memory_supersede`, `memory_history`, `memory_mark_used` and
`memory_search_many`.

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
  `src/annex/mcp.py` with `DESCRIPTOR_VERSION` (now 6) and a pinned SHA-256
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
`re` first, so whatever `re` rejects is refused with a 400.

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

- A Raft follower could commit and apply entries it did not hold (a stale tail of an older term), and report them as replicated, so a leader could commit on a quorum that did not have them. Both fixed (RESULTS R41).
- A Raft peer's messages are admitted only from members, under their own name, with a log-shaped entry list, and snapshots only if newer than the commit point; a repeated key in the principals file is an error.

## Node keys

Give every replica of a cluster its own key, so that a leaked key speaks for one node and not for all:

```
annex cluster key --key-file n1.key                              # on node n1: makes the private key, prints the public one
annex cluster trust n1 <public key> --file cluster.json          # once per node; every node gets the same file
```

```python
auth = NodeAuth.load("n1", "cluster.json", "n1.key")
service = RaftService(node, HttpTransport(peers, auth=auth))     # the server takes the keys from the transport
app = create_app(db, raft=service)
```

What it gives:

* `/v1/raft/message` accepts a message only from the node whose key authenticates it, and only in that node's name. No API
  key or principal opens it, not even an administrator's. Status, membership and compaction keep their usual credentials.
* A node holds no secret of another. The cluster file is public, but whoever can change it decides who is a node:
  protect it like code. The private key file must be readable by its owner only, or it is refused.
* Messages and answers are authenticated byte for byte (HMAC-SHA256 under a key that only the two nodes can compute, from an
  Ed25519 key exchange), in one direction, for one process start of the receiver, and once. A recorded message is refused
  when repeated, sent to another node, or sent to the same node after a restart or after a key was replaced. No clock is used.
* A server cannot be added to a running cluster before its key is trusted there.

What it does not: encrypt (use TLS or a private network), or protect against a member that uses its own valid key to lie. Raft
assumes members that fail, not members that cheat: such a node can become leader, or claim a later term as if it had, and
replicate what it likes. One forged snapshot in a later term replaces what a replica has committed, and that replica can then win
the next election and spread the forged state to every other. Raft cannot repair that: remove the member, change its key and restore
from a backup. What such a member cannot do is send as somebody else, depose a leader the others hear through votes alone, lead in
a term whose leader the replica hears, or, through the log, rewrite an entry that the replica itself already knows to be
committed. An entry the cluster has acknowledged can still be replaced on a replica that has not yet heard of the commit, after
which replicas can disagree for good.

A replica keeps its log in memory, so a restarted one starts empty. In every step below restart the next node only when the last
one has caught up (`commit_index` in `GET /v1/raft/status` equals the leader's); restarting a majority together loses data.

**Moving from the shared credential.** Start every node, one at a time, with its key *and* the shared one:
`NodeAuth.load(..., accept_shared=True)` and `HttpTransport(peers, api_key=..., auth=auth)`. Such a node proves itself with
its key, still presents the shared credential, and still accepts peers that have nothing else. `GET /v1/raft/status` on the leader
lists how each peer last proved itself. When all say `key`, restart the nodes, one at a time, without the flag and without
`api_key`. While the flag is on, the shared credential is as powerful as before; the server says so at start. It is never on by
itself, and a message with a wrong node code is refused even while it is.

**Replacing a key.** Make a new key file, `annex cluster trust ID <public key> --replace`, distribute the file, and restart the
nodes one at a time. A node whose key the others do not have yet is out of reach until they do, so replace one key at a time.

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

For operators, the main item from the lock and security audit: new database, collection and data
directories are created owner-only, mode 0700, and the files inside 0600 whatever the umask.
A database made before that change keeps its old modes: run `chmod 700` on its root (opening one whose root is reachable by group or others logs a warning saying so); a directory you create yourself keeps your mode.

## A database directory from someone else

A backup, a copy or an archive of a database is input, like a request body. Opening one must not destroy files outside
it, publish your files with it, or hang (`tests/test_tampered_store.py`, `tests/test_tampered_opening.py`):

- No link or junction inside the directory is written through, and a manifest may name only its own segments. A linked
  database root works. A linked collection is refused; set `ANNEX_ALLOW_LINKED_COLLECTIONS=1` if you made that link.
- Named pipes in place of files are refused. Logs are never cut in place, and recovery only unlinks a file that has a
  second name instead of zeroing it.
- A sequence number that no store could have reached is refused.
- Not covered: a hard link planted in the directory by someone with local access is still reached by appends and by an
  explicit erasure. Do not open a directory another local user can still modify.

A log or erasure journal damaged after a clean close is refused. `ANNEX_ACCEPT_LOG_LOSS=1` opens a damaged log with what
is still readable, which loses acknowledged writes: keep a copy of the directory first.

## The saved graph and its key

An HNSW collection of 1,000 rows or more saves its graph in `data/graph.agrf` (mode 0600), so that reopening it does not
build the graph again (`docs/STORAGE.md`). The file is a cache: if it is missing or refused, the graph is built from the
store, which takes longer and loses nothing (`tests/test_saved_graph.py`).

- **What it holds:** the links between rows, and for each live row its sequence number and an 8-byte keyed digest of its
  vector. No vector, id, text or metadata. The links show which rows are near each other.
- **The key:** a graph can hide a row from approximate search and look like any other, so the file is authenticated with a
  secret kept outside the database: `~/.local/state/annex/graph.key` (`$XDG_STATE_HOME/annex/graph.key` if that is set,
  `%LOCALAPPDATA%\annex\graph.key` on Windows), created when first needed, mode 0600. A key file that
  is empty (a power cut) is replaced; one that holds anything but a key is left alone, and nothing is saved.
  `ANNEX_GRAPH_KEY` names another path; `ANNEX_GRAPH_KEY=0` turns saving and loading off. A key inside the database
  directory is refused, because it could have come with it. Losing the key costs one build per collection. Whoever can
  read it can forge a graph for this user.
- **A directory from someone else:** its graph is not used, because its author does not have your key. A damaged or forged
  file, or a link or a named pipe in its place, also leads to a build; about 64 KiB at most is read
  before the file is known to be yours. An older file of
  your own that is put back is used only if its rows match the store and nothing was erased since. The records are another
  matter: Annex cannot tell whether the data in a directory you received is honest.
- **Erasure** shreds the file before it scans for what is left. The graph in memory, linked again around the erased row,
  is not saved, so the next open builds one from the rows that remain. A file from before an erasure is refused.
  A plain delete or update is not an erasure: the digest of the old vector is dropped at the next save, but the row can
  keep its place among the links until the graph is next loaded or built.

## Signing keys (certificates)

A server that signs certificates holds an Ed25519 seed (`ANNEX_SIGNING_KEY_FILE`, 64 hex digits, created with mode 0600). Anyone who reads that file can issue certificates in the server's name; keep it out of backups that others can read, out of the data directory that is shared, and out of version control. A key file readable by group or others is refused at load. A signature made with a key the certificate names itself proves only that the certificate was not altered; to prove who issued it, give verifiers the public key out of band and have them check with `--trust` or `trusted_keys`. The pure-Python signer is not constant time; rotation and revocation are not built yet.

