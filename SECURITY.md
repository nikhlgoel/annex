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
[GitHub private vulnerability reporting](https://github.com/nikhlgoel/pythonPJ/security/advisories/new),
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
| Raft envelopes accepted from an unauthenticated peer causing state divergence | See the limitation below |
| In authority mode, a caller reading, writing, erasing or inferring anything about a scope its principal does not hold | See "Principals and scopes" below, including the residual side channels |

Out of scope:

* Denial of service by legitimate but expensive queries (`k=1000` over a large
  collection is slow by design; use a proxy to rate-limit).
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
  anything is written. The metadata keys `_scope`, `_by`, `_promoted_by`,
  `_promoted_from` and `_origin` are reserved and refused if a client sends them.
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
* **Administrators** manage collections, read every scope and may delete or erase
  anywhere (an operator must be able to carry out an erasure). They cannot create
  a record without a write scope.
* A collection created in authority mode is scoped. A scoped collection is refused
  (403) by a server running without principals, and a collection that was not
  created under an authority is usable by administrators only.

Residual side channels, not closed:

* **Version numbers.** Record versions come from one collection-wide sequence, so
  a tenant can estimate other tenants' write volume from gaps in the versions it
  sees.
* **Timing.** Response time is not equalised between callers or scopes.
* **No per-principal budgets or rate limits.** A principal can send as many
  queries and writes as the server accepts.

Authority mode does not add encryption, and it does not make the library safe to
share: anyone who can open the data directory can still read every scope.

## Limits enforced on every request

Bodies over `ANNEX_MAX_BODY_BYTES` (32 MiB by default) are refused with 413,
whether declared or streamed. Records are refused before any write when metadata
is nested deeper than 32 levels, exceeds 1 MiB as JSON, or holds NaN/Infinity
(strict JSON only), when text exceeds 1 Mi characters, or when an id exceeds 4,096
characters or contains `.`/`..` path segments. Validation errors never echo the
offending input. `/health` reveals only status and version.

## Dependency hygiene

The core engine has exactly one runtime dependency (NumPy). The server, CLI and
development extras are pinned by range and updated weekly by Dependabot; the
Rust kernel's dependencies are audited on the same schedule.
