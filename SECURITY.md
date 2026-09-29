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

1. **`ANNEX_API_KEY` is unset by default.** The server logs a warning at
   startup, and every route except `/health` is unauthenticated in that state.
2. **The Raft transport has no authentication or transport security.** Any host
   that can reach `/v1/raft/message` can send envelopes. Run cluster traffic on
   a private network or behind mTLS until this is addressed.
3. **`wal_sync` defaults to `False`.** Writes are durable against a process
   crash but not against power loss. Set `StorageConfig(wal_sync=True)` for a
   system of record.
4. **No encryption at rest.** Vectors and metadata are stored in the clear.

## Dependency hygiene

The core engine has exactly one runtime dependency (NumPy). The server, CLI and
development extras are pinned by range and updated weekly by Dependabot; the
Rust kernel's dependencies are audited on the same schedule.
