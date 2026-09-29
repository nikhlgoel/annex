# Governance

Annex is a single-maintainer project. This document exists so that is a
*stated* structure with known rules, rather than an unstated one — and so it can
scale without being rewritten under pressure.

## Roles

| Role | Who | Can |
|---|---|---|
| **Maintainer** | @nikhlgoel | Merge, release, set direction, grant roles |
| **Reviewer** | Appointed by the maintainer after ~5 substantive merged PRs in one area | Approve PRs in that area; approval is required, merge is still the maintainer's |
| **Contributor** | Anyone with a merged PR | Everything below |
| **Participant** | Anyone | Open issues, comment, propose designs |

Reviewers are listed in [`MAINTAINERS.md`](MAINTAINERS.md) with the area they
cover. The intent is that the first two or three reviewers cover storage and
cluster, because those are the layers where a bad merge is silent.

## How decisions get made

1. **Ordinary changes** — a bug fix, a test, a doc correction, a performance
   improvement with numbers. One approval, then merge. No design discussion
   needed.
2. **Behavioural changes** — a new public API, a changed default, a new
   dependency. Open an issue first with the proposal. The maintainer responds
   within a week: *accepted*, *needs changes*, or *declined with a reason*.
3. **Architectural changes** — an on-disk format change, a new layer, a
   protocol change. These need an **ADR** (see below) merged before the code.
4. **Disagreement** — argue it in the issue with evidence. If it does not
   converge, the maintainer decides and writes the reasoning down. That
   reasoning is then quotable in future arguments.

## Architecture Decision Records

Decisions that shape the codebase live in [`docs/adr/`](docs/adr/), numbered and
immutable once merged. A decision that turns out to be wrong gets a *new* ADR
that supersedes the old one — the record of having been wrong is part of the
value.

Write an ADR when a choice will be expensive to reverse: storage formats, wire
protocols, concurrency models, dependency additions, language boundaries.

## What gets committed, and what stays local

This is a frequent source of noise in young repositories, so it is a rule:

| Committed | Not committed |
|---|---|
| Source, tests, docs, examples | `.venv/`, `target/`, `__pycache__` |
| CI, issue templates, governance | `.coverage`, `.pytest_cache`, `.mypy_cache` |
| Benchmark *results* that a claim in the docs depends on | Ad-hoc benchmark output from a local run |
| Small deterministic fixtures generated in code | Any real dataset, any embedding dump |
| `Cargo.toml` | `Cargo.lock` for the library crate (it is not an application) |
| The static site under `site/` | Anything built from it |

Data directories (`.annex-data/`, `cluster-data/`) are never committed: they are
engine output, they are large, and they encode absolute paths.

## Releases

Semantic versioning after 1.0. Before then, minor versions may break APIs and
the changelog says so explicitly. Every release: a tag, a `CHANGELOG.md` entry,
green CI on all supported Python versions, and a built wheel for the kernel.

## Adding a maintainer

If this project outgrows one person: a second maintainer is added by the
existing maintainer after sustained review work, announced in an issue, and
recorded in `MAINTAINERS.md`. Two maintainers means changes need one approval
that is not the author's. That rule starts the day the second maintainer joins.
