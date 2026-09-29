# Maintainers

| Area | Maintainer | Scope |
|---|---|---|
| Everything | [@nikhlgoel](https://github.com/nikhlgoel) | Direction, releases, final review |

## Reviewers

None yet. See [GOVERNANCE.md](GOVERNANCE.md#roles) for how the role is granted —
roughly five substantive merged pull requests in one area.

Areas currently looking for a reviewer, in order of how much a second pair of
eyes would help:

1. **`src/annex/storage/`** — durability bugs are silent until a crash.
2. **`src/annex/cluster/`** — consensus bugs are silent until a partition.
3. **`kernel/`** — anyone comfortable with Rust, PyO3 and SIMD.

## Response times

This is a personal project maintained alongside other work. Realistic
expectations, rather than aspirational ones:

| | Target |
|---|---|
| Issue triage | within 5 days |
| Pull request first response | within 7 days |
| Security report acknowledgement | within 72 hours |

If something has gone quiet for longer than that, a comment on the thread is
welcome and not considered rude.
