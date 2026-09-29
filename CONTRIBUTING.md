# Contributing to Annex

Thanks for looking. This document is the short version; the rules behind it are
in [GOVERNANCE.md](GOVERNANCE.md), and the design they protect is in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Set up

```bash
git clone https://github.com/nikhlgoel/pythonPJ && cd pythonPJ
make install          # .venv + editable install with all extras
make test             # 226 tests, ~90 seconds
```

Optional, for the native kernel:

```bash
rustup toolchain install stable
make kernel           # maturin build + install into .venv
make kernel-test      # cargo test + clippy + fmt check
```

Everything works without Rust. `python -c "from annex import kernel; print(kernel.info())"`
tells you which backend is active.

## The loop

```bash
make fmt     # ruff format
make lint    # ruff check
make type    # mypy, zero errors required
make test    # pytest
make bench   # only if you touched anything on the hot path
```

CI runs exactly these on Python 3.10, 3.11 and 3.12, plus `cargo test` and
`cargo clippy -D warnings`.

## Rules that are actually enforced

1. **Every behavioural change needs a test.** A bug fix needs a test that fails
   without the fix — write it first and watch it fail. Coverage is gated at 80%
   in CI and currently sits at 90%.
2. **Correctness claims must be executable.** "HNSW recall is high" is a test
   that measures recall against exact brute force. "A torn write cannot corrupt
   the database" is a test that appends garbage to a live WAL and reopens it.
   Comments are not evidence.
3. **The core keeps one runtime dependency.** NumPy. Server, CLI and dev extras
   may add their own; `src/annex/` outside `server/` and `cli.py` may not.
4. **Layers stay separate.** `index/` must not import `storage/`. `query/` must
   not know which index it is planning for. `db.py` is the only place the layers
   meet. If you need to break this, that is an ADR.
5. **Performance changes come with numbers.** Before and after, from
   `make bench` or `benchmarks/backend_compare.py`, in the pull request body.
   A change that is "obviously faster" without a measurement gets asked for one.
6. **Docstrings explain *why*.** The *what* is readable from the code; the
   reasoning is not. Look at `src/annex/index/hnsw.py` for the register.

## Commits

[Conventional Commits](https://www.conventionalcommits.org), because the
changelog is generated from them:

```
feat(index): filtered traversal for the HNSW beam search
fix(storage): truncate the WAL at the first CRC failure, not the last
perf(kernel): route small gathers through the Rust extension
test(cluster): a minority partition cannot advance commit_index
docs(adr): record why membership changes apply on append
refactor(query): compile filters through named closure factories
chore(ci): pin actions to major versions
```

Scopes: `storage`, `index`, `query`, `text`, `cluster`, `kernel`, `server`,
`cli`, `bench`, `docs`, `ci`, `site`.

One logical change per commit. A commit that renames a module *and* fixes a bug
is two commits.

## Pull requests

Fill in the template — it is short, and every checkbox is something a reviewer
would otherwise have to ask for. Small PRs get reviewed faster than large ones;
if a change exceeds ~400 lines of non-test diff, consider splitting it.

Draft PRs are welcome for early feedback. Mark them ready when CI is green.

## Where to start

Issues labelled [`good first issue`](https://github.com/nikhlgoel/pythonPJ/labels/good%20first%20issue)
are scoped to be completable without knowing the whole engine. Beyond that, the
most useful contributions right now are in
[MAINTAINERS.md](MAINTAINERS.md#reviewers): storage and cluster review.

If you want to work on something substantial, open an issue first. It is not
bureaucracy — it is so you do not spend a weekend on something that conflicts
with a design decision recorded in `docs/adr/`.

## Licence

By contributing you agree that your contribution is licensed under
[Apache-2.0](LICENSE), the same as the project.
