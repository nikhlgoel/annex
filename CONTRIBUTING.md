# Contributing to Annex

Thanks for looking. This document is the short version; the rules behind it are
in [GOVERNANCE.md](GOVERNANCE.md), and the design they protect is in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Set up

```bash
git clone https://github.com/nikhlgoel/annex && cd annex
make install          # .venv + editable install with all extras
make test             # about 1,370 tests, 3 to 5 minutes
```

Optional, for the native kernel:

```bash
rustup toolchain install stable
make kernel           # maturin build + install into .venv
make kernel-test      # cargo test + clippy + fmt check
```

On Python 3.14 the kernel needs `PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1` (PyO3 0.23 supports up to
3.13), and `make kernel-test` needs the Rust version in `kernel/Cargo.toml` (1.89). On Windows use WSL2.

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
   in CI and was 93% at the last measurement (2026-12-02).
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

The project's work is tracked in [`docs/TASKS.md`](docs/TASKS.md): every commit message starts
with its task id (`T045: ...`; `T000` is housekeeping), and the register is updated when a task changes
status. Commits carry their author's own identity: no `Co-Authored-By` or other tool trailers.

Older history uses [Conventional Commits](https://www.conventionalcommits.org), because the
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

## Branches and pull requests

`main` is the default branch and holds product work only. `workbench` holds run outputs, scratch
tools and other material that is not product; it is for people continuing the research, and `main` is
merged into it, not the other way round. Open pull requests against `main`.

Fill in the template — it is short, and every checkbox is something a reviewer
would otherwise have to ask for. Small PRs get reviewed faster than large ones;
if a change exceeds ~400 lines of non-test diff, consider splitting it.

Draft PRs are welcome for early feedback. Mark them ready when CI is green.

## Where to start

Issues labelled [`good first issue`](https://github.com/nikhlgoel/annex/labels/good%20first%20issue)
are scoped to be completable without knowing the whole engine. Beyond that, the
most useful contributions right now are in
[MAINTAINERS.md](MAINTAINERS.md#reviewers): storage and cluster review.

If you want to work on something substantial, open an issue first. It is not
bureaucracy — it is so you do not spend a weekend on something that conflicts
with a design decision recorded in `docs/adr/`.

## Licence

By contributing you agree that your contribution is licensed under
[Apache-2.0](LICENSE), the same as the project.
