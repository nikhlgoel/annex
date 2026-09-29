# Tech stack

Every choice here is deliberate, and each one names what it is *for*. Nothing is
in this list because it is popular.

## Runtime

| Layer | Choice | Why this one |
|---|---|---|
| Engine language | **Python 3.10+** | The design is the artefact; Python keeps 5,300 lines of storage, index, MVCC and consensus code readable. Everything on the hot path is either NumPy or Rust. |
| Array storage & BLAS | **NumPy ≥ 1.24** | The *only* runtime dependency of the core. Provides contiguous `float32` matrices and a multi-threaded `sgemv` that no hand-written scalar kernel beats. |
| Native kernel | **Rust 1.74+ / PyO3 0.23 / maturin** | Optional. Allocation-free gather and bounded top-k. Chosen over C for memory safety across the FFI boundary, and over Cython/numba because a pre-built wheel beats an install-time compiler. See [ADR-0007](adr/0007-rust-kernel-scope.md). |
| HTTP API | **FastAPI + Uvicorn + Pydantic v2** | Request validation is declarative and the OpenAPI document is generated, so the API description cannot drift from the API. Optional extra. |
| CLI | **Typer + Rich** | Type hints become the argument parser; Rich renders the result table and the query plan legibly. Optional extra. |

## Development

| Purpose | Choice | Why |
|---|---|---|
| Tests | **pytest** | 226 tests. Fixtures and parametrisation carry the cross-backend and cross-metric matrices. |
| Coverage | **pytest-cov** | Gated at 80% in CI, currently 90%. |
| Lint + format | **ruff** | One tool for flake8, isort, pyupgrade, bugbear and formatting. Fast enough to run on every save. |
| Types | **mypy** | Zero errors is a hard CI gate, not advisory. |
| Rust checks | **cargo test, clippy `-D warnings`, rustfmt** | The kernel's arithmetic is tested with no Python in the loop. |
| Build backend | **hatchling** (Python), **maturin** (Rust) | PEP 517 for both; the kernel ships as a separate optional wheel. |
| Container | **Dockerfile**, `python:3.11-slim`, non-root | For running the HTTP server, not for development. |

## Website

| Purpose | Choice | Why |
|---|---|---|
| Site | **Hand-written HTML/CSS/ES modules** | No bundler, no framework, no lockfile — see [ADR-0008](adr/0008-static-site-no-build-step.md). |
| Interactive demo | **~300 lines of vanilla JavaScript** | A port of the retrieval path, running client-side. No backend to keep alive or pay for. |
| Fonts | **Archivo + IBM Plex Sans/Mono** | Loaded from Google Fonts with real fallback stacks; the page is fully legible if the request is blocked. |
| Hosting | **GitHub Pages** | Deployed from `site/` by a workflow on push to `main`. |

## Continuous integration

| Job | Runs |
|---|---|
| `test` | Python 3.10 / 3.11 / 3.12 — ruff, mypy, pytest with coverage gate |
| `kernel` | `cargo fmt --check`, `cargo clippy -D warnings`, `cargo test`, maturin build, then the Python suite *against the native backend* |
| `smoke` | Both examples, a small benchmark, and the full CLI path end to end |
| `site` | HTML/JS syntax check, plus a headless run of the demo asserting it returns results |
| `pages` | Deploys `site/` to GitHub Pages on `main` |

## Deliberately not used

| Not used | Why |
|---|---|
| FAISS, hnswlib, Annoy, ScaNN | The indexes are the point of the project ([ADR-0001](adr/0001-implement-from-scratch.md)) |
| SQLite, RocksDB, LMDB | Same, for the storage layer |
| PyTorch, sentence-transformers | Annex indexes vectors; producing them is a separate concern and a very large dependency |
| Poetry, PDM | `pyproject.toml` plus pip is enough for a library with one runtime dependency |
| React, Tailwind, Vite | Out of proportion to a single page ([ADR-0008](adr/0008-static-site-no-build-step.md)) |
| `asyncio` inside the engine | The engine is CPU-bound in NumPy; async would add colour without adding throughput. The *server* is async, at the edge where it helps |
