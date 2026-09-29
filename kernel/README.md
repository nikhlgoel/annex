# annex-kernel

Optional native kernels for [Annex](https://github.com/nikhlgoel/pythonPJ).

The engine runs on NumPy alone. Installing this crate replaces three hot
operations with allocation-free Rust:

| Function | Replaces | Why it is faster |
|---|---|---|
| `gather(data, keys, query, metric)` | `data[keys] @ query` | No `(len(keys), dim)` temporary per graph expansion |
| `scan(data, query, metric)` | `data @ query` | Single pass, four-accumulator unrolled reduction |
| `select(dists, k)` | `argpartition` + `argsort` | `O(n log k)` bounded selection instead of a partial sort |

The arithmetic lives in `src/core.rs`, which has no PyO3 dependency and is
covered by `cargo test`. `src/lib.rs` is only marshalling.

```bash
maturin develop --release -m kernel/Cargo.toml   # build into the active venv
cargo test  -p annex-kernel                      # kernel unit tests
cargo clippy -p annex-kernel -- -D warnings
```

Annex detects the module at import time; `python -m annex.kernel` prints which
backend is active.
