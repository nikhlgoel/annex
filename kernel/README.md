# annex-kernel

Optional native kernels for [Annex](https://github.com/nikhlgoel/annex).

The engine runs on NumPy alone. Installing this crate (0.2.0 or newer) changes latency and
nothing else: every score is the canonical float64 value, bit-identical with and without it.

| Function | Role |
|---|---|
| `fast_scan(data, query, metric)` / `fast_gather(data, keys, query, metric)` | f32 distances for the *fast pass*: AVX-512F, AVX2+FMA, NEON or scalar chosen at run time (`ANNEX_KERNEL_ISA=scalar\|avx2\|avx512\|neon` forces one), four accumulators, any summation order. Estimates with a proven error bound, never returned to callers |
| `canon_gather(data, keys, query, metric)` | the canonical distances: f64, summed sequentially in index order, no FMA. Same bits on every CPU, instruction set and thread count |
| `row_norms(data)` | canonical row norms, used by the dot-product error bound |
| `select(dists, k)` | `O(n log k)` bounded selection (NaN ranks last) |

`annex.kernel.exact_topk` runs the two-stage search: fast pass, rigorous candidate set from the
error bound, canonical re-score of the candidates, order by `(distance, key)`.

The arithmetic lives in `src/core.rs`, which has no PyO3 dependency and is
covered by `cargo test`. `src/lib.rs` is only marshalling.

```bash
maturin develop --release -m kernel/Cargo.toml   # build into the active venv
cargo test  -p annex-kernel                      # kernel unit tests; links libpython (libpython3-dev)
cargo clippy -p annex-kernel -- -D warnings
```

Annex detects the module at import time. `annex kernel` says which backend is
active and, if it is not this one, why; `annex kernel --bench` times both and
compares their answers bit for bit.
