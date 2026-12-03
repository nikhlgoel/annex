"""Write the 20,000 x 128 clustered matrix of the benchmarks as raw little-endian float32, for the graph profiler.

    python benchmarks/experiments/perf/export_profile_data.py /tmp/clustered20k.f32
    ANNEX_PROF_DATA=/tmp/clustered20k.f32 ANNEX_PROF_DIM=128 cargo test --release --manifest-path kernel/Cargo.toml \\
        --features prof -- --ignored profile --nocapture

The profiler (`graph::tests::profile`, compiled only with `--features prof`) builds the graph from this matrix with
the benchmark's parameters and prints where the cycles go."""

import sys

from annex.bench.datasets import clustered_dataset

path = sys.argv[1] if len(sys.argv) > 1 else "clustered20k.f32"
data = clustered_dataset(20_000, 128, seed=0)
data.astype("<f4").tofile(path)
print(f"wrote {data.shape[0]} x {data.shape[1]} float32 to {path}")
