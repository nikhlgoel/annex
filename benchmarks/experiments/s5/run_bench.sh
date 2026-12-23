#!/usr/bin/env bash
# S5 benchmark driver: builds the kernel tests with the s5 feature into a separate target dir and runs the ignored
# `s5_bench` test (alternating A/B, single thread, pinned to one core) on one dataset.
# Usage: run_bench.sh clustered|bge|synth200k <out-file>
set -euo pipefail
OUT=$(realpath -m "$2")
export CARGO_TARGET_DIR=/home/datan/s5-target
cd /home/datan/annex/kernel
BIN=$(cargo test --release -p annex-kernel --features s5 --no-run --message-format=json 2>/dev/null \
  | python3 -c 'import sys, json
for line in sys.stdin:
    m = json.loads(line)
    if m.get("reason") == "compiler-artifact" and m.get("executable") and m["target"]["name"] == "annex_kernel":
        print(m["executable"])' | tail -1)
echo "binary: $BIN" >&2
case "$1" in
  clustered) export S5_DATA=/home/datan/lme-out/clustered20k.f32 S5_DIM=128 S5_METRIC=l2 S5_INDEX=19800 S5_QUERIES=200 ;;
  bge) export S5_DATA=/home/datan/s5-data/bge20k.f32 S5_DIM=384 S5_METRIC=cosine S5_INDEX=20000 S5_QUERIES=200 ;;
  synth200k) export S5_SYNTH=200200 S5_DIM=128 S5_METRIC=l2 S5_INDEX=200000 S5_QUERIES=200 ;;
  *) echo "unknown dataset $1" >&2; exit 2 ;;
esac
export S5_REPS=${S5_REPS:-11}
{
  echo "# $(date -Is) host $(hostname) cpu: $(lscpu | sed -n 's/^Model name: *//p')"
  echo "# load before: $(cat /proc/loadavg)"
  echo "# git HEAD $(git -C /home/datan/annex rev-parse --short HEAD) (kernel sources uncommitted, see S5-NOTES.md)"
  taskset -c 3 "$BIN" --ignored s5_bench --exact graph::lvq8_search::tests::s5_bench --nocapture --test-threads=1 2>&1 | grep -E '^S5'
  echo "# load after: $(cat /proc/loadavg)"
} | tee "$OUT"
