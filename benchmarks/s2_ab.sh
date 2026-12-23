#!/usr/bin/env bash
# S2 measurements, alternating and idle-gated as in benchmarks/rwlock_ab.sh:
#   search_many (Annex, new kernel) against hnswlib knn_query on SIFT (benchmarks/experiments/perf/search_many_vs_hnswlib.py),
#   and the kernel-only lock comparison (benchmarks/rwlock_kernel_ab.py), old kernel against new.
# Usage: NEW=<python with the new kernel> OLD=<python with the old kernel> PEER=<python with hnswlib and h5py>
#        DATA=<dir written by search_many_vs_hnswlib.py prep> OUT=<dir> [ROUNDS=5] bash benchmarks/s2_ab.sh
set -u
T=${T:-$(cd "$(dirname "$0")/.." && pwd)}
OUT=${OUT:?a directory for the raw output}
ROUNDS=${ROUNDS:-5}
GATE_MAX=${GATE_MAX:-600}
OLD=${OLD:?the python of the venv with the old kernel}
NEW=${NEW:?the python of the venv with the new kernel}
PEER=${PEER:?the python of the venv with hnswlib}
DATA=${DATA:?the prepared SIFT directory}
cd $T

busy() {  # busy cores over one second
  local a b
  a=($(head -1 /proc/stat)); sleep 1; b=($(head -1 /proc/stat))
  local ta=0 tb=0 i
  for i in 1 2 3 4 5 6 7 8; do ta=$((ta + a[i])); tb=$((tb + b[i])); done
  local idle=$(( (b[4] + b[5]) - (a[4] + a[5]) )) tot=$((tb - ta))
  awk -v i=$idle -v t=$tot -v n=$(nproc) 'BEGIN { printf "%.2f", (1 - i / t) * n }'
}

gate() {  # wait for 3 quiet seconds in a row; print what was seen
  local start=$SECONDS quiet=0 b
  while :; do
    b=$(busy)
    if awk -v b=$b 'BEGIN { exit !(b < 0.5) }'; then quiet=$((quiet + 1)); else quiet=0; fi
    [ $quiet -ge 3 ] && { echo "quiet (busy $b cores) after $((SECONDS - start)) s"; return; }
    [ $((SECONDS - start)) -ge $GATE_MAX ] && { echo "NOT QUIET: busy $b cores after $GATE_MAX s"; return; }
  done
}

S=$OUT/sift.raw
K=$OUT/kernel.raw
echo "# uptime at start: $(uptime)" | tee $S > $K
for r in $(seq 1 $ROUNDS); do
  for side in annex hnswlib; do
    PY=$NEW; [ $side = hnswlib ] && PY=$PEER
    g=$(gate); echo "## round $r $side; gate: $g" >> $S
    PYTHONPATH=$T/src $PY benchmarks/experiments/perf/search_many_vs_hnswlib.py $side $DATA >> $S 2>&1
  done
  for k in old new; do
    PY=$OLD; [ $k = new ] && PY=$NEW
    g=$(gate); echo "## round $r kernel $k; gate: $g" >> $K
    PYTHONPATH=$T/src $PY benchmarks/rwlock_kernel_ab.py "$k" >> $K 2>&1
  done
  echo "round $r done $(date +%T)"
done
echo "# uptime at end: $(uptime)" | tee -a $S >> $K
echo S2_AB_DONE
