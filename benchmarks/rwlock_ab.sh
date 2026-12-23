#!/usr/bin/env bash
# Alternating old/new kernel measurements for L30. Same python tree; only the kernel build (venv) differs.
# Before every run it waits (up to GATE_MAX s) until the machine has been near idle (< 0.5 busy core) for 3 s running,
# and logs the busy cores it saw, so a run beside someone else's load is visible in the raw file.
set -u
T=/home/datan/wt/rwlock
OUT=/home/datan/wt/rwlock-out
ROUNDS=${ROUNDS:-5}
GATE_MAX=${GATE_MAX:-600}
OLD=/home/datan/wt/rwlock-old-venv/bin/python
NEW=/home/datan/wt/rwlock-venv/bin/python
cd $T
S=$OUT/scaling.raw
R=$OUT/readpath.raw
B=$OUT/build.raw
: > $S; : > $R; : > $B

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

echo "# uptime at start: $(uptime)" | tee -a $S $R $B
for r in $(seq 1 $ROUNDS); do
  for k in old new; do
    PY=$OLD; [ $k = new ] && PY=$NEW
    g=$(gate); echo "## round $r kernel $k; gate: $g" >> $S
    PYTHONPATH=$T/src $PY benchmarks/read_scaling.py >> $S 2>&1
    g=$(gate); echo "## round $r kernel $k; gate: $g" >> $R
    PYTHONPATH=$T/src $PY benchmarks/read_path_ab.py "$k" >> $R 2>&1
    g=$(gate); echo "## round $r kernel $k; gate: $g" >> $B
    PYTHONPATH=$T/src $PY benchmarks/rwlock_build_ab.py "$k" >> $B 2>&1
    echo "round $r $k done $(date +%T)"
  done
done
echo "# uptime at end: $(uptime)" | tee -a $S $R $B
echo AB_DONE
