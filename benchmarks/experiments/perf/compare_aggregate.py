"""Aggregate several runs of `compare_hnsw_libs.py` into medians, dropping a run the machine interfered with.

    python benchmarks/experiments/perf/compare_aggregate.py run1.txt run2.txt ...

Canary, stated before looking at the numbers: the Python-graph build is a long, steady single-thread job, so a run whose
Python-graph build took more than 1.5 times the median of the runs is dropped (the machine was busy, and every figure in that run
is suspect). Per-run ratios are printed as well, because the machine drifts between runs and a ratio inside a run is the more
honest figure."""

import re
import statistics as st
import sys

LINE = re.compile(
    r"^(hnswlib|faiss IndexHNSWFlat|annex \(native graph\)|annex \(Python graph\))\s+ef=\s*(\d+)\s+recall@10=\s*([\d.]+)\s+"
    r"qps=\s*([\d.]+)\s+p50=\s*([\d.]+)ms.*?build=\s*([\d.]+)s",
    re.M,
)
ENGINES = ("hnswlib", "faiss IndexHNSWFlat", "annex (native graph)", "annex (Python graph)")
runs = {}
for path in sys.argv[1:]:
    with open(path) as handle:
        text = handle.read()
    runs[path] = {
        (m.group(1), int(m.group(2))): tuple(float(m.group(i)) for i in (3, 4, 5, 6))
        for m in LINE.finditer(text)
    }
py = {p: r[("annex (Python graph)", 32)][3] for p, r in runs.items() if r}
median_py = st.median(py.values())
kept = [p for p in py if py[p] <= 1.5 * median_py]
print(f"Python-graph builds {py}; median {median_py:.1f} s; kept {len(kept)} of {len(py)}")
for ef in (16, 32, 64, 128, 256):
    for engine in ENGINES:
        v = [runs[p][(engine, ef)] for p in kept]
        qps = [round(x[1]) for x in v]
        print(
            f"ef={ef:3d} {engine:22s} recall {v[0][0]:.3f} qps {st.median(x[1] for x in v):9.0f} "
            f"p50 {st.median(x[2] for x in v):.3f} ms build {st.median(x[3] for x in v):.2f} s   (qps per run {qps})"
        )
for p in kept:
    d = runs[p]
    h32, a32, f32 = (
        d[("hnswlib", 32)],
        d[("annex (native graph)", 32)],
        d[("faiss IndexHNSWFlat", 32)],
    )
    h64, a64 = d[("hnswlib", 64)], d[("annex (native graph)", 64)]
    print(
        f"{p}: Annex build {a32[3] / h32[3]:.2f}x hnswlib, {a32[3] / f32[3]:.2f}x FAISS; queries at ef 32 {h32[1] / a32[1]:.2f}x slower "
        f"than hnswlib and {f32[1] / a32[1]:.2f}x than FAISS, at ef 64 {h64[1] / a64[1]:.2f}x than hnswlib"
    )
