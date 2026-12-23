"""Held-out check of the fusion weight: pick the dense:lexical weight on training folds, score it on the held-out fold.

Reads the per-question scores written by fusion_tax.py for several weights (no retrieval is re-run).
"""

import json
from pathlib import Path

import numpy as np

base = Path("/home/datan/annex/benchmarks/experiments/longmemeval")
files = {
    "1:1": "fusion-tax-bge-small.json",
    "2:1": "fusion-tax-bge-small-w2-1.json",
    "3:1": "fusion-tax-bge-small-w3-1.json",
    "5:1": "fusion-tax-bge-small-w5-1.json",
}
data = {w: json.loads((base / f).read_text()) for w, f in files.items()}
rows0 = data["1:1"]["rows"]
n = len(rows0)
ids = [r["question_id"] for r in rows0] if "question_id" in rows0[0] else list(range(n))
for w, d in data.items():
    assert [r.get("question_id", i) for i, r in enumerate(d["rows"])] == ids, w
metrics = ("session_ndcg@10", "turn_ndcg@10")
score = {
    w: np.array([[r["hybrid"][m] for m in metrics] for r in d["rows"]]) for w, d in data.items()
}
dense = np.array([[r["dense"][m] for m in metrics] for r in rows0])
qtype = np.array([r["type"] for r in rows0])

rng = np.random.RandomState(0)
results = []
for _ in range(200):
    order = np.arange(n)
    folds = np.empty(n, dtype=int)
    for t in sorted(set(qtype)):  # stratified: spread each question type over 5 folds
        idx = order[qtype == t]
        rng.shuffle(idx)
        folds[idx] = np.arange(len(idx)) % 5
    held = {k: [] for k in ("dense", "1:1", "chosen")}
    picks = []
    for f in range(5):
        tr, te = folds != f, folds == f
        best = max(score, key=lambda w: score[w][tr].sum(axis=1).mean())
        picks.append(best)
        held["dense"].append(dense[te])
        held["1:1"].append(score["1:1"][te])
        held["chosen"].append(score[best][te])
    results.append({k: np.concatenate(v).mean(axis=0) for k, v in held.items()} | {"picks": picks})
print(f"{n} questions, 200 repetitions of stratified 5-fold selection among weights {list(files)}")
for k in ("dense", "1:1", "chosen"):
    m = np.array([r[k] for r in results])
    print(
        f"  held-out {k:7s} session nDCG@10 {m[:, 0].mean():.4f}   turn nDCG@10 {m[:, 1].mean():.4f}"
    )
picks = [p for r in results for p in r["picks"]]
print("  weight picked per fold:", {w: picks.count(w) for w in files})
ch = np.array([r["chosen"] for r in results]).mean(axis=0)
dn = dense.mean(axis=0)
print(f"  chosen minus dense (held-out): session {ch[0] - dn[0]:+.4f}, turn {ch[1] - dn[1]:+.4f}")
