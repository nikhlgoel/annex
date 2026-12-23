import json
from pathlib import Path

import numpy as np

base = "/home/datan/annex/benchmarks/experiments/longmemeval/"
files = {
    "1 1": "fusion-tax-bge-small.json",
    "2 1": "fusion-tax-bge-small-w2-1.json",
    "3 1": "fusion-tax-bge-small-w3-1.json",
    "5 1": "fusion-tax-bge-small-w5-1.json",
}
rng = np.random.RandomState(0)
print(
    "paired difference hybrid - dense, mean [95% bootstrap interval over questions], 470 questions"
)
for metric in ("session_ndcg@10", "turn_ndcg@10", "session_recall_any@10"):
    for label, f in files.items():
        d = json.loads(Path(base + f).read_text())
        diff = np.array(
            [r["hybrid"][metric] - r["dense"][metric] for r in d["rows"] if metric in r["hybrid"]]
        )
        idx = rng.randint(0, len(diff), size=(4000, len(diff)))
        m = diff[idx].mean(axis=1)
        m.sort()
        print(f"  {metric:22s} weights {label}: {diff.mean():+.4f} [{m[100]:+.4f}, {m[3899]:+.4f}]")
