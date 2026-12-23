import json
from pathlib import Path

files = {
    "1 1 (default)": "fusion-tax-bge-small.json",
    "2 1": "fusion-tax-bge-small-w2-1.json",
    "3 1": "fusion-tax-bge-small-w3-1.json",
    "5 1": "fusion-tax-bge-small-w5-1.json",
    "1 2": "fusion-tax-bge-small-w1-2.json",
}
base = "/home/datan/annex/benchmarks/experiments/longmemeval/"
names = ["session_recall_any@5", "session_recall_any@10", "session_ndcg@10", "turn_ndcg@10"]
first = True
print(
    "| weights (dense lexical) | "
    + " | ".join(f"{n}: hybrid mean" for n in names)
    + " | session_ndcg@10 below dense | turn_ndcg@10 below dense |"
)
for label, f in files.items():
    try:
        d = json.loads(Path(base + f).read_text())
    except FileNotFoundError:
        print("missing", f)
        continue
    s = d["summary"]
    cells = [f"{s[n]['ALL']['mean_hybrid']:.4f}" for n in names]
    if first:
        print(
            "| dense alone | "
            + " | ".join(f"{s[n]['ALL']['mean_dense']:.4f}" for n in names)
            + " | | |"
        )
        print(
            "| BM25 alone | "
            + " | ".join(f"{s[n]['ALL']['mean_bm25']:.4f}" for n in names)
            + " | | |"
        )
        first = False
    print(
        f"| {label} | "
        + " | ".join(cells)
        + f" | {s['session_ndcg@10']['ALL']['hybrid_below_dense']} / 470 | {s['turn_ndcg@10']['ALL']['hybrid_below_dense']} / 470 |"
    )
