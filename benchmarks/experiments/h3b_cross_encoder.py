"""H3b: does a small cross-encoder over the top-10 give a usable "nothing relevant" signal?
Also reports nDCG@10 / recall@10 before and after reranking (answerable condition)."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import CrossEncoder

torch.set_num_threads(4)


def auroc(pos, neg):
    s = np.concatenate([pos, neg])
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    o = np.argsort(s)
    r = np.empty(len(s))
    r[o] = np.arange(1, len(s) + 1)
    return (r[y == 1].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def ndcg(ranked, rel, k=10):
    g = sum(1 / np.log2(i + 2) for i, d in enumerate(ranked[:k]) if d in rel)
    ideal = sum(1 / np.log2(i + 2) for i in range(min(k, len(rel))))
    return g / ideal if ideal else 0.0


root, beir, name, model = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
D = np.load(f"{root}/{name}_docs.npy")
Q = np.load(f"{root}/{name}_queries.npy")
meta = json.loads(Path(f"{root}/{name}_meta.json").read_text())
corpus = {}
for line in Path(f"{beir}/{name}/corpus.jsonl").read_text().splitlines():
    c = json.loads(line)
    corpus[c["_id"]] = (c.get("title", "") + " " + c["text"]).strip()
ids = meta["doc_ids"]
pos_of = {d: i for i, d in enumerate(ids)}
ce = CrossEncoder(model, max_length=256)
A, U, nd0, nd1, t_ce, pairs = [], [], [], [], 0.0, 0
for qi, qid in enumerate(meta["qids"]):
    rel = {pos_of[d] for d in meta["qrels"][qid] if d in pos_of}
    if not rel:
        continue
    sims = D @ Q[qi]
    for cond in ("ans", "unans"):
        s = sims.copy()
        if cond == "unans":
            s[list(rel)] = -np.inf
        top = np.argsort(-s)[:10]
        t = time.time()
        sc = ce.predict(
            [(meta["query_text"][qi], corpus[ids[j]]) for j in top],
            batch_size=10,
            show_progress_bar=False,
        )
        t_ce += time.time() - t
        pairs += 10
        (A if cond == "ans" else U).append(float(np.max(sc)))
        if cond == "ans":
            nd0.append(ndcg(list(top), rel))
            nd1.append(ndcg(list(top[np.argsort(-sc)]), rel))
print(
    f"{name} [{model.split('/')[-1]}]: abstention AUROC {auroc(np.array(A), np.array(U)):.3f} (max cross-encoder score); "
    f"nDCG@10 {np.mean(nd0):.3f} -> {np.mean(nd1):.3f} after rerank; {t_ce / pairs * 1000:.1f} ms per pair on CPU",
    flush=True,
)
