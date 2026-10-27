"""H6: under a token budget, does evidence selection beat plain top-k by similarity?

Policies fill a word budget from the top-50 candidates: (a) similarity order, (b) MMR (lambda 0.7),
(c) similarity per word (value density), (d) similarity order with near-duplicate collapse
(cosine > 0.95 to an already chosen item). Metrics: relevant documents included, and the share of
budget words spent on relevant documents."""

import json
import sys
from pathlib import Path

import numpy as np

root, name = sys.argv[1], sys.argv[2]
D = np.load(f"{root}/{name}_docs.npy")
Q = np.load(f"{root}/{name}_queries.npy")
meta = json.loads(Path(f"{root}/{name}_meta.json").read_text())
pos_of = {d: i for i, d in enumerate(meta["doc_ids"])}
toks = np.array(meta["doc_tokens"])


def run(budget, policy):
    got, prec = [], []
    for qi, qid in enumerate(meta["qids"]):
        rel = {pos_of[d] for d in meta["qrels"][qid] if d in pos_of}
        if not rel:
            continue
        sims = D @ Q[qi]
        cand = list(np.argsort(-sims)[:50])
        chosen, used = [], 0
        if policy == "density":
            floor = sims[cand[-1]]
            cand.sort(key=lambda j: -(sims[j] - floor) / max(toks[j], 20))
        while cand:
            if policy == "mmr" and chosen:
                red = np.max(D[cand] @ D[chosen].T, axis=1)
                j = cand[int(np.argmax(0.7 * sims[cand] - 0.3 * red))]
            else:
                j = cand[0]
            cand.remove(j)
            if policy == "dedup" and chosen and np.max(D[chosen] @ D[j]) > 0.95:
                continue
            if used + toks[j] > budget:
                continue
            chosen.append(j)
            used += toks[j]
        got.append(len(rel & set(chosen)))
        prec.append(sum(toks[j] for j in chosen if j in rel) / max(used, 1))
    return np.mean(got), np.mean(prec)


for budget in (300, 800, 2000):
    row = []
    for pol in ("similarity", "mmr", "density", "dedup"):
        g, p = run(budget, pol)
        row.append(f"{pol}: {g:.2f} rel docs, {p * 100:.0f}% words relevant")
    print(f"{name} budget {budget} words | " + " | ".join(row), flush=True)
