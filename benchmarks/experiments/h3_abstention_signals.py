"""H3: can the engine tell, without a language model, that nothing relevant was found?

Each test query is run twice: against the full corpus (answerable) and against the corpus with its
relevant documents removed (unanswerable). Signals are scored by AUROC for separating the two."""

import json
import sys
from pathlib import Path

import numpy as np
from numpy.linalg import solve


def auroc(pos, neg):
    s = np.concatenate([pos, neg])
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    order = np.argsort(s)
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    return (ranks[y == 1].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


root, name = sys.argv[1], sys.argv[2]
D = np.load(f"{root}/{name}_docs.npy")
Q = np.load(f"{root}/{name}_queries.npy")
meta = json.loads(Path(f"{root}/{name}_meta.json").read_text())
pos_of = {d: i for i, d in enumerate(meta["doc_ids"])}
rng = np.random.default_rng(0)
bg_idx = rng.choice(len(D), 256, replace=False)
feats = {"ans": [], "unans": []}
for qi, qid in enumerate(meta["qids"]):
    rel = [pos_of[d] for d in meta["qrels"][qid] if d in pos_of]
    if not rel:
        continue
    sims = D @ Q[qi]
    bg = sims[bg_idx]
    mu, sd = bg.mean(), bg.std() + 1e-9
    for cond in ("ans", "unans"):
        s = sims.copy()
        if cond == "unans":
            s[rel] = -np.inf
        top = np.sort(np.partition(s, -10)[-10:])[::-1]
        feats[cond].append(
            [
                top[0],
                (top[0] - mu) / sd,
                top[0] - top[9],
                top[0] - top[1],
                (top[0] - top[1:].mean()),
            ]
        )
A, U = np.array(feats["ans"]), np.array(feats["unans"])
names = [
    "top-1 similarity",
    "z vs query background",
    "gap top1-top10",
    "gap top1-top2",
    "top1 - mean(top2..10)",
]
print(f"{name}: {len(A)} queries")
for j, nm in enumerate(names):
    print(f"   AUROC {auroc(A[:, j], U[:, j]):.3f}  {nm}")
print(
    f"   unanswerable queries whose best hit is still > 3 sd above the background: {(U[:, 1] > 3).mean() * 100:.0f}%"
)
# simple 5-fold logistic regression on all signals

X = np.vstack([A, U])
y = np.r_[np.ones(len(A)), np.zeros(len(U))]
Xs = (X - X.mean(0)) / X.std(0)
Xs = np.c_[Xs, np.ones(len(Xs))]
idx = rng.permutation(len(X))
folds = np.array_split(idx, 5)
scores = np.empty(len(X))
for f in folds:
    tr = np.setdiff1d(idx, f)
    w = np.zeros(Xs.shape[1])
    for _ in range(200):
        p = 1 / (1 + np.exp(-Xs[tr] @ w))
        g = Xs[tr].T @ (p - y[tr])
        H = (Xs[tr].T * (p * (1 - p))) @ Xs[tr] + 1e-3 * np.eye(len(w))
        w -= solve(H, g)
    scores[f] = Xs[f] @ w
print(f"   AUROC {auroc(scores[y == 1], scores[y == 0]):.3f}  all signals, logistic (5-fold)")
