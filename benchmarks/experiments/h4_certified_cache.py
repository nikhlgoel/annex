"""H4: how often can a proven cached answer be reused, with proof, for a paraphrased query?

Quora duplicate pairs: one question plays the cached query q0, its duplicate the new query q.
With S = exact top-(k+m) of q0 and tau = distance of the nearest vector outside S, every vector
outside S is at least tau - delta from q (triangle inequality, delta = |q - q0|). If the k-th exact
distance from q within S is <= tau - delta, S provably contains q's exact top-k."""

import json
import sys
from pathlib import Path

import numpy as np

root, k = sys.argv[1], 10
D = np.load(f"{root}/quora_docs.npy")
Q = np.load(f"{root}/quora_queries.npy")
meta = json.loads(Path(f"{root}/quora_meta.json").read_text())
pos_of = {d: i for i, d in enumerate(meta["doc_ids"])}
pairs = [
    (qi, pos_of[meta["qrels"][qid][0]])
    for qi, qid in enumerate(meta["qids"])
    if meta["qrels"][qid][0] in pos_of
][:2000]
dn = (D * D).sum(1)
ms = (0, 10, 40, 190, 990)
hits = dict.fromkeys(ms, 0)
wrong = 0
deltas, gaps = [], []
for qi, p in pairs:
    q0, q = D[p], Q[qi]
    d0 = np.sqrt(np.maximum(dn - 2 * D @ q0 + q0 @ q0, 0))
    d0[p] = np.inf  # the cached query is not its own answer
    order = np.argsort(d0)
    dq = np.sqrt(np.maximum(dn - 2 * D @ q + q @ q, 0))
    dq[p] = np.inf
    delta = float(np.linalg.norm(q - q0))
    deltas.append(delta)
    true_k = np.sort(dq)[k - 1]
    for m in ms:
        S = order[: k + m]
        tau = d0[order[k + m]]
        tk = np.sort(dq[S])[k - 1]
        if tk <= tau - delta:
            hits[m] += 1
            if not np.isclose(tk, true_k):
                wrong += 1
    gaps.append(d0[order[k]] - d0[order[k - 1]])
n = len(pairs)
print(
    f"quora paraphrase pairs: {n}; median delta (|q - q0|, unit vectors) {np.median(deltas):.3f}; "
    f"median gap between 10th and 11th neighbour of q0 {np.median(gaps):.4f}"
)
for m in ms:
    print(f"   cache keeps top-{k + m}: proven reuse for {hits[m] / n * 100:5.1f}% of paraphrases")
print(f"   proven hits that were wrong: {wrong} (must be 0)")
