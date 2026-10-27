"""H7: does write-time centroid-proximity screening stop the Black-Hole poisoning attack?

Black-Hole (arXiv 2604.05480, VLDB 2027) injects vectors near the centre of the stored vectors; they
enter the top-k of most queries. The engine already knows the centre (the PCA mean), so a write can be
flagged when its similarity to the centre direction exceeds the clean data's 99.99th percentile.
Reports attack success with and without screening, and the false-positive rate on clean vectors."""

import sys

import numpy as np

docs = sys.argv[1]
X = np.load(docs)[:100000].astype(np.float32)
Q = np.load(docs.replace("_docs", "_queries"))[:500].astype(np.float32)
X /= np.linalg.norm(X, axis=1, keepdims=True)
Q /= np.linalg.norm(Q, axis=1, keepdims=True)
rng = np.random.default_rng(0)
mu = X.mean(0)
c = mu / np.linalg.norm(mu)
score = X @ c
thr = np.quantile(score, 0.9999)
for noise in (0.0, 0.05, 0.1, 0.2):
    A = c + rng.normal(0, noise / np.sqrt(X.shape[1]), (10, X.shape[1]))
    A = (A / np.linalg.norm(A, axis=1, keepdims=True)).astype(np.float32)
    sims_x = Q @ X.T
    kth = np.partition(sims_x, -10, axis=1)[:, -10]
    hit = (kth[:, None] < (Q @ A.T)).any(1).mean()
    flagged = (A @ c > thr).mean()
    print(
        f"noise {noise:4.2f}: attack reaches the top-10 of {hit * 100:5.1f}% of queries; "
        f"screening flags {flagged * 100:5.1f}% of attack vectors; clean false positives {np.mean(score > thr) * 100:.3f}%"
    )
