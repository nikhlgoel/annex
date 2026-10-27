"""H8: can the engine detect a query embedded with a different model than the corpus?

Corpus: SciFact encoded with bge-small-en-v1.5 (384-d). Queries: the same SciFact queries encoded with
(a) bge-small with its query instruction (correct), (b) bge-small without the instruction (same model,
subtle misuse), (c) all-MiniLM-L6-v2 (different model, same dimension), (d) e5-small-v2 (different model,
same dimension), (e) random unit vectors. Cheap per-query signals, computed from statistics the engine
already keeps: cosine to the corpus mean direction, energy fraction in the corpus's top-32 principal
subspace, best-hit similarity. AUROC: correct (a) vs each mismatch."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

torch.set_num_threads(4)
root = Path(sys.argv[1])
D = np.load(root / "scifact_docs.npy")
meta = json.loads((root / "scifact_meta.json").read_text())
texts = meta["query_text"]
enc = {}
bge = SentenceTransformer("BAAI/bge-small-en-v1.5")
enc["bge_with_instruction"] = bge.encode(
    ["Represent this sentence for searching relevant passages: " + t for t in texts],
    normalize_embeddings=True,
)
enc["bge_no_instruction"] = bge.encode(texts, normalize_embeddings=True)
enc["minilm_l6"] = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2").encode(
    texts, normalize_embeddings=True
)
enc["e5_small_v2"] = SentenceTransformer("intfloat/e5-small-v2").encode(
    ["query: " + t for t in texts], normalize_embeddings=True
)
rng = np.random.default_rng(0)
R = rng.standard_normal((len(texts), D.shape[1]))
enc["random"] = R / np.linalg.norm(R, axis=1, keepdims=True)

mu = D.mean(0)
c = mu / np.linalg.norm(mu)
_, _, Vt = np.linalg.svd(D - mu, full_matrices=False)
P = Vt[:32]


def signals(Q):
    Qc = Q - mu
    return {
        "cos_to_corpus_mean": Q @ c,
        "energy_in_top32_subspace": (
            np.linalg.norm(Qc @ P.T, axis=1) / (np.linalg.norm(Qc, axis=1) + 1e-12)
        ),
        "best_hit_similarity": (Q @ D.T).max(1),
    }


def auroc(pos, neg):
    s = np.r_[pos, neg]
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    o = np.argsort(s)
    r = np.empty(len(s))
    r[o] = np.arange(1, len(s) + 1)
    return (r[y == 1].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


ok = signals(enc["bge_with_instruction"])
for name in ("bge_no_instruction", "minilm_l6", "e5_small_v2", "random"):
    bad = signals(enc[name])
    row = ", ".join(f"{k} {auroc(ok[k], bad[k]):.3f}" for k in ok)
    print(f"correct vs {name:20s}: AUROC {row}")
print("medians (correct):", {k: round(float(np.median(v)), 3) for k, v in ok.items()})
for name in ("minilm_l6", "e5_small_v2"):
    print(
        f"medians ({name}):",
        {k: round(float(np.median(v)), 3) for k, v in signals(enc[name]).items()},
    )
