"""Encode a BEIR dataset with bge-small-en-v1.5 (384-d, normalised)."""

import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

torch.set_num_threads(4)
name, root, out, cap = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
d = f"{root}/{name}"
corpus = [json.loads(ln) for ln in Path(f"{d}/corpus.jsonl").read_text().splitlines()]
queries = {
    q["_id"]: q["text"]
    for q in map(json.loads, Path(f"{d}/queries.jsonl").read_text().splitlines())
}
split = "test" if name != "quora" else "test"
qrels = {}
for i, line in enumerate(Path(f"{d}/qrels/{split}.tsv").read_text().splitlines()):
    if i == 0:
        continue
    qid, did, s = line.rstrip("\n").split("\t")
    if int(s) > 0:
        qrels.setdefault(qid, []).append(did)
qids = sorted(qrels)
if len(corpus) > cap:
    need = {x for q in qids for x in qrels[q]}
    random.seed(0)
    keep = [c for c in corpus if c["_id"] in need]
    rest = [c for c in corpus if c["_id"] not in need]
    random.shuffle(rest)
    corpus = keep + rest[: cap - len(keep)]
m = SentenceTransformer("BAAI/bge-small-en-v1.5")
m.max_seq_length = 256
t = time.time()
texts = [(c.get("title", "") + " " + c["text"]).strip() for c in corpus]
D = m.encode(
    texts, batch_size=128, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
)
Q = m.encode(
    ["Represent this sentence for searching relevant passages: " + queries[q] for q in qids]
    if name != "quora"
    else [queries[q] for q in qids],
    batch_size=128,
    normalize_embeddings=True,
    convert_to_numpy=True,
    show_progress_bar=False,
)
np.save(f"{out}/{name}_docs.npy", D.astype(np.float32))
np.save(f"{out}/{name}_queries.npy", Q.astype(np.float32))
Path(f"{out}/{name}_meta.json").write_text(
    json.dumps(
        {
            "doc_ids": [c["_id"] for c in corpus],
            "qids": qids,
            "qrels": qrels,
            "doc_tokens": [len(t.split()) for t in texts],
            "query_text": [queries[q] for q in qids],
        },
    )
)
print(name, D.shape, Q.shape, f"{time.time() - t:.0f}s", flush=True)
