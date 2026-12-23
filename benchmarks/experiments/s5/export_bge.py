"""Export 20,200 rows of the bge-small embeddings for the S5 benchmark (20,000 indexed + 200 queries).

Run: /home/datan/annex/.venv/bin/python -I export_bge.py /home/datan/lme-out/emb-bge-small.npz /home/datan/s5-data/bge20k.f32
Rows are sampled without replacement with numpy seed 20261218, normalised in float64, stored little-endian float32.
"""

import sys

import numpy as np

src, dst = sys.argv[1], sys.argv[2]
vecs = np.load(src)["vecs"]
rng = np.random.default_rng(20261218)
idx = rng.choice(vecs.shape[0], 20_200, replace=False)
x = vecs[idx].astype(np.float64)
x /= np.linalg.norm(x, axis=1, keepdims=True)
x = x.astype("<f4")
assert np.isfinite(x).all()
x.tofile(dst)
print(vecs.shape, vecs.dtype, "->", x.shape, dst)
