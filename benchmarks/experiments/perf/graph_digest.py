"""A digest of every neighbour list of a native graph, and its distance count.

Run it twice, once as it is and once with `ANNEX_KERNEL_ISA=scalar`: the two digests must be equal, because the
canonical distance is the same bits on every instruction set and the graph is built from it."""

import hashlib

import numpy as np

from annex.bench.datasets import clustered_dataset
from annex.config import CollectionConfig, HNSWConfig
from annex.index.factory import build_index
from annex.index.hnsw_native import NativeHNSWIndex
from annex.types import IndexKind

n, dim = 3000, 128
data = clustered_dataset(n, dim, seed=3)
cfg = CollectionConfig(
    name="d", dim=dim, index=IndexKind.HNSW, hnsw=HNSWConfig(m=16, ef_construction=100)
)
index = build_index(cfg, n)
for i, v in enumerate(data):
    index.add(i, v)
digest = hashlib.sha256()
assert isinstance(index, NativeHNSWIndex), "needs the native graph (annex-kernel installed)"
graph = index._graph  # the digest needs every neighbour list, which only the native graph exposes
for key in range(n):
    for level in range(graph.level_of(key) + 1):
        digest.update(np.asarray(graph.neighbors(key, level), dtype=np.uint32).tobytes())
print(f"graph digest {digest.hexdigest()[:24]} | distance calls {index.stats()['distance_calls']}")
