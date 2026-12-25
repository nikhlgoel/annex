"""Index construction from a :class:`CollectionConfig`."""

from __future__ import annotations

import os

from .. import kernel
from ..config import CollectionConfig
from ..types import IndexKind
from .base import VectorIndex
from .flat import FlatIndex
from .hnsw import HNSWIndex
from .hnsw_native import NativeHNSWIndex
from .space import ExactSpace, PQSpace, VectorSpace


def python_graph_reason() -> str | None:
    """Why the graph of an ``hnsw`` collection made now would be the Python one; ``None``: it would be the native one.
    (``hnsw_pq`` collections always use the Python graph.)"""
    if not kernel.HAS_NATIVE_GRAPH:
        if kernel.HAS_NATIVE:
            return f"annex-kernel {kernel.NATIVE_VERSION} has no native graph (0.3.0 or later has)"
        return str(kernel.info()["native_reason"])
    if os.environ.get("ANNEX_NATIVE_GRAPH", "1") == "0":
        return "ANNEX_NATIVE_GRAPH=0"
    return None


def build_index(config: CollectionConfig, capacity: int = 1024) -> VectorIndex:
    """Instantiate the index described by ``config``."""
    if config.index is IndexKind.HNSW_PQ:
        pq_space = PQSpace(
            config.dim,
            config.metric,
            config.pq,
            capacity=capacity,
            keep_originals=config.pq.keep_originals,
        )
        return HNSWIndex(pq_space, config.hnsw, rerank_factor=config.pq.rerank_factor)
    space: VectorSpace = ExactSpace(config.dim, config.metric, capacity=capacity)
    if config.index is IndexKind.FLAT:
        return FlatIndex(space)
    if python_graph_reason() is None:
        assert isinstance(space, ExactSpace)
        return NativeHNSWIndex(space, config.hnsw)  # ADR 0009; the Python graph is the reference
    return HNSWIndex(space, config.hnsw)
