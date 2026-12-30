"""Scores are the same bits on every platform, instruction set and backend.

The digests below were computed on macOS arm64. A run anywhere else (CI's Linux x86-64 jobs, with and without the
kernel) has to reproduce them. The vectors are built from integers and powers of two, so they are the same bits
everywhere, and their exponents are far apart, so a different summation order or a fused multiply-add changes the
score.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

import annex
from annex import Database, kernel
from annex.types import Metric

KERNEL_DIGEST = "2d8224e9e9e41820f070c8909e470146794bdd270303563580db214bc5d94301"
ENGINE_DIGEST = "62d5891091f853c01de6bbf59aa8438cbf39d0bceaeddab4c94b56ad0bd15d70"
DIMS = (1, 3, 4, 5, 15, 16, 17, 31, 64, 127, 128, 384)
METRICS = (Metric.L2, Metric.COSINE, Metric.DOT)


def _vectors(rows: int, dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mantissa = rng.integers(-(2**23), 2**23, size=(rows, dim)).astype(np.float64)
    return np.ldexp(mantissa, rng.integers(-32, -14, size=(rows, dim))).astype(np.float32)


def kernel_digest() -> str:
    out = hashlib.sha256()
    for dim in DIMS:
        data = _vectors(200, dim, dim)
        query = _vectors(1, dim, 10_000 + dim)[0]
        keys = np.arange(len(data), dtype=np.int64)
        norms = kernel.row_norms(data)
        out.update(norms.astype("<f8").tobytes())
        for metric in METRICS:
            out.update(kernel.canon_gather(data, keys, query, metric).astype("<f8").tobytes())
            found, dists = kernel.exact_topk(data, norms, query, metric, 10)
            out.update(found.astype("<i8").tobytes() + dists.astype("<f8").tobytes())
    return out.hexdigest()


def engine_digest(root: Path) -> str:
    out = hashlib.sha256()
    data, queries = _vectors(600, 48, 1), _vectors(20, 48, 2)
    with Database(root) as db:
        for metric in METRICS:
            for index in ("flat", "hnsw"):
                coll = db.create_collection(
                    f"{metric.value}-{index}", dim=48, metric=metric.value, index=index
                )
                coll.upsert_many({"id": f"d{i}", "vector": v} for i, v in enumerate(data))
                for q in queries:
                    for hit in coll.search(q, k=10):
                        out.update(f"{hit.id}:{float(hit.score).hex()};".encode())
    return out.hexdigest()


def test_the_kernel_scores_are_the_pinned_bits():
    assert kernel_digest() == KERNEL_DIGEST


def test_the_engine_answers_are_the_pinned_bits(tmp_path):
    assert engine_digest(tmp_path) == ENGINE_DIGEST


def test_the_scalar_kernel_gives_the_same_bits(tmp_path):
    """``ANNEX_KERNEL_ISA`` is read once per process, so the scalar kernel needs a process of its own."""
    source = str(Path(annex.__file__).resolve().parent.parent)
    env = dict(os.environ, ANNEX_KERNEL_ISA="scalar")
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [source, str(Path(__file__).parent), env.get("PYTHONPATH")])
    )
    blocked = "" if kernel.HAS_NATIVE else "sys.modules['annex_kernel'] = None\n"
    script = (
        "import sys\nfrom pathlib import Path\n"
        + blocked
        + "from test_golden_scores import engine_digest, kernel_digest\n"
        + "print(kernel_digest()); print(engine_digest(Path(sys.argv[1])))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)], capture_output=True, text=True, env=env
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == [KERNEL_DIGEST, ENGINE_DIGEST]
