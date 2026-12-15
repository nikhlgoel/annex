"""The HNSW graph under every mix of operations: adds, overwrites, bulk adds, removes, purges, re-adds of purged keys.

Two properties are checked after every step. The graph is sound: a node has lists only on levels 0 to its own level, and
every neighbour on level L has a node on level L. And the native graph equals the Python graph it is a port of, neighbour
list for neighbour list, and answers every query, filtered or not, identically. A build from scratch is covered by
``tests/test_native_graph.py`` and ``tests/test_batch_build.py``; what breaks first is a graph that has been changed.
"""

from __future__ import annotations

import numpy as np
import pytest

from annex import kernel
from annex.config import HNSWConfig
from annex.index.hnsw import HNSWIndex
from annex.index.space import ExactSpace
from annex.types import Metric

native = pytest.mark.skipif(
    not kernel.HAS_NATIVE_GRAPH, reason="the installed annex-kernel has no native graph"
)

CFG = HNSWConfig(m=4, ef_construction=16, ef_search=8, seed=11)
DIM = 4


def _problems_py(py: HNSWIndex) -> list[str]:
    out = []
    for lv, layer in enumerate(py._links):  # noqa: SLF001 - the reference's internals
        for key, links in layer.items():
            if py._levels.get(key, -1) < lv:  # noqa: SLF001
                out.append(f"{key} has a list on level {lv}")
            out += [
                f"{key}->{n} on level {lv}"
                for n in links
                if py._levels.get(n, -1) < lv  # noqa: SLF001
            ]
    return out


def _level(index, key: int) -> int:
    try:
        return index.levels_of(key)
    except KeyError:
        return -1


def _problems_native(nat, keys: int) -> list[str]:
    out = []
    for key in range(keys):
        top = _level(nat, key)
        for lv in range(nat.max_level + 3):
            links = nat.neighbors(key, lv)
            if links and top < lv:
                out.append(f"{key} has a list on level {lv}")
            out += [f"{key}->{n} on level {lv}" for n in links if _level(nat, n) < lv]
    return out


def _state(index, keys: int):
    nodes = []
    for key in range(keys):
        top = _level(index, key)
        nodes.append((key, top, [index.neighbors(key, lv) for lv in range(top + 1)]))
    stats = index.stats()
    fields = ("size", "nodes", "deleted", "levels", "avg_degree_l0", "distance_calls")
    return index.entry_point, index.max_level, nodes, [stats[f] for f in fields]


def _scripted(index, levels):
    """Draw the levels from ``levels`` instead of the random stream (both indexes take them from ``_random_level``)."""
    it = iter(levels)
    index._random_level = lambda: next(it)  # noqa: SLF001
    return index


def _pair():
    from annex.index.hnsw_native import NativeHNSWIndex

    py = HNSWIndex(ExactSpace(DIM, Metric.L2, capacity=4), CFG)
    nat = NativeHNSWIndex(ExactSpace(DIM, Metric.L2, capacity=4), CFG)
    return py, nat


def _overwrite_script():
    """60 keys, every fifth on level 1 and key 0 on level 2; then every key of level 1 comes back on level 0; then a bulk add."""
    rng = np.random.default_rng(4)
    data = rng.standard_normal((120, DIM)).astype(np.float32)
    first = [2 if k == 0 else 1 if k % 5 == 0 else 0 for k in range(60)]
    again = [k for k in range(60) if first[k] == 1]
    levels = first + [0] * len(again) + [1 if k % 7 == 0 else 0 for k in range(60, 120)]
    moved = (data[again] + 3.0).astype(np.float32)
    return data, levels, again, moved


def test_an_overwrite_on_a_lower_level_leaves_no_link_on_the_levels_it_left():
    # The overwrite used to drop only the links back from the node's own neighbours: nodes that had chosen it kept their
    # link on level 1 although it now lived on level 0 alone, and the bulk add that followed walked into it there and
    # raised a KeyError (the native graph instead wrote a level-1 list for a level-0 node).
    data, levels, again, moved = _overwrite_script()
    py = _scripted(HNSWIndex(ExactSpace(DIM, Metric.L2, capacity=4), CFG), levels)
    for key in range(60):
        py.add(key, data[key])
    for key, v in zip(again, moved, strict=True):
        py.add(key, v)
        assert _problems_py(py) == [], key
        assert py.levels_of(key) == 0
    py.add_many(np.arange(60, 120), data[60:])
    assert _problems_py(py) == []
    for key in again:  # each one is found where it now is
        assert py.search(py.space.get(key), 1, ef=64)[0][0] == key


@native
def test_the_native_graph_does_the_same_overwrites_and_bulk_add():
    data, levels, again, moved = _overwrite_script()
    py, nat = _pair()
    _scripted(py, levels)
    _scripted(nat, levels)
    for key in range(60):
        py.add(key, data[key])
        nat.add(key, data[key])
    for key, v in zip(again, moved, strict=True):
        py.add(key, v)
        nat.add(key, v)
        assert _problems_native(nat, 120) == [], key
        assert _state(nat, 120) == _state(py, 120)
    py.add_many(np.arange(60, 120), data[60:])
    nat.add_many(np.arange(60, 120), data[60:])
    assert _problems_native(nat, 120) == []
    assert _state(nat, 120) == _state(py, 120)
    for key in again[:4]:
        py.purge(key)
        nat.purge(key)
        assert _problems_native(nat, 120) == []
        assert _state(nat, 120) == _state(py, 120)


# ---- a seeded random mix of operations -------------------------------------------------------------------------

KEYS = 48


def _vector(rng, kind: str, metric: Metric, pool: np.ndarray) -> np.ndarray:
    if kind == "gaussian":
        v = rng.standard_normal(DIM)
    elif kind == "duplicates":  # few distinct vectors: distances tie everywhere
        v = pool[rng.integers(0, len(pool))]
    elif kind == "grid":
        v = rng.integers(-1, 2, DIM).astype(float)
    else:  # "zeros": some vectors are all zero (a cosine distance to them is a convention, not a measurement)
        v = np.zeros(DIM) if rng.random() < 0.3 else rng.standard_normal(DIM)
    v = np.asarray(v, dtype=np.float32)
    norm = float(np.linalg.norm(v))
    if metric is Metric.COSINE and norm > 0:  # the engine normalises at insert
        v = (v / norm).astype(np.float32)
    return v


def _operations(seed: int, kind: str, metric: Metric, steps: int):
    rng = np.random.default_rng(seed)
    pool = rng.standard_normal((4, DIM))
    present: set[int] = set()
    for _ in range(steps):
        r = rng.random()
        if r < 0.3:  # a new key, an overwrite, or a purged key back
            key = int(rng.integers(0, KEYS))
            present.add(key)
            yield ("add", key, _vector(rng, kind, metric, pool))
        elif r < 0.42:
            free = [k for k in range(KEYS) if k not in present]
            if free:
                keys = rng.permutation(free)[: int(rng.integers(1, min(len(free), 24) + 1))]
                present.update(keys.tolist())
                rows = np.stack([_vector(rng, kind, metric, pool) for _ in keys])
                yield ("add_many", keys, rows)
        elif r < 0.52:
            if present:
                yield ("remove", int(rng.choice(sorted(present))))
        elif r < 0.64:
            if present:
                key = int(rng.choice(sorted(present)))
                present.discard(key)
                yield ("purge", key)
        else:
            q = _vector(rng, kind, metric, pool)
            k, ef = int(rng.integers(1, 6)), int(rng.integers(1, 20))
            if r < 0.82:
                yield ("search", q, k, ef, None, "traverse", False)
            else:
                keep = rng.random(KEYS) < 0.5
                mode = "acorn" if rng.random() < 0.5 else "traverse"
                yield ("search", q, k, ef, keep, mode, rng.random() < 0.5)


def _apply(index, op, is_native: bool):
    name = op[0]
    if name == "add":
        return index.add(op[1], op[2])
    if name == "add_many":
        return index.add_many(op[1], op[2])
    if name == "remove":
        return index.remove(op[1])
    if name == "purge":
        return index.purge(op[1])
    _, q, k, ef, keep, mode, masked = op
    allow = None
    if keep is not None:

        def allow(key: int, keep=keep) -> bool:
            return bool(keep[key]) if key < len(keep) else False

        if masked and is_native:
            allow.mask = keep  # type: ignore[attr-defined]
    return index.search(q, k, ef=ef, allow=allow, filter_mode=mode)


@native
@pytest.mark.parametrize("metric", (Metric.L2, Metric.COSINE, Metric.DOT), ids=lambda m: m.value)
@pytest.mark.parametrize("kind", ("gaussian", "duplicates", "grid", "zeros"))
@pytest.mark.parametrize("seed", (0, 1))
def test_random_operations_keep_both_graphs_sound_and_equal(seed, kind, metric):
    from annex.index.hnsw_native import NativeHNSWIndex

    py = HNSWIndex(ExactSpace(DIM, metric, capacity=4), CFG)
    nat = NativeHNSWIndex(ExactSpace(DIM, metric, capacity=4), CFG)
    for step, op in enumerate(_operations(seed, kind, metric, 140)):
        assert _apply(nat, op, True) == _apply(py, op, False), (step, op[0])
        assert _problems_py(py) == [], (step, op[0])
        assert _problems_native(nat, KEYS) == [], (step, op[0])
        assert _state(nat, KEYS) == _state(py, KEYS), (step, op[0])
