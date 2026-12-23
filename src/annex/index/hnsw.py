"""Hierarchical Navigable Small World graph - implemented from scratch.

This is a faithful implementation of Malkov & Yashunin (2016), including the
parts most toy implementations skip:

* exponentially decaying **layer assignment** (``floor(-ln(U) * mL)``), which
  gives the skip-list-like logarithmic search;
* the **neighbour selection heuristic** (Algorithm 4) rather than plain
  top-``M`` selection - this is what keeps the graph navigable in clustered
  data instead of collapsing into disconnected hubs;
* **bidirectional link pruning** with ``M_max0 = 2M`` on the base layer;
* **batched distance evaluation**: every graph expansion computes the distances
  to all unvisited neighbours in a single vectorised call, which is what makes
  a pure-Python graph walk competitive;
* **tombstoned deletes** with predicate-filtered traversal, so metadata filters
  are applied *inside* the search rather than as a lossy post-filter.

Complexity is ``O(log N)`` expected hops per query with ``O(M)`` work per hop.
"""

from __future__ import annotations

import heapq
import math
import random

import numpy as np

from ..config import HNSWConfig
from ..errors import IndexError_
from ..kernel import rank_canonical
from ..types import Metric
from .base import Predicate, VectorIndex
from .space import PQSpace, VectorSpace

FILTER_MODES = ("traverse", "acorn")

#: a bulk build commits batches of at most ``1 / BATCH_SHARE`` of the nodes already in the graph and ``BATCH_MAX`` points
#: (the same numbers as ``BatchPlan::default()`` in the kernel; the differential tests fail if they ever differ)
BATCH_SHARE = 8
BATCH_MAX = 512


class HNSWIndex(VectorIndex):
    """Graph-based ANN index over an arbitrary :class:`VectorSpace`."""

    def __init__(
        self,
        space: VectorSpace,
        config: HNSWConfig | None = None,
        *,
        rerank_factor: int = 8,
    ) -> None:
        self.space = space
        self.cfg = config or HNSWConfig()
        self.metric: Metric = space.metric
        self.rerank_factor = max(1, rerank_factor)

        self._levels: dict[int, int] = {}
        self._links: list[dict[int, list[int]]] = []
        self._deleted: set[int] = set()
        self._entry: int | None = None
        self._max_level: int = -1
        self._rng = random.Random(self.cfg.seed)
        self._mL = self.cfg.level_multiplier or (1.0 / math.log(max(self.cfg.m, 2)))
        self._distance_calls = 0

    # ------------------------------------------------------------------
    # properties
    # ------------------------------------------------------------------
    @property
    def size(self) -> int:
        return len(self._levels) - len(self._deleted)

    @property
    def entry_point(self) -> int | None:
        return self._entry

    @property
    def max_level(self) -> int:
        return self._max_level

    def levels_of(self, key: int) -> int:
        return self._levels[key]

    def neighbors(self, key: int, level: int = 0) -> list[int]:
        if level >= len(self._links):
            return []
        return list(self._links[level].get(key, ()))

    # ------------------------------------------------------------------
    # construction
    # ------------------------------------------------------------------
    def _random_level(self) -> int:
        return int(-math.log(max(self._rng.random(), 1e-12)) * self._mL)

    def _ensure_levels(self, level: int) -> None:
        while len(self._links) <= level:
            self._links.append({})

    def add(self, key: int, vector: np.ndarray) -> None:
        vector = np.ascontiguousarray(vector, dtype=np.float32)
        if key in self._levels:
            self._detach(key)
        self.space.set(key, vector)
        self._deleted.discard(key)
        self._insert(key, vector, self._random_level())

    def relink(self, key: int) -> None:
        """Insert ``key``'s node again from the vector already stored, detaching it first if the graph holds it.

        The vector store is never written: a quantised space need not re-encode a decoded vector to the same code, and
        a purge would wipe the row the exact scan reads."""
        if key in self._levels:
            self._detach(key)
        vector = np.array(self.space.get(key), dtype=np.float32)
        self._insert(key, vector, self._random_level())

    def _insert(self, key: int, vector: np.ndarray, level: int) -> None:
        self._levels[key] = level
        self._ensure_levels(level)
        for lv in range(level + 1):
            self._links[lv].setdefault(key, [])

        if self._entry is None:
            self._entry = key
            self._max_level = level
            return

        ctx = self.space.query_context(vector)
        ep = self._entry
        ep_dist = float(self.space.distances_ctx(ctx, np.array([ep], dtype=np.int64))[0])

        # Phase 1: zoom in through the layers above this node's top level.
        for lv in range(self._max_level, level, -1):
            ep, ep_dist = self._greedy_descend(ctx, ep, ep_dist, lv)

        # Phase 2: insert with a beam search on every layer we belong to.
        m_at = lambda lv: self.cfg.m_max0 if lv == 0 else self.cfg.m  # noqa: E731
        for lv in range(min(level, self._max_level), -1, -1):
            candidates = self._search_layer(ctx, [(ep_dist, ep)], self.cfg.ef_construction, lv)
            selected = self._select_neighbors(key, candidates, self.cfg.m)
            self._links[lv][key] = list(selected)
            for nb in selected:
                nb_links = self._links[lv].setdefault(nb, [])
                if key not in nb_links:
                    nb_links.append(key)
                if len(nb_links) > m_at(lv):
                    pruned = self._select_neighbors(
                        nb,
                        self._dists_from(nb, nb_links),
                        m_at(lv),
                    )
                    self._links[lv][nb] = list(pruned)
            if candidates:
                ep_dist, ep = min(candidates)

        if level > self._max_level:
            self._max_level = level
            self._entry = key

    def add_many(
        self,
        keys,
        vectors,
        *,
        threads: int = 0,
        share: int = BATCH_SHARE,
        max_batch: int = BATCH_MAX,
    ) -> None:
        """Insert many vectors in planned batches (the specification of the native bulk build; ``threads`` is ignored here).

        A batch is planned all at once against the graph as it stood when the batch began, with each point also measured,
        exactly, against the earlier points of its own batch, and then committed in key order: a point's own links, the links
        back to it (a node's list over its cap is chosen again once, not after every link), and the entry point. The result is
        a function of the graph, the keys, their levels and the plan alone, not of how the work is divided. A batch of one
        point is :meth:`add`. The keys must be new and distinct.
        """
        from .space import ExactSpace

        keys = [int(k) for k in keys]
        n = len(keys)
        if not isinstance(self.space, ExactSpace):
            for key, vector in zip(keys, vectors, strict=True):
                self.add(key, vector)
            return
        matrix = np.ascontiguousarray(vectors, dtype=np.float32).reshape(n, -1)
        if len(set(keys)) != n or any(k in self._levels for k in keys):
            raise IndexError_("add_many takes keys that are new and distinct")
        levels = [self._random_level() for _ in keys]
        for key, vector in zip(keys, matrix, strict=True):
            self.space.set(key, vector)
            self._deleted.discard(key)
        i = 0
        while i < n:
            if self._entry is None:
                b = 1
            else:
                b = min(max(1, min(len(self._levels) // max(share, 1), max(max_batch, 1))), n - i)
            if b == 1:
                self._insert(keys[i], matrix[i], levels[i])
            else:
                self._commit_batch(keys[i : i + b], matrix[i : i + b], levels[i : i + b])
            i += b

    def _plan_point(
        self,
        keys: list[int],
        matrix: np.ndarray,
        levels: list[int],
        i: int,
        entry: int,
        max_level: int,
    ) -> list[list[int]]:
        """The neighbours point ``i`` of a batch chooses on each of its layers, from the graph as it is (nothing is changed)."""
        key, level = keys[i], levels[i]
        ctx = self.space.query_context(matrix[i])
        ep = entry
        ep_dist = float(self.space.distances_ctx(ctx, np.array([ep], dtype=np.int64))[0])
        for lv in range(max_level, level, -1):
            ep, ep_dist = self._greedy_descend(ctx, ep, ep_dist, lv)
        cands: list[list[tuple[float, int]]] = [[] for _ in range(level + 1)]
        for lv in range(min(level, max(max_level, 0)), -1, -1):
            found = self._search_layer(ctx, [(ep_dist, ep)], self.cfg.ef_construction, lv)
            if found:
                ep_dist, ep = min(found)
            cands[lv] = found
        for lv in range(level + 1):
            earlier = [keys[j] for j in range(i) if levels[j] >= lv]
            if earlier:
                cands[lv] = sorted(cands[lv] + self._dists_from(key, earlier))[
                    : self.cfg.ef_construction
                ]
        return [self._select_neighbors(key, cands[lv], self.cfg.m) for lv in range(level + 1)]

    def _commit_batch(self, keys: list[int], matrix: np.ndarray, levels: list[int]) -> None:
        entry, max_level = self._entry, self._max_level
        assert entry is not None
        for key, level in zip(keys, levels, strict=True):
            self._levels[key] = level
            self._ensure_levels(level)
            for lv in range(level + 1):
                self._links[lv][key] = []
        plans = [
            self._plan_point(keys, matrix, levels, i, entry, max_level) for i in range(len(keys))
        ]
        for key, plan in zip(keys, plans, strict=True):
            for lv, chosen in enumerate(plan):
                self._links[lv][key] = list(chosen)
        for lv in range(max(levels) + 1):
            cap = self.cfg.m_max0 if lv == 0 else self.cfg.m
            groups: dict[int, list[int]] = {}
            for key, plan in zip(keys, plans, strict=True):
                if lv < len(plan):
                    for target in plan[lv]:
                        groups.setdefault(target, []).append(key)
            lists: dict[int, list[int]] = {}
            for target in sorted(groups):
                chosen = list(self._links[lv][target])
                for p in groups[target]:
                    if p not in chosen:
                        chosen.append(p)
                if len(chosen) > cap:
                    chosen = self._select_neighbors(target, self._dists_from(target, chosen), cap)
                lists[target] = chosen
            for target, chosen in lists.items():
                self._links[lv][target] = chosen
        for key, level in zip(keys, levels, strict=True):
            if level > self._max_level:
                self._max_level = level
                self._entry = key

    def _detach(self, key: int) -> None:
        """Take ``key``'s node out of the graph and reconnect every node that linked to it (a purge, and an overwrite).

        Links are not symmetric, so every adjacency list on the node's levels is checked (O(n M)). Each node that lost
        the link is re-linked from its remaining neighbours plus the detached node's neighbours, with the same diversity
        heuristic as insertion. Dropping only the links back from the node's own neighbours, as an overwrite once did,
        leaves links to it from the nodes it did not choose; when the key comes back on a lower level those point at
        levels it no longer has, and a later search or batch walks into a node that is not there. The engine never
        overwrites a key (every version gets a new one), so the cost is the cost of erasure.
        """
        top = self._levels[key]
        for lv in range(min(top, len(self._links) - 1) + 1):
            layer = self._links[lv]
            via = [n for n in layer.pop(key, []) if n != key]
            limit = self.cfg.m_max0 if lv == 0 else self.cfg.m
            for node, links in layer.items():
                if key not in links:
                    continue
                pool = {c for c in (*links, *via) if c != key and c != node and c in layer}
                layer[node] = self._select_neighbors(
                    node, self._dists_from(node, sorted(pool)), limit
                )
        del self._levels[key]
        if self._entry == key:
            self._entry, self._max_level = None, -1
            for cand, lvl in self._levels.items():
                if self._entry is None or lvl > self._max_level:
                    self._entry, self._max_level = cand, lvl

    def remove(self, key: int) -> None:
        if key not in self._levels:
            raise IndexError_(f"unknown key {key}")
        self._deleted.add(key)

    def purge(self, key: int) -> None:
        """Remove ``key`` from the graph, reconnect what pointed at it (see :meth:`_detach`), and wipe its vector."""
        if key not in self._levels:
            raise IndexError_(f"unknown key {key}")
        self._detach(key)
        self._deleted.discard(key)
        self.space.wipe(key)

    # ------------------------------------------------------------------
    # search
    # ------------------------------------------------------------------
    def _dists_from(self, a: int, keys: list[int]) -> list[tuple[float, int]]:
        """``(distance(a, key), key)`` for each of ``keys``, computed in one batch."""
        if not keys:
            return []
        self._distance_calls += len(keys)
        return list(zip(self.space.distances_among(a, keys).tolist(), keys, strict=True))

    def _greedy_descend(self, ctx, ep: int, ep_dist: float, level: int) -> tuple[int, float]:
        """Single-entry greedy walk used on the upper (sparse) layers."""
        layer = self._links[level]
        improved = True
        while improved:
            improved = False
            nbs = layer.get(ep)
            if not nbs:
                break
            keys = np.fromiter(nbs, dtype=np.int64, count=len(nbs))
            dists = self.space.distances_ctx(ctx, keys)
            self._distance_calls += len(keys)
            j = int(np.argmin(dists))
            if float(dists[j]) < ep_dist:
                ep_dist = float(dists[j])
                ep = int(keys[j])
                improved = True
        return ep, ep_dist

    def _search_layer(
        self,
        ctx,
        entry_points: list[tuple[float, int]],
        ef: int,
        level: int,
        allow: Predicate | None = None,
        skip_deleted: bool = False,
    ) -> list[tuple[float, int]]:
        """Beam search on one layer.

        ``candidates`` is a min-heap on distance (frontier), ``results`` a
        max-heap (stored negated) capped at ``ef``.  Filtering is applied to the
        *result set only* - deleted or filtered-out nodes are still traversed so
        the graph never becomes disconnected under selective filters.
        """
        layer = self._links[level]
        visited: set[int] = {k for _, k in entry_points}
        candidates: list[tuple[float, int]] = list(entry_points)
        heapq.heapify(candidates)
        results: list[tuple[float, int]] = []
        for d, k in entry_points:
            if self._acceptable(k, allow, skip_deleted):
                heapq.heappush(results, (-d, k))
        while len(results) > ef:
            heapq.heappop(results)

        while candidates:
            dist, node = heapq.heappop(candidates)
            if results and len(results) >= ef and dist > -results[0][0]:
                break
            nbs = layer.get(node)
            if not nbs:
                continue
            fresh = [n for n in nbs if n not in visited]
            if not fresh:
                continue
            visited.update(fresh)
            keys = np.fromiter(fresh, dtype=np.int64, count=len(fresh))
            dists = self.space.distances_ctx(ctx, keys)
            self._distance_calls += len(keys)
            worst = -results[0][0] if results else math.inf
            for kk, dd in zip(keys.tolist(), dists.tolist(), strict=True):
                if len(results) >= ef and dd >= worst:
                    continue
                heapq.heappush(candidates, (dd, kk))
                if self._acceptable(kk, allow, skip_deleted):
                    heapq.heappush(results, (-dd, kk))
                    if len(results) > ef:
                        heapq.heappop(results)
                    worst = -results[0][0]
        return [(-d, k) for d, k in results]

    def _search_layer_filtered(
        self,
        ctx,
        entry_points: list[tuple[float, int]],
        ef: int,
        allow: Predicate | None,
    ) -> list[tuple[float, int]]:
        """Layer-0 beam search that only ever evaluates nodes passing the filter.

        Based on ACORN-1 (Patel et al., 2024).  A node's passing neighbours are
        used directly.  If fewer than ``M`` of them pass, the walk also looks at the
        neighbours of the neighbours that *failed* (two hops), so a selective filter
        does not strand the search.  Distances are computed for passing nodes only,
        which is where the saving over :meth:`_search_layer` comes from.

        The entry point may fail the filter; it is used for navigation only.
        May return fewer than ``ef`` results (or none) when the allowed set is
        sparse around the entry point; the caller decides how to recover.
        """
        layer = self._links[0]
        verdict: dict[int, bool] = {}

        def ok(n: int) -> bool:
            v = verdict.get(n)
            if v is None:
                v = verdict[n] = self._acceptable(n, allow, True)
            return v

        visited: set[int] = {k for _, k in entry_points}
        expanded: set[int] = set()
        candidates: list[tuple[float, int]] = list(entry_points)
        heapq.heapify(candidates)
        results: list[tuple[float, int]] = []
        for d, k in entry_points:
            if ok(k):
                heapq.heappush(results, (-d, k))
        while len(results) > ef:
            heapq.heappop(results)

        want = self.cfg.m
        budget = self.cfg.m_max0
        while candidates:
            dist, node = heapq.heappop(candidates)
            if len(results) >= ef and dist > -results[0][0]:
                break
            passing: list[int] = []
            failing: list[int] = []
            for n in layer.get(node, ()):
                if n in visited:
                    continue
                visited.add(n)
                (passing if ok(n) else failing).append(n)
            if len(passing) < want:
                for f in failing:
                    if f in expanded:
                        continue
                    expanded.add(f)
                    for n2 in layer.get(f, ()):
                        if n2 not in visited and ok(n2):
                            visited.add(n2)
                            passing.append(n2)
                    if len(passing) >= budget:
                        break
            if not passing:
                continue
            keys = np.fromiter(passing, dtype=np.int64, count=len(passing))
            dists = self.space.distances_ctx(ctx, keys)
            self._distance_calls += len(keys)
            worst = -results[0][0] if results else math.inf
            for kk, dd in zip(keys.tolist(), dists.tolist(), strict=True):
                if len(results) >= ef and dd >= worst:
                    continue
                heapq.heappush(candidates, (dd, kk))
                heapq.heappush(results, (-dd, kk))
                if len(results) > ef:
                    heapq.heappop(results)
                worst = -results[0][0]
        return [(-d, k) for d, k in results]

    def _acceptable(self, key: int, allow: Predicate | None, skip_deleted: bool) -> bool:
        if skip_deleted and key in self._deleted:
            return False
        return not (allow is not None and not allow(key))

    def _select_neighbors(
        self, base: int, candidates: list[tuple[float, int]], m: int
    ) -> list[int]:
        """Algorithm 4: keep a candidate only if it is closer to the base node
        than to any already-selected neighbour.

        This *diversifies* the neighbourhood: instead of ``M`` mutually close
        points on one side of the base node, we keep links pointing in different
        directions, which is what preserves long-range navigability.
        """
        pool = sorted((d, k) for d, k in candidates if k != base)
        selected: list[int] = []
        discarded: list[int] = []
        for dist, cand in pool:
            if len(selected) >= m:
                break
            if not selected or all(d >= dist for d, _ in self._dists_from(cand, selected)):
                selected.append(cand)
            else:
                discarded.append(cand)
        # keepPrunedConnections: top up with the best rejects to hit degree M
        for cand in discarded:
            if len(selected) >= m:
                break
            selected.append(cand)
        return selected

    def search(
        self,
        query: np.ndarray,
        k: int,
        *,
        ef: int | None = None,
        allow: Predicate | None = None,
        filter_mode: str = "traverse",
    ) -> list[tuple[int, float]]:
        if filter_mode not in FILTER_MODES:
            raise ValueError(f"filter_mode must be one of {FILTER_MODES}, got {filter_mode!r}")
        if k <= 0:
            return []
        if self._entry is None:
            return []
        query = np.ascontiguousarray(query, dtype=np.float32)
        ef = max(ef or self.cfg.ef_search, k)
        ctx = self.space.query_context(query)

        ep = self._entry
        ep_dist = float(self.space.distances_ctx(ctx, np.array([ep], dtype=np.int64))[0])
        for lv in range(self._max_level, 0, -1):
            ep, ep_dist = self._greedy_descend(ctx, ep, ep_dist, lv)

        fetch = k * self.rerank_factor if isinstance(self.space, PQSpace) else k
        if filter_mode == "acorn" and allow is not None:
            found = self._search_layer_filtered(ctx, [(ep_dist, ep)], max(ef, fetch), allow)
        else:
            found = self._search_layer(
                ctx, [(ep_dist, ep)], max(ef, fetch), 0, allow=allow, skip_deleted=True
            )
        found.sort()
        found = found[: max(fetch, k)]

        if isinstance(self.space, PQSpace) and found:
            keys = np.array([kk for _, kk in found], dtype=np.int64)
            ranked, exact = rank_canonical(keys, self.space.exact_distances(query, keys), k)
            return list(zip(ranked.tolist(), exact.tolist(), strict=True))
        return [(kk, float(d)) for d, kk in found[:k]]

    # ------------------------------------------------------------------
    def stats(self) -> dict:
        degrees = [len(v) for v in self._links[0].values()] if self._links else []
        return {
            "type": "hnsw",
            "size": self.size,
            "nodes": len(self._levels),
            "deleted": len(self._deleted),
            "levels": self._max_level + 1,
            "avg_degree_l0": (sum(degrees) / len(degrees)) if degrees else 0.0,
            "distance_calls": self._distance_calls,
            "memory_bytes": self.space.memory_bytes(),
            "ef_search": self.cfg.ef_search,
            "m": self.cfg.m,
        }
