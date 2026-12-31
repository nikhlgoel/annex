"""Hierarchical Navigable Small World graph - implemented from scratch.

This is a faithful implementation of Malkov & Yashunin (2016), including the
parts most toy implementations skip:

* exponentially decaying **layer assignment** (``floor(-ln(U) * mL)``), which
  gives the skip-list-like logarithmic search;
* the **neighbour selection heuristic** (Algorithm 4) rather than plain
  top-``M`` selection - this is what keeps the graph navigable in clustered
  data instead of collapsing into disconnected hubs;
* **bidirectional link pruning** with ``M_max0 = 2M`` on the base layer;
* a **spanning tree inside the base layer** that pruning never cuts, so every node can be reached from every other one
  (pruning alone gives no such promise: a node whose neighbours all prefer others loses its last inbound link);
* **one node per distinct vector**: rows that hold the same bytes share a node, so copies cannot fill each other's
  lists and trap a walk among themselves;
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
from bisect import insort
from collections.abc import Container, Iterator
from itertools import islice

import numpy as np

from ..config import HNSWConfig
from ..errors import IndexError_
from ..kernel import rank_canonical
from ..types import Metric
from .base import Predicate, VectorIndex
from .saved import MAX_LEVEL, NONE, SavedGraph
from .saved import ROOT as SAVED_ROOT
from .space import ExactSpace, PQSpace, VectorSpace

FILTER_MODES = ("traverse", "acorn")

#: a bulk build commits batches of at most ``1 / BATCH_SHARE`` of the nodes already in the graph and ``BATCH_MAX`` points
#: (the same numbers as ``BatchPlan::default()`` in the kernel; the differential tests fail if they ever differ)
BATCH_SHARE = 8
BATCH_MAX = 512

#: the parent of the one node of the layer-0 tree that has none (keys are not negative)
ROOT = -1


class _Shared:
    """The rows of one node that carries more than one: ``rows`` ascending, ``node`` the one the graph knows it by."""

    __slots__ = ("node", "rows")

    def __init__(self, node: int, rows: list[int]) -> None:
        self.node = node
        self.rows = rows


class HNSWIndex(VectorIndex):
    """Graph-based ANN index over an arbitrary :class:`VectorSpace`.

    **Every node is reachable.** ``_parent`` makes the nodes of layer 0 one rooted tree: a node and its parent are each in
    the other's layer-0 list, and no re-selection drops such a link (one the heuristic did not choose is kept on top of
    the cap). An insert adds a leaf; :meth:`_uproot` hangs the children of a node that leaves on the part that stays. A
    node has at most ``M`` children, so a layer-0 list holds at most ``M_max0 + M + 1`` links. Layer 0 is therefore
    strongly connected, and a ``"traverse"`` search, which drops nothing until it holds ``ef`` results, returns fewer
    than ``k`` rows only when fewer than ``k`` are acceptable.

    **A node is a distinct vector, not a row.** A row whose bytes a node already holds is a *copy*: it is carried by that
    node (:meth:`node_of`), has no links of its own, and is returned beside the node's own row. When a row that gives a
    node its key is purged, the lowest copy takes the node over, links and all.
    """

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
        self._parent: dict[int, int] = {}  # the layer-0 tree: a node's parent, or ROOT
        self._shared: dict[int, _Shared] = {}  # node -> its rows, where it carries more than one
        self._carrier: dict[int, _Shared] = {}  # copy -> the same object
        self._print: dict[int, int] = {}  # node -> hash of its row, taken when the row was written
        self._by_print: dict[int, list[int]] = {}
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
        return len(self._levels) + len(self._carrier) - len(self._deleted)

    @property
    def entry_point(self) -> int | None:
        return self._entry

    @property
    def max_level(self) -> int:
        return self._max_level

    def node_of(self, key: int) -> int:
        """The node that carries row ``key``: ``key`` itself, unless the row is a copy (``KeyError`` if there is none)."""
        shared = self._carrier.get(key)
        if shared is not None:
            return shared.node
        if key not in self._levels:
            raise KeyError(key)
        return key

    def parent_of(self, key: int) -> int | None:
        """The parent, in the layer-0 tree, of the node that carries ``key``; ``None`` for the root."""
        parent = self._parent[self.node_of(key)]
        return None if parent == ROOT else parent

    def levels_of(self, key: int) -> int:
        """The top level of the node that carries ``key``."""
        return self._levels[self.node_of(key)]

    def neighbors(self, key: int, level: int = 0) -> list[int]:
        """The links, on ``level``, of the node that carries ``key`` (nodes, never copies)."""
        if level >= len(self._links):
            return []
        shared = self._carrier.get(key)
        return list(self._links[level].get(key if shared is None else shared.node, ()))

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
        self._detach(key)
        self.space.set(key, vector)
        self._deleted.discard(key)
        self._place(key, vector, self._random_level())

    def relink(self, key: int) -> None:
        """Insert ``key``'s node again from the vector already stored, detaching it first if the graph holds it.

        The vector store is never written: a quantised space need not re-encode a decoded vector to the same code, and
        a purge would wipe the row the exact scan reads."""
        self._detach(key)
        vector = np.array(self.space.get(key), dtype=np.float32)
        self._place(key, vector, self._random_level())

    def _place(self, key: int, vector: np.ndarray, level: int) -> None:
        """Give row ``key`` (already in the store) the node that holds its bytes, or a node of its own at ``level``."""
        node = self._claim(key)
        if node == key:
            self._insert(key, vector, level)
        else:
            self._share(key, node)

    # -- rows with the same bytes ---------------------------------------
    def _claim(self, key: int, batch: Container[int] = ()) -> int:
        """The node, in the graph or about to be (``batch``), whose row has the bytes of row ``key``; if there is none,
        ``key``, which is registered as that node.

        The hash only finds the candidates, the bytes decide, so the answer does not depend on the hash. A registered key
        that is neither (its insert failed) holds nothing."""
        row = np.asarray(self.space.get(key)).tobytes()
        mark = hash(row)
        peers = self._by_print.setdefault(mark, [])
        for node in peers:
            if (node in self._levels or node in batch) and np.asarray(
                self.space.get(node)
            ).tobytes() == row:
                return node
        if key not in peers:
            peers.append(key)
        self._print[key] = mark
        return key

    def _share(self, key: int, node: int) -> None:
        """Let ``node`` carry row ``key``. A reader without a lock may be walking the rows: append, or replace the list."""
        shared = self._shared.get(node)
        if shared is None:
            shared = self._shared[node] = _Shared(node, sorted((node, key)))
        elif key > shared.rows[-1]:
            shared.rows.append(key)
        else:
            rows = list(shared.rows)
            insort(rows, key)
            shared.rows = rows
        self._carrier[key] = shared

    def _unclaim(self, node: int) -> None:
        """Forget the hash of a node's row (it is derived from the row, so erasing the row erases it)."""
        mark = self._print.pop(node, None)
        if mark is not None:
            peers = [n for n in self._by_print[mark] if n != node]
            if peers:
                self._by_print[mark] = peers
            else:
                del self._by_print[mark]

    def _hand_over(self, node: int, shared: _Shared) -> None:
        """The row that gives ``node`` its key leaves, and copies of it stay: the lowest one takes the node over.

        The vector is the same, so every link and every distance stays right; only the name changes, everywhere."""
        shared.rows = [r for r in shared.rows if r != node]
        heir = shared.rows[0]
        del self._carrier[heir], self._shared[node]
        shared.node = heir
        if len(shared.rows) > 1:
            self._shared[heir] = shared
        mark = self._print[heir] = self._print.pop(node)
        self._by_print[mark] = [heir if n == node else n for n in self._by_print[mark]]
        top = self._levels.pop(node)
        self._levels[heir] = top
        for layer in self._links[: top + 1]:
            layer[heir] = layer.pop(node)
            for n, links in layer.items():
                if node in links:
                    layer[n] = [heir if x == node else x for x in links]
        self._parent[heir] = self._parent.pop(node)
        for n in self._links[0][heir]:
            if self._parent[n] == node:
                self._parent[n] = heir
        if self._entry == node:
            self._entry = heir

    # -- the layer-0 tree -----------------------------------------------
    def _children(self, node: int, given: dict[int, list[int]]) -> list[int]:
        """The children of ``node``: those in its list, then those in ``given`` (assigned, not in the lists yet)."""
        kids = [n for n in self._links[0].get(node, ()) if self._parent.get(n) == node]
        return kids + [n for n in given.get(node, ()) if n not in kids]

    def _room(self, near: list[int], given: dict[int, list[int]], key: int) -> int:
        """A parent for ``key``: the first of ``near`` with room for a child, else a node with room below ``near[0]``.

        A leaf has room, so the way down ends. The digits of ``key`` choose the branches, which spreads the children of a
        crowded neighbourhood over its tree without a search."""
        for node in near:
            if len(self._children(node, given)) < self.cfg.m:
                return node
        node, turn = near[0], key
        while len(kids := self._children(node, given)) >= self.cfg.m:
            turn, branch = divmod(turn, len(kids))
            node = kids[branch]
        return node

    def _reselect(self, node: int, links: list[int], cap: int, level: int) -> list[int]:
        """Choose ``node``'s list again from ``links``. On layer 0 the tree's links stay: those the heuristic did not choose
        are kept on top of the cap, so they never cost the list a link it did choose."""
        chosen = self._select_neighbors(node, self._dists_from(node, links), cap)
        if level == 0:
            mine = self._parent.get(node)
            chosen += [
                n for n in links if (n == mine or self._parent.get(n) == node) and n not in chosen
            ]
        return chosen

    def _uproot(self, key: int) -> list[tuple[int, int]]:
        """Take ``key`` out of the tree and hang its children on what stays. Returns the new ``(parent, child)`` links; they
        are not in the lists yet.

        Each child brings its own subtree, and is hung on the part that is already whole, so the parts become one tree."""
        above = self._parent.get(key)
        kids = self._children(key, {})
        self._parent.pop(key, None)
        if above == ROOT and kids:
            above = kids.pop(0)
            self._parent[above] = ROOT
        links: list[tuple[int, int]] = []
        if above is None or above == ROOT:
            return links
        whole = [above]
        given: dict[int, list[int]] = {}
        for kid in kids:
            near = [n for _, n in sorted(self._dists_from(kid, whole))]
            parent = self._room(near, given, kid)
            self._parent[kid] = parent
            given.setdefault(parent, []).append(kid)
            links.append((parent, kid))
            whole.append(kid)
        return links

    def _join(self, a: int, b: int) -> None:
        """Put a tree link in both lists, where it is not there already."""
        layer = self._links[0]
        for x, y in ((a, b), (b, a)):
            if y not in layer[x]:
                layer[x] = [*layer[x], y]

    # -- nodes ----------------------------------------------------------
    def _insert(self, key: int, vector: np.ndarray, level: int) -> None:
        self._levels[key] = level
        self._ensure_levels(level)
        for lv in range(level + 1):
            self._links[lv].setdefault(key, [])

        if self._entry is None:
            self._entry = key
            self._max_level = level
            self._parent[key] = ROOT
            return

        ctx = self.space.insert_context(vector)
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
            if lv == 0:
                parent = self._room(selected, {}, key)
                if parent not in selected:
                    selected.append(parent)
                self._parent[key] = parent  # before the links back: they must not be pruned again
            self._links[lv][key] = list(selected)
            for nb in selected:
                nb_links = self._links[lv].setdefault(nb, [])
                if key not in nb_links:
                    nb_links.append(key)
                if len(nb_links) > m_at(lv):
                    self._links[lv][nb] = self._reselect(nb, nb_links, m_at(lv), lv)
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
        point is :meth:`add`. The keys must be new and distinct. A batch is counted in nodes: a row that is a copy (of a
        node, or of an earlier point) is met on the way and joins its node when the batch is in.
        """
        keys = [int(k) for k in keys]
        n = len(keys)
        if not isinstance(self.space, ExactSpace):
            for key, vector in zip(keys, vectors, strict=True):
                self.add(key, vector)
            return
        matrix = np.ascontiguousarray(vectors, dtype=np.float32).reshape(n, -1)
        if len(set(keys)) != n or any(k in self._levels or k in self._carrier for k in keys):
            raise IndexError_("add_many takes keys that are new and distinct")
        levels = [self._random_level() for _ in keys]
        for key, vector in zip(keys, matrix, strict=True):
            self.space.set(key, vector)
            self._deleted.discard(key)
        i = 0
        while i < n:
            size = 1
            if self._entry is not None:
                size = max(1, min(len(self._levels) // max(share, 1), max(max_batch, 1)))
            own: list[int] = []
            batch: set[int] = set()
            copies: list[tuple[int, int]] = []
            while i < n and len(own) < size:
                node = self._claim(keys[i], batch)
                if node == keys[i]:
                    own.append(i)
                    batch.add(node)
                else:
                    copies.append((keys[i], node))
                i += 1
            if len(own) == 1:
                self._insert(keys[own[0]], matrix[own[0]], levels[own[0]])
            elif own:
                self._commit_batch([keys[j] for j in own], matrix[own], [levels[j] for j in own])
            for key, node in copies:
                self._share(key, node)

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
        ctx = self.space.insert_context(matrix[i])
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
        # a parent for each, in key order: an older node or an earlier point, which is in the tree already
        given: dict[int, list[int]] = {}
        for key, plan in zip(keys, plans, strict=True):
            parent = self._room(plan[0], given, key)
            if parent not in plan[0]:
                plan[0].append(parent)
            self._parent[key] = parent
            given.setdefault(parent, []).append(key)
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
                    chosen = self._reselect(target, chosen, cap, lv)
                lists[target] = chosen
            for target, chosen in lists.items():
                self._links[lv][target] = chosen
        for key, level in zip(keys, levels, strict=True):
            if level > self._max_level:
                self._max_level = level
                self._entry = key

    def _detach(self, key: int) -> None:
        """Take row ``key`` out of the graph, if it is there (a purge, and an overwrite). A copy leaves its node, a node with
        copies goes to one of them, and a node of its own is unlinked and every node that linked to it reconnected.

        Links are not symmetric, so every adjacency list on the node's levels is checked (O(n M)). Each node that lost
        the link is re-linked from its remaining neighbours plus the detached node's neighbours, with the same diversity
        heuristic as insertion. Dropping only the links back from the node's own neighbours, as an overwrite once did,
        leaves links to it from the nodes it did not choose; when the key comes back on a lower level those point at
        levels it no longer has, and a later search or batch walks into a node that is not there. The engine never
        overwrites a key (every version gets a new one), so the cost is the cost of erasure.

        The key's own row is never read: it may hold the next vector already.
        """
        shared = self._carrier.pop(key, None)
        if shared is not None:
            shared.rows = [r for r in shared.rows if r != key]
            if len(shared.rows) == 1:
                self._shared.pop(shared.node, None)
            return
        if key not in self._levels:
            self._unclaim(key)  # left by an insert that failed
            return
        if key in self._shared:
            self._hand_over(key, self._shared[key])
            return
        self._unclaim(key)
        bonds = self._uproot(key)
        top = self._levels[key]
        for lv in range(min(top, len(self._links) - 1) + 1):
            layer = self._links[lv]
            via = [n for n in layer.pop(key, []) if n != key]
            limit = self.cfg.m_max0 if lv == 0 else self.cfg.m
            for node, links in layer.items():
                if key not in links:
                    continue
                pool = {c for c in (*links, *via) if c != key and c != node and c in layer}
                layer[node] = self._reselect(node, sorted(pool), limit, lv)
        for parent, kid in bonds:
            self._join(parent, kid)
        del self._levels[key]
        if self._entry == key:
            self._reelect()

    def _reelect(self) -> None:
        """The entry point is the first-inserted node of the highest level."""
        self._entry, self._max_level = None, -1
        for cand, lvl in self._levels.items():
            if self._entry is None or lvl > self._max_level:
                self._entry, self._max_level = cand, lvl

    def mend(self) -> bool:
        """Make the graph whole again after a write that did not finish (an exception, an interrupt); ``True`` if there was
        anything to do. Nothing is changed in a graph whose writes all finished.

        Lists lose the keys that have no node on their level. A shared node that is gone lets go of its copies (they are
        then missing, and :meth:`relink` puts them back), and one that stays lists exactly the copies that name it. The
        entry point is elected again if it is not the right one, and the parts the tree fell into are joined. Rows that
        have no node are not looked for: only the caller knows them."""
        changed = False
        for lv, layer in enumerate(self._links):
            for key in [k for k in layer if self._levels.get(k, -1) < lv]:
                del layer[key]
                changed = True
            for key, links in layer.items():
                kept = [n for n in links if n in layer]
                if len(kept) != len(links):
                    layer[key] = kept
                    changed = True
        for key, level in self._levels.items():
            for lv in range(level + 1):
                changed |= key not in self._links[lv]
                self._links[lv].setdefault(key, [])
        for node, shared in list(self._shared.items()):
            if node not in self._levels or shared.node != node:
                del self._shared[node]
                changed = True
        for key, shared in list(self._carrier.items()):
            if self._shared.get(shared.node) is not shared or key in self._levels:
                del self._carrier[key]
                changed = True
        copies: dict[int, list[int]] = {}
        for key, shared in self._carrier.items():
            copies.setdefault(shared.node, []).append(key)
        for node, shared in list(self._shared.items()):
            rows = sorted((node, *copies.get(node, ())))
            if shared.rows != rows:
                shared.rows = rows
                changed = True
            if len(rows) == 1:
                del self._shared[node]
                changed = True
        self._print = {n: mark for n, mark in self._print.items() if n in self._levels}
        by_print: dict[int, list[int]] = {}
        for node, mark in self._print.items():
            by_print.setdefault(mark, []).append(node)
        if {m: set(ns) for m, ns in by_print.items()} != {
            m: set(ns) for m, ns in self._by_print.items()
        }:
            self._by_print = by_print
            changed = True
        top = max(self._levels.values(), default=-1)
        entry = self._entry
        if self._max_level != top or (-1 if entry is None else self._levels.get(entry, -1)) != top:
            self._reelect()
            changed = True
        changed |= self._mend_tree()
        for node in [n for n in self._levels if n not in self._print]:
            changed = True
            peer = self._claim(node)
            if peer != node:  # the row had been given a node while its own was not known
                self._detach(node)
                self._share(node, peer)
        for lv, layer in enumerate(self._links):
            cap = self.cfg.m_max0 if lv == 0 else self.cfg.m
            for node, links in layer.items():
                tree = 0
                if lv == 0:
                    tree = len(self._children(node, {})) + (self._parent[node] != ROOT)
                if len(links) > cap + tree:  # what was a link of the tree before it was cut
                    layer[node] = self._reselect(node, links, cap, lv)
                    changed = True
        return changed

    def _mend_tree(self) -> bool:
        """Cut the tree where a link is not in both lists, then join the parts to the part of the entry point."""
        if self._entry is None:
            changed = bool(self._parent)
            self._parent.clear()
            return changed
        layer, old = self._links[0], dict(self._parent)
        self._parent = {}
        for key, links in layer.items():
            up = old.get(key, ROOT)
            linked = up in layer and up in links and key in layer[up]
            self._parent[key] = up if linked else ROOT
        # node -> the root of its part; ROOT while its way up is being walked
        part: dict[int, int] = {}
        for key in layer:
            path, node = [], key
            while node != ROOT and node not in part:
                part[node] = ROOT
                path.append(node)
                node = self._parent[node]
            if not path:
                continue
            root = path[-1] if node == ROOT else part[node]
            if root == ROOT:  # the way up came back to itself: cut the circle where it closed
                root = path[-1]
                self._parent[root] = ROOT
            for n in path:
                part[n] = root
        whole = {part[self._entry]}
        for root in [n for n in layer if self._parent[n] == ROOT and n not in whole]:
            near = [n for n in layer[root] if part[n] in whole] or [self._entry]
            parent = self._room(near, {}, root)
            self._join(parent, root)
            self._parent[root] = parent
            whole.add(root)
        return self._parent != old

    def remove(self, key: int) -> None:
        if key not in self._levels and key not in self._carrier:
            raise IndexError_(f"unknown key {key}")
        self._deleted.add(key)

    def purge(self, key: int) -> None:
        """Remove ``key`` from the graph, reconnect what pointed at it (see :meth:`_detach`), and wipe its vector."""
        if key not in self._levels and key not in self._carrier:
            raise IndexError_(f"unknown key {key}")
        self._detach(key)
        self._deleted.discard(key)
        self.space.wipe(key)

    # ------------------------------------------------------------------
    # saving and loading
    # ------------------------------------------------------------------
    def dump(self) -> SavedGraph:
        """The graph as flat arrays (see :class:`SavedGraph`), one row for each key up to the highest one written."""
        if self._entry is None or self._max_level > MAX_LEVEL:
            raise IndexError_("this graph has no saved form")
        rows = self.space.count
        carrier = np.full(rows, NONE, dtype=np.uint32)
        level = np.full(rows, -1, dtype=np.int32)
        parent = np.full(rows, NONE, dtype=np.uint32)
        for key, top in self._levels.items():
            carrier[key], level[key] = key, top
            parent[key] = SAVED_ROOT if self._parent[key] == ROOT else self._parent[key]
        for key, shared in self._carrier.items():
            carrier[key] = shared.node
        lists = [
            layer[key] for layer in self._links[: self._max_level + 1] for key in sorted(layer)
        ]
        return SavedGraph(
            carrier,
            level,
            parent,
            np.array([len(links) for links in lists], dtype=np.uint32),
            np.array([n for links in lists for n in links], dtype=np.uint32),
            self._entry,
        )

    def load(
        self, saved: SavedGraph, gone: np.ndarray, vectors: np.ndarray, *, threads: int = 0
    ) -> None:
        """Fill this empty index with a saved graph, without the rows of ``gone``. The rows that stay take the keys 0, 1,
        2, ... in order; ``vectors`` holds theirs. ``ValueError`` if ``saved`` is not a graph of these vectors, and the
        index is then of no use. (``threads`` is for the native graph.)

        The nodes that leave have no vector any more, so they leave all at once: a list that named one is chosen again
        from what is left of it and of the lists of those that left, as :meth:`_detach` does for one node, and the
        parts the tree falls into are joined. With nothing gone, the graph is the saved one, list for list."""
        if self._levels or not isinstance(self.space, ExactSpace):
            raise IndexError_("a saved graph is loaded into an empty index with exact vectors")
        saved.check(self.cfg.m, self.cfg.m_max0)
        name = saved.names(gone).tolist()
        self.space.set_many(np.arange(len(vectors)), vectors)

        top = saved.level.tolist()
        rest = iter(np.split(saved.links, np.cumsum(saved.degree)[:-1]))
        before = [
            {row: next(rest).tolist() for row in np.flatnonzero(saved.level >= lv).tolist()}
            for lv in range(max(top) + 1)
        ]
        nodes = sorted((name[row], row) for row in before[0] if name[row] != NONE)
        for key, row in nodes:
            up = int(saved.parent[row])
            self._levels[key] = top[row]
            self._parent[key] = ROOT if up == SAVED_ROOT or name[up] == NONE else name[up]
        hurt: list[tuple[int, int, list[int]]] = []
        for lv, lists in enumerate(before[: max(self._levels.values()) + 1]):
            self._ensure_levels(lv)
            for key, row in nodes:
                if top[row] < lv:
                    continue
                kept = [name[n] for n in lists[row] if name[n] != NONE]
                self._links[lv][key] = kept
                if len(kept) < len(lists[row]):
                    via = (name[x] for n in lists[row] if name[n] == NONE for x in lists[n])
                    hurt.append((lv, key, sorted({*kept, *via} - {key, NONE})))
        for lv, key, pool in hurt:
            cap = self.cfg.m_max0 if lv == 0 else self.cfg.m
            self._links[lv][key] = self._reselect(key, pool, cap, lv)

        for key, _ in nodes:
            if self._claim(key) != key:
                raise ValueError("saved graph: two nodes hold the same vector")
        for key, row in enumerate(np.flatnonzero(~gone).tolist()):
            node = name[saved.carrier[row]]
            if node != key:
                if self.space.get(key).tobytes() != self.space.get(node).tobytes():
                    raise ValueError("saved graph: a copy whose vector is not its node's")
                self._share(key, node)
        if name[saved.entry] == NONE:
            self._reelect()
        else:
            self._entry = name[saved.entry]
            self._max_level = self._levels[self._entry]
        self._mend_tree()
        for _ in range(saved.rows):  # later rows go on drawing levels where the saved ones ended
            self._random_level()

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
        everything = allow is None and not skip_deleted  # as in construction: nothing to ask a node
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
                if everything or self._acceptable(kk, allow, skip_deleted):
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

    def _acceptable(self, node: int, allow: Predicate | None, skip_deleted: bool) -> bool:
        """Whether ``node`` carries a row that may be returned."""
        shared = self._shared.get(node)
        if shared is None:
            return self._row_acceptable(node, allow, skip_deleted)
        return any(self._row_acceptable(row, allow, skip_deleted) for row in shared.rows)

    def _row_acceptable(self, key: int, allow: Predicate | None, skip_deleted: bool) -> bool:
        if skip_deleted and key in self._deleted:
            return False
        return not (allow is not None and not allow(key))

    def _rows_of(self, node: int, allow: Predicate | None) -> Iterator[int]:
        """The rows of ``node`` that may be returned, ascending."""
        shared = self._shared.get(node)
        rows = [node] if shared is None else shared.rows
        return (row for row in rows if self._row_acceptable(row, allow, True))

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
        if isinstance(self.space, PQSpace):
            selected, discarded = self._diversify_quantised(self.space, pool, m)
        else:
            selected, discarded = self._diversify(pool, m)
        # keepPrunedConnections: top up with the best rejects to hit degree M
        for cand in discarded:
            if len(selected) >= m:
                break
            selected.append(cand)
        return selected

    def _diversify(self, pool: list[tuple[float, int]], m: int) -> tuple[list[int], list[int]]:
        """The ``(selected, discarded)`` of :meth:`_select_neighbors`, a block of candidates to a call."""
        selected: list[int] = []
        discarded: list[int] = []
        size = self.space.pairs_block
        for lo in range(0, len(pool), size):
            if len(selected) >= m:
                break
            block = pool[lo : lo + size]
            first = len(selected)
            # one call for the block: its candidates against the selected, then against the earlier ones of the block,
            # chosen or not, because which of them are chosen is only known afterwards
            others = selected + [k for _, k in block[:-1]]
            # apart[i][j]: candidate i is no nearer to others[j] than to the base
            apart: list[list[bool]] = [[]] * len(block)
            if others:
                keys = [k for _, k in block]
                apart = self.space.pairs_at_least(keys, others, [d for d, _ in block]).tolist()
            chosen = list(range(first))  # the places in ``others`` that are selected
            for i, (_, cand) in enumerate(block):
                if len(selected) >= m:
                    break
                # counted as the native build counts: what the algorithm asks for, not what the block computed
                self._distance_calls += len(chosen)
                if all(map(apart[i].__getitem__, chosen)):
                    selected.append(cand)
                    chosen.append(first + i)
                else:
                    discarded.append(cand)
        return selected, discarded

    def _diversify_quantised(
        self, space: PQSpace, pool: list[tuple[float, int]], m: int
    ) -> tuple[list[int], list[int]]:
        """The ``(selected, discarded)`` of :meth:`_select_neighbors`, its test turned round: each neighbour chosen is
        measured once against all later candidates (at most ``m`` batches), not each candidate against those chosen
        (one Python call per candidate, the largest cost of a quantised build after scoring codes)."""
        keys = np.array([k for _, k in pool], dtype=np.int64)
        dists = np.array([d for d, _ in pool], dtype=np.float64)
        clear = np.ones(len(pool), dtype=bool)  # no chosen neighbour is closer than the base is
        selected: list[int] = []
        discarded: list[int] = []
        for i, (_, cand) in enumerate(pool):
            if len(selected) >= m:
                break
            # counted as the plain walk counts: what the algorithm asks for, not what the batch computed
            self._distance_calls += len(selected)
            if not clear[i]:
                discarded.append(cand)
                continue
            selected.append(cand)
            rest = keys[i + 1 :]
            if rest.size and len(selected) < m:
                clear[i + 1 :] &= space.distances_to(rest, cand) >= dists[i + 1 :]
        return selected, discarded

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
        # The beam holds nodes: ``ef`` counts distinct vectors, so copies of one cannot push the others out of it. Their
        # rows are listed here, at most ``k`` for each node.
        found.sort()
        if isinstance(self.space, PQSpace):
            rows = [
                row
                for _, node in found[: max(fetch, k)]
                for row in islice(self._rows_of(node, allow), k)
            ]
            if not rows:
                return []
            keys = np.array(rows, dtype=np.int64)
            ranked, exact = rank_canonical(keys, self.space.exact_distances(query, keys), k)
            return list(zip(ranked.tolist(), exact.tolist(), strict=True))
        near: list[tuple[float, int]] = []
        for d, node in found:
            if len(near) >= k and d > near[k - 1][0]:
                break
            near += [(float(d), row) for row in islice(self._rows_of(node, allow), k)]
        near.sort()
        return [(row, d) for d, row in near[:k]]

    # ------------------------------------------------------------------
    def stats(self) -> dict:
        degrees = [len(v) for v in self._links[0].values()] if self._links else []
        return {
            "type": "hnsw",
            "size": self.size,
            "nodes": len(self._levels),
            "copies": len(self._carrier),
            "deleted": len(self._deleted),
            "levels": self._max_level + 1,
            "avg_degree_l0": (sum(degrees) / len(degrees)) if degrees else 0.0,
            "distance_calls": self._distance_calls,
            "memory_bytes": self.space.memory_bytes(),
            "ef_search": self.cfg.ef_search,
            "m": self.cfg.m,
        }
