"""The links of an HNSW graph as flat arrays: what a graph is saved as and loaded from.

Rows are numbered as they were in the graph that was saved. There is no vector in here, nor anything computed from one
but the shape of the graph. Both graph classes produce the same arrays for the same graph (``dump``) and build the same
graph from them (``load``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: no node, no key; and the parent of the node of the layer-0 tree that has none (as in the kernel)
NONE = 0xFFFFFFFF
ROOT = 0xFFFFFFFE
#: a node on a higher level is not saved: each level is a table as long as the graph
MAX_LEVEL = 63


@dataclass(frozen=True, slots=True)
class SavedGraph:
    #: the row whose node carries each row: itself for a node, ``NONE`` for a row that is not in the graph
    carrier: np.ndarray
    #: the top level of each node, -1 for a row that is not one
    level: np.ndarray
    #: the parent of each node in the layer-0 tree, ``ROOT`` for one, ``NONE`` for a row that is not a node
    parent: np.ndarray
    #: the length of each list: level 0 first, nodes ascending within a level
    degree: np.ndarray
    #: the lists themselves, one after another
    links: np.ndarray
    entry: int

    @property
    def rows(self) -> int:
        return len(self.level)

    def names(self, gone: np.ndarray) -> np.ndarray:
        """The key each node has once the rows of ``gone`` have left and the others are numbered again from 0, in order.

        As when a row is purged, a node whose own row leaves goes to the lowest row that it still carries; ``NONE`` if
        there is no such row, and for a row that is not a node."""
        keys = np.cumsum(~gone) - 1
        stay = np.flatnonzero(~gone)[::-1]
        if np.any(self.carrier[stay] == NONE):
            raise ValueError("saved graph: a row that stays is not in it")
        names = np.full(self.rows, NONE, dtype=np.int64)
        names[self.carrier[stay]] = keys[stay]  # the last assignment wins: the lowest row
        own = stay[self.carrier[stay] == stay]
        names[own] = keys[own]
        return names

    def check(self, m: int, m_max0: int) -> None:
        """Raise ``ValueError`` unless this is a graph the writes of :class:`~annex.index.hnsw.HNSWIndex` could have
        left: every link inside its level, every list within its cap, and one tree over layer 0 whose links are in both
        lists. A walk over such a graph ends, reads no row that is not there and can reach every row."""

        def need(ok: object, what: str) -> None:
            if not ok:
                raise ValueError(f"saved graph: {what}")

        rows, level = self.rows, self.level
        need(0 < rows < ROOT, "no rows, or too many")
        need(len(self.carrier) == rows == len(self.parent), "columns of different lengths")
        need(level.min() >= -1 and level.max() <= MAX_LEVEL, "a level out of range")
        is_node, row = level >= 0, np.arange(rows)
        nodes = np.flatnonzero(is_node)
        need(len(nodes), "no nodes")
        carried = self.carrier != NONE
        need(self.carrier[carried].max() < rows, "a row carried by no row")
        need(np.all((self.carrier == row) == is_node), "a node that does not carry itself")
        need(np.all(is_node[self.carrier[carried]]), "a row carried by a row that is no node")
        need(0 <= self.entry < rows and level[self.entry] == level.max(), "a wrong entry point")

        # one entry per list, then one per link
        owners = [np.flatnonzero(level >= lv) for lv in range(int(level.max()) + 1)]
        own = np.concatenate(owners)
        at = np.repeat(np.arange(len(owners)), [len(o) for o in owners])
        need(len(self.degree) == len(own), "a wrong number of lists")
        need(np.all(self.degree <= np.where(at == 0, m_max0 + m + 1, m)), "a list over its cap")
        need(int(self.degree.sum()) == len(self.links), "a wrong number of links")
        src, lv, dst = np.repeat(own, self.degree), np.repeat(at, self.degree), self.links
        need(not len(dst) or dst.max() < rows, "a link to no row")
        need(np.all(level[dst] >= lv), "a link that leaves its level")
        need(np.all(src != dst), "a node linked to itself")
        pairs = src.astype(np.uint64) * np.uint64(rows) + dst
        for one in range(len(owners)):
            on_level = np.sort(pairs[lv == one])
            need(np.all(on_level[1:] != on_level[:-1]), "a link twice")
            if one == 0:
                bottom = on_level

        need(np.all((self.parent == NONE) == ~is_node), "a node outside the tree")
        root = nodes[self.parent[nodes] == ROOT]
        need(len(root) == 1, "not one root")
        kids = nodes[self.parent[nodes] != ROOT]
        up = self.parent[kids].astype(np.int64)
        need(not len(up) or up.max() < rows, "a parent that is no row")
        need(np.all(is_node[up]), "a parent that is no node")
        need(np.bincount(up, minlength=1).max() <= m, "a node with too many children")
        for a, b in ((kids, up), (up, kids)):
            want = a.astype(np.uint64) * np.uint64(rows) + b.astype(np.uint64)
            found = np.minimum(np.searchsorted(bottom, want), max(len(bottom) - 1, 0))
            need(not len(want) or np.all(bottom[found] == want), "a tree link not in both lists")
        # follow every way up at once, twice as far each time
        hop = row.copy()
        hop[kids] = up
        for _ in range(rows.bit_length()):
            hop = hop[hop]
        need(np.all(hop[nodes] == root[0]), "a circle in the tree")
