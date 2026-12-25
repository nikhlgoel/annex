# Algorithms

## 1. HNSW

Hierarchical Navigable Small World graphs (Malkov & Yashunin, 2016) give
`O(log N)` expected search by stacking navigable small-world graphs into a
skip-list-like hierarchy.

**Level assignment.** A node's top level is drawn as

$$\ell = \lfloor -\ln(U) \cdot m_L \rfloor, \qquad m_L = \frac{1}{\ln M}$$

so level occupancy decays geometrically and the top layer holds `O(1)` nodes.

**Search.** Greedy descent with beam width 1 from the entry point down to layer 1,
then a beam search of width `ef` on layer 0. Increasing `ef` monotonically trades
latency for recall; it is *the* tuning dial.

**Neighbour selection (Algorithm 4).** Keeping the `M` closest candidates is the
naive choice and it fails on clustered data: every link points into the same
dense blob and the graph loses long-range navigability. Instead a candidate `c`
at distance `d(q,c)` is kept only if

$$d(q, c) < \min_{s \in \text{selected}} d(c, s)$$

i.e. `c` is closer to the new node than to anything already selected. This
*diversifies* the neighbourhood. Rejected candidates are used to top the degree
back up to `M` (`keepPrunedConnections`).

**Pruning.** Layer 0 allows `M_max0 = 2M` links, upper layers `M`. When a
neighbour exceeds its budget its list is re-selected with the same heuristic.

**Reachability.** Pruning alone can take away a node's last inbound link, and no
search finds the node again. So layer 0 also holds a spanning tree: each node has
a parent with room for it (at most `M` children), the link between the two is in
both lists, and re-selection keeps such links on top of the budget. An insert
adds a leaf; a purge hangs the children of the node on what stays. Every node can
therefore be reached from every other one, and a search returns fewer than `k`
rows only when fewer than `k` pass its filter (the two-hop `acorn` walk, which
only steps on passing nodes, is the exception). Reachable is not the same as
found: at a small `ef` the search is still approximate.

**Equal vectors.** Rows whose vectors are the same bit for bit share one node, so
copies cannot fill each other's lists and trap a search among themselves. `ef`
counts nodes; the rows of a node are listed at the end, each one checked against
the filter, in key order. When the row that names a node is purged, its lowest
copy takes the node over.

**Deletes.** Tombstoned: the node stays in the graph (so connectivity is
preserved) but is excluded from the result heap. `rebuild_index()` compacts.

**Filtering.** The predicate is applied when a node would enter the result heap,
*not* when it is traversed. Filtering traversal would disconnect the graph and
collapse recall.

**Complexity.** `O(log N)` hops, `O(M)` distance computations per hop; every
expansion is evaluated as one vectorised NumPy call.

## 2. Product quantisation

Split `x ∈ R^d` into `m` sub-vectors and quantise each with its own
`K = 2^bits` k-means codebook. Storage drops from `4d` bytes to `m` bytes
(32× at `d=128, m=8`).

Both distance families decompose additively:

$$\|q-x\|^2 = \sum_s \|q_s - x_s\|^2, \qquad \langle q,x\rangle = \sum_s \langle q_s, x_s\rangle$$

**ADC (asymmetric).** Build an `(m, K)` table of query-to-centroid partial
distances once per query; scoring a candidate is then `m` lookups and `m-1` adds
instead of `d` multiply-adds.

**SDC (symmetric).** An `(m, K, K)` centroid-to-centroid table lets two *codes*
be compared directly — used during graph construction when originals are absent.

**Reranking.** The graph returns `k × rerank_factor` candidates using approximate
distances; those are re-scored exactly, which recovers most of the recall PQ
costs.

**Codebooks.** k-means++ seeding, Lloyd iterations, empty clusters re-seeded on
the worst-represented point so no code word is wasted.

## 3. BM25

$$\text{score}(d,q) = \sum_{t \in q} \text{idf}(t)\cdot\frac{f_{t,d}\,(k_1+1)}{f_{t,d} + k_1\left(1-b+b\frac{|d|}{\text{avgdl}}\right)}$$

$$\text{idf}(t) = \ln\!\left(1 + \frac{N - df_t + 0.5}{df_t + 0.5}\right)$$

`k1 = 1.2` controls term-frequency saturation; `b = 0.75` controls length
normalisation. The index is incremental: postings carry document keys, so deletes
and re-indexing are `O(terms in document)` rather than a full rebuild.

## 4. Hybrid fusion

Cosine similarity ∈ `[-1, 1]` and BM25 ∈ `[0, ∞)` are not comparable, and BM25's
scale shifts with corpus statistics. Annex therefore fuses **ranks**:

$$\text{RRF}(d) = \sum_r \frac{w_r}{K + \text{rank}_r(d)}, \qquad K = 60$$

RRF needs no calibration, degrades gracefully when one retriever returns nothing,
and empirically beats tuned linear interpolation on heterogeneous retrievers.
`weighted_fusion()` is available when scores *are* calibrated.

## 5. The query planner

Cost is measured in distance-computation equivalents (the unit was one Python-level
graph step, about 0.9 microseconds, when the constants were first fitted; the graph
constants were refitted for the native graph, see RESULTS R30).

```
tested      = payload-index candidates, else every version
scan_cost   = tested × predicate_cost + survivors / scan_speedup
base        = graph_factor × ef × log2(live)
traverse    = min(0.65 × base / selectivity, whole graph) × walk
acorn       = base × (2.7 + 3.9 × log10(0.5 / selectivity)) × walk     # only if selectivity ≥ 0.02
walk        = (1 + predicate_cost) / (1 + reference_predicate_cost)
```

It picks the exact scan when the index is `flat`, when `live` is below the
small-collection threshold, or when `scan_cost ≤ 1.5 × best graph cost` (an exact
answer is worth some extra work), and otherwise the cheaper of the two graph walks.
The constants are public attributes, fitted from measurements on one machine; re-fit them on your
own hardware.

**Selectivity is measured.** If the payload index covers every clause it is the
exact candidate count. Otherwise it is the pass rate over a sample (a reservoir
kept current at O(1) per write, or all documents when there are fewer than 256),
with a half-count floor so a miss is not priced as free. The compiler's old fixed
prior (10× per equality clause) said 0.1 for filters whose true selectivity was
0.5 and 0.01.

**Payload index.** Equality and `$in` constraints in the top-level conjunction are
answered from `field → value → keys` dictionaries; numeric `$lt/$lte/$gt/$gte/$between`
from a sorted `(value, key)` list. Both are built the first time a query needs them
and maintained on every write. They only narrow candidates: the compiled predicate
still decides every result, so an indexed query can never differ from an unindexed one.
`$or` and `$not` are never narrowed. A near-unique field (an id) is refused.

**Filtered graph search.** `traverse` walks every node and filters the result
heap, so it is correct but its cost grows as 1/selectivity. `acorn`, after ACORN-1
(Patel et al., 2024), computes distances only for nodes that pass the filter and,
when fewer than `M` neighbours pass, also looks through the neighbours of the
failing ones. It cuts distance work 5x at 10% selectivity and 35x at 2%, but
strands below ~2%, and its wall-clock gain is smaller because the Python filter
call dominates. A short `acorn` answer falls back to the exact scan, so a stranded
walk can never silently lose results.

The chosen plan, its costs and a human-readable `reason` are returned with every
result, which makes the planner debuggable rather than magical.

## 6. Raft

Implemented per figure 2 of Ongaro & Ousterhout (2014), with pre-vote, leader stickiness and the quorum check of Ongaro's
thesis (sections 9.6, 4.2.3 and 6.2):

* **Election safety** — one vote per term, granted only to a candidate whose log
  is at least as up-to-date (`lastTerm`, then `lastIndex`).
* **Log matching** — `AppendEntries` carries `(prevIndex, prevTerm)`; a follower
  rejects anything that would leave a hole and truncates a conflicting suffix
  before appending. Rejections carry a `conflict_index` back-off hint so a lagging
  follower converges in a couple of round trips rather than one entry per RPC.
* **Pre-vote** — when its timer runs out a node asks "would you vote for me in
  `term + 1`?" and changes nothing. A peer says yes only if the log is up to date
  and it has not heard from a leader within the shortest election timeout; a yes
  binds nobody. Only a quorum of yeses starts a real election. Each round has a
  number that the replies echo, so a late yes to an earlier round does not count.
* **Leader stickiness** — a node that hears a leader also refuses real vote
  requests, without adopting their term, and entries or snapshots from anybody
  else who claims to lead the same term.
* **Quorum check** — a leader that a quorum has not answered for the longest
  election timeout steps down. Without it, one follower that still hears a
  crippled leader could refuse everybody else for good.
* **Leader completeness** — the leader advances `commitIndex` only to an entry
  **from its own term** replicated on a quorum. Skipping that rule is the classic
  way to lose a committed entry after a leader change.
* **Log compaction** — only *applied* entries may be folded into a snapshot, so
  `compact(up_to)` is clamped to `last_applied`. Entries keep absolute indices
  and are resolved against `snapshot_index`, which is why compaction touches no
  other part of the protocol.
* **Membership changes** — a configuration entry takes effect on *append*, not on
  commit (Raft §4.1). That is only safe when membership changes one server at a
  time, since then any old majority and any new majority intersect; `add_server`
  and `remove_server` enforce exactly that restriction.
