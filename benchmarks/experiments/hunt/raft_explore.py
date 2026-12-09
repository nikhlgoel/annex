# ruff: noqa
"""Randomised exploration of the Raft node: drops, duplicates, reordering, partitions, proposals to any node.
Safety invariants are checked every millisecond of virtual time."""
import random, sys, copy
from annex.cluster.raft import RaftNode, Role
from annex.cluster.simulator import ClusterSimulator, _Scheduled

class Wild(ClusterSimulator):
    def __init__(self, nodes, rng, **kw):
        super().__init__(nodes, **kw); self.rng = rng; self.dup_rate = 0.1
    def _enqueue(self, messages):
        extra = []
        for m in messages:
            if self.rng.random() < self.dup_rate: extra.append(m)   # duplicate delivery
        super()._enqueue(messages + extra)

def run(seed, n, steps):
    rng = random.Random(seed)
    ids = [f"n{i}" for i in range(1, n + 1)]
    nodes = [RaftNode(i, ids, seed=rng.randrange(10**6)) for i in ids]
    sim = Wild(nodes, rng, latency=(1, rng.choice([10, 60, 200])), drop_rate=rng.choice([0, 0.1, 0.3]), seed=rng.randrange(10**6))
    leaders_by_term: dict[int, str] = {}
    committed: dict[int, tuple] = {}
    commit_term: dict[int, int] = {}
    problems = []
    nprop = 0
    for t in range(steps):
        sim.step()
        if t % 150 == 0:
            r = rng.random()
            if r < 0.35:
                k = rng.randint(1, n - 1); shuffled = ids[:]; rng.shuffle(shuffled)
                sim.partition(set(shuffled[:k]), set(shuffled[k:]))
            elif r < 0.6:
                sim.heal()
        if t % 40 == 0:
            node = rng.choice(nodes)
            nprop += 1
            node.propose({"op": "x", "n": nprop})        # a non-leader must refuse (None), a leader appends
        # --- invariants
        for nd in nodes:
            if nd.role is Role.LEADER:
                prev = leaders_by_term.setdefault(nd.current_term, nd.id)
                if prev != nd.id: problems.append((seed, t, "two leaders in term", nd.current_term, prev, nd.id))
        for nd in nodes:
            for idx in range(1, nd.commit_index + 1):
                e = nd.entry_at(idx)
                if e is None: continue                      # compacted into a snapshot
                key = (e.term, str(e.command))
                if idx in committed and committed[idx] != key: problems.append((seed, t, "committed entry changed", idx, committed[idx], key))
                if idx not in committed:
                    committed[idx] = key
                    commit_term[idx] = max(x.current_term for x in nodes if x.commit_index >= idx)
        for nd in nodes:
            if nd.role is Role.LEADER:
                for idx, key in committed.items():
                    e = nd.entry_at(idx)
                    if nd.current_term > commit_term[idx] and e is not None and (e.term, str(e.command)) != key: problems.append((seed, t, "leader lacks a committed entry", nd.id, idx))
        for a in nodes:
            for b in nodes:
                if a.id >= b.id: continue
                m = min(a.last_index, b.last_index)
                for idx in range(m, max(0, m - 6), -1):
                    ea, eb = a.entry_at(idx), b.entry_at(idx)
                    if ea is not None and eb is not None and ea.term == eb.term and ea.command != eb.command:
                        problems.append((seed, t, "log matching: same index and term, different command", a.id, b.id, idx))
        seqs = sorted((n.applied_commands for n in nodes), key=len)
        for s in seqs[:-1]:
            if seqs[-1][: len(s)] != s: problems.append((seed, t, "applied sequences diverge")); break
        if problems: break
    return problems, sum(1 for _ in committed), nprop

if __name__ == "__main__":
    a = int(sys.argv[1]); b = int(sys.argv[2])
    allp = []; commits = 0
    for seed in range(a, b):
        p, c, _ = run(seed, random.Random(seed).choice([3, 5]), 3000)
        allp += p; commits += c
    print(f"seeds {a}..{b - 1}: {commits} entries committed across runs, problems {len(allp)}")
    for p in allp[:6]: print(" ", p)
