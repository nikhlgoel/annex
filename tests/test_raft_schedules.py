"""Random schedules against the Raft node: loss, duplicates, reordering, two-way and one-way partitions, compaction and
proposals to any node, with the safety properties checked after every millisecond of virtual time, and a last quiet stretch
in which the cluster has to agree on one leader and one history.

``python tests/test_raft_schedules.py 0 2000`` explores more seeds than the suite does.
"""

from __future__ import annotations

import random
import sys

import pytest

from annex.cluster.raft import Message, RaftNode, Role
from annex.cluster.simulator import ClusterSimulator


class Machine(list):
    """The state machine: the list of applied commands. A snapshot is a copy of it."""

    def restore(self, data: list) -> None:
        self[:] = data


class Wild(ClusterSimulator):
    """Delivers some messages twice, each copy with a delay of its own."""

    duplicate_rate = 0.1

    def _enqueue(self, messages: list[Message]) -> None:
        super()._enqueue(
            messages + [m for m in messages if self._rng.random() < self.duplicate_rate]
        )


class Checker:
    """What has to hold whatever the network does."""

    def __init__(self, nodes: list[RaftNode], machines: dict[str, Machine]) -> None:
        self.nodes, self.machines = nodes, machines
        self.leader_of: dict[int, str] = {}
        self.vote: dict[tuple[str, int], str] = {}
        self.committed: dict[int, tuple[int, int]] = {}
        self.committed_in: dict[int, int] = {}
        self.last = {n.id: (0, 0) for n in nodes}

    def check(self) -> None:
        for n in self.nodes:
            term, commit = self.last[n.id]
            assert n.current_term >= term and n.commit_index >= commit, (n.id, "went backwards")
            assert n.last_applied <= n.commit_index <= n.last_index, (
                n.id,
                "applied or committed too much",
            )
            self.last[n.id] = (n.current_term, n.commit_index)
            if n.voted_for is not None:
                cast = self.vote.setdefault((n.id, n.current_term), n.voted_for)
                assert cast == n.voted_for, (n.id, "voted twice in term", n.current_term)
            elif n.current_term == term:
                assert (n.id, term) not in self.vote, (n.id, "forgot the vote of term", term)
            if n.role is Role.LEADER:
                first = self.leader_of.setdefault(n.current_term, n.id)
                assert first == n.id, ("two leaders in term", n.current_term, first, n.id)
            for i in range(max(commit, n.snapshot_index) + 1, n.commit_index + 1):
                entry = n.entry_at(i)
                key = (entry.term, entry.command["n"])
                assert self.committed.setdefault(i, key) == key, (
                    n.id,
                    "changed committed entry",
                    i,
                )
                self.committed_in.setdefault(i, n.current_term)
        for n in self.nodes:
            if n.role is Role.LEADER:
                for i, key in self.committed.items():
                    if self.committed_in[i] < n.current_term and i > n.snapshot_index:
                        entry = n.entry_at(i)
                        assert entry is not None, (n.id, "leads without committed entry", i)
                        assert (entry.term, entry.command["n"]) == key, (
                            n.id,
                            "leads with another",
                            i,
                        )
        histories = sorted(self.machines.values(), key=len)
        for h in histories[:-1]:
            assert histories[-1][: len(h)] == h, "replicas applied different histories"


def explore(seed: int, steps: int = 2500) -> dict[str, int]:
    rng = random.Random(seed)
    ids = [f"n{i}" for i in range(1, rng.choice([3, 5]) + 1)]
    machines = {i: Machine() for i in ids}
    nodes = [
        RaftNode(
            i,
            ids,
            seed=rng.randrange(10**6),
            apply_fn=machines[i].append,
            snapshot_fn=lambda m=machines[i]: list(m),
            restore_fn=machines[i].restore,
        )
        for i in ids
    ]
    sim = Wild(
        nodes,
        latency=(1, rng.choice([10, 60, 200])),
        drop_rate=rng.choice([0, 0.1, 0.3]),
        seed=rng.randrange(10**6),
    )
    checker = Checker(nodes, machines)
    proposed = 0
    for t in range(steps):
        sim.step()
        if t % 150 == 0:
            what = rng.random()
            if what < 0.3:
                some = set(rng.sample(ids, rng.randint(1, len(ids) - 1)))
                sim.partition(some, set(ids) - some)
            elif what < 0.6:
                for _ in range(rng.randint(1, 2 * len(ids))):
                    sim.cut(*rng.sample(ids, 2))
            elif what < 0.85:
                sim.heal()
        if t % 40 == 0:
            proposed += 1
            rng.choice(nodes).propose({"op": "noop", "n": proposed})
        if t % 130 == 0:
            rng.choice(nodes).compact()
        checker.check()

    sim.heal()
    sim.drop_rate, sim.latency = 0.0, (1, 10)
    for _ in range(3000):
        sim.step()
        checker.check()
    (leader,) = sim.leaders()
    leader.propose({"op": "noop", "n": proposed + 1})
    term = leader.current_term
    for _ in range(1000):
        sim.step()
        checker.check()
    assert sim.leaders() == [leader] and {n.current_term for n in nodes} == {term}, (
        "still unsettled"
    )
    assert {n.commit_index for n in nodes} == {leader.last_index}, "a replica was left behind"
    assert all(m == machines[leader.id] for m in machines.values())
    return {"committed": leader.commit_index, "terms": term}


@pytest.mark.parametrize("seed", range(16))
def test_no_schedule_breaks_safety_and_quiet_brings_agreement(seed):
    explore(seed)


if __name__ == "__main__":
    first, last = int(sys.argv[1]), int(sys.argv[2])
    totals: dict[str, int] = {"committed": 0, "terms": 0}
    broken = []
    for s in range(first, last):
        try:
            for k, v in explore(s).items():
                totals[k] += v
        except (AssertionError, ValueError) as exc:
            broken.append((s, f"{type(exc).__name__}: {exc}"))
    print(f"seeds {first}..{last - 1}: {totals}, broken {len(broken)}")
    for b in broken[:8]:
        print(" ", b)
