"""A command no replica can apply must be refused at the leader, and must never make replicas differ (L21, R54).

Before: ``RaftNode.propose`` appended anything, a wrong-dimension upsert passed every wire check, and the failure came
in ``apply`` on every replica that committed it.
"""

from __future__ import annotations

import numpy as np
import pytest

from annex import Database
from annex.cluster import ClusterSimulator, RaftNode
from annex.cluster.state_machine import CollectionStateMachine, CommandError, encode_command
from annex.errors import ClusterError

DIM = 8


def replicas(tmp_path, *, validate=True, ids=("a", "b", "c")):
    machines, nodes = {}, []
    for idx, node_id in enumerate(ids):
        coll = Database(tmp_path / node_id).create_collection("kb", dim=DIM)
        machine = CollectionStateMachine(coll)
        machines[node_id] = machine
        nodes.append(
            RaftNode(
                node_id,
                list(ids),
                seed=idx * 13 + 1,
                apply_fn=machine,
                validate_fn=machine.validate if validate else (lambda command: None),
            )
        )
    sim = ClusterSimulator(nodes, seed=17)
    return sim, sim.wait_for_leader(), machines


def vec(n: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=n).astype(np.float32)


def test_the_leader_refuses_a_wrong_dimension_upsert_and_appends_nothing(tmp_path):
    sim, leader, machines = replicas(tmp_path)
    before = leader.last_index
    with pytest.raises(CommandError, match="holds 8-dimensional"):
        leader.propose(encode_command("upsert", id="x", vector=vec(DIM + 1)))
    assert leader.last_index == before  # not appended, so not replicated and not committed
    leader.propose(encode_command("upsert", id="ok", vector=vec(DIM)))  # and the leader still works
    sim.run(600)
    assert sim.converged()
    assert all(
        m.collection.get("ok") is not None and len(m.collection) == 1 for m in machines.values()
    )


def test_the_leader_refuses_a_malformed_command_by_default(tmp_path):
    # no validate_fn given: the command's shape is still checked before it is appended
    nodes = [RaftNode(n, ["a", "b", "c"], seed=i) for i, n in enumerate("abc")]
    sim = ClusterSimulator(nodes, seed=3)
    leader = sim.wait_for_leader()
    before = leader.last_index
    for bad in (
        {"op": "upsert", "id": 3, "vector": [1.0]},  # a non-string id
        {"op": "upsert", "id": "x", "vector": []},
        {"op": "explode"},
        {"op": "erase", "ids": "not-a-list"},
        "not a command",
    ):
        with pytest.raises(ClusterError):
            leader.propose(bad)
    assert leader.last_index == before
    assert leader.propose({"op": "noop"}) == before + 1  # a good one is still accepted


def test_a_committed_wrong_dimension_upsert_is_skipped_alike_on_every_replica(tmp_path):
    # the check at the leader is switched off to stand for a buggy or hostile leader: the entry commits everywhere
    sim, leader, machines = replicas(tmp_path, validate=False)
    leader.propose(encode_command("upsert", id="a1", vector=vec(DIM, 1)))
    leader.propose(encode_command("upsert", id="bad", vector=vec(DIM + 3, 2)))
    leader.propose(encode_command("upsert", id="a2", vector=vec(DIM, 3)))
    sim.run(900)
    assert sim.converged()
    for machine in machines.values():
        assert machine.rejected == 1
        assert (
            machine.applied == 3
        )  # the skipped command is still applied-through, so replicas stay in step
        assert machine.collection.get("bad") is None
        assert sorted(machine.collection._current) == ["a1", "a2"]  # noqa: SLF001


def test_applying_a_wrong_dimension_upsert_directly_does_not_raise(tmp_path):
    coll = Database(tmp_path / "solo").create_collection("kb", dim=DIM)
    machine = CollectionStateMachine(coll)
    machine.apply(encode_command("upsert", id="bad", vector=vec(DIM + 1)))
    assert machine.rejected == 1 and machine.applied == 1 and len(coll) == 0
    machine.apply(encode_command("upsert", id="ok", vector=vec(DIM)))
    assert len(coll) == 1 and machine.rejected == 1


def test_a_snapshot_with_a_wrong_dimension_document_is_restored_without_it(tmp_path):
    coll = Database(tmp_path / "solo").create_collection("kb", dim=DIM)
    machine = CollectionStateMachine(coll)
    machine.restore(
        {
            "documents": [
                {"id": "ok", "vector": vec(DIM).tolist(), "metadata": {}, "text": None},
                {"id": "bad", "vector": vec(DIM + 2).tolist(), "metadata": {}, "text": None},
            ],
            "applied": 2,
            "erased": [],
        }
    )
    assert sorted(coll._current) == ["ok"] and machine.rejected == 1  # noqa: SLF001
