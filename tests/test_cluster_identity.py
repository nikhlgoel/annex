"""One key per node: a message is taken only from the node it names, once, and so is its answer."""

from __future__ import annotations

import json
import logging
import os

import pytest
from fastapi.testclient import TestClient
from starlette.datastructures import Headers
from typer.testing import CliRunner

from annex import Database, ed25519
from annex.cli import app as cli
from annex.cluster import (
    AppendEntries,
    AppendEntriesReply,
    CollectionStateMachine,
    HttpTransport,
    InProcessTransport,
    LogEntry,
    Message,
    NodeAuth,
    RaftNode,
    RaftService,
    RequestVote,
    encode_command,
    encode_message,
)
from annex.cluster.identity import HEADER, WINDOW, load_nodes, save_nodes
from annex.errors import AuthorizationError, ClusterError, ConfigError
from annex.server.app import create_app
from annex.signing import SigningKey

IDS = ["n1", "n2", "n3"]
KEYS = {i: SigningKey(bytes([k + 1]) * 32) for k, i in enumerate(IDS)}
NODES = {i: k.public_hex for i, k in KEYS.items()}
SHARED = "the-shared-credential"


def auth(node_id, **kw):
    return NodeAuth(node_id, KEYS[node_id], NODES, **kw)


class Wire:
    """The network: posts by host name, records what passed, and lets a test sit in the middle of it."""

    def __init__(self):
        self.apps: dict[str, TestClient] = {}
        self.sent: list[tuple[str, bytes, dict]] = []
        self.answers: list = []
        self.meddle = lambda host, response: response

    def post(self, url, json=None, content=None, headers=None):
        host = url.split("/")[2]
        body = content if content is not None else _dumps(json)
        self.sent.append((host, body, dict(headers or {})))
        response = self.apps[host].post(
            "/v1/raft/message",
            content=body,
            headers={"Content-Type": "application/json", **(headers or {})},
        )
        self.answers.append(response)
        return self.meddle(host, response)

    def again(self, host, body, headers):
        """Someone else puts recorded (or made-up) bytes on the wire."""
        return self.apps[host].post(
            "/v1/raft/message",
            content=body,
            headers={"Content-Type": "application/json", **headers},
        )


def _dumps(value) -> bytes:
    return json.dumps(value).encode()


class Answer:
    def __init__(self, status_code, content, headers):
        self.status_code, self.content, self.headers = status_code, content, Headers(headers)

    def json(self):
        return json.loads(self.content)


class Cluster:
    def __init__(self, tmp_path, modes=None, api_key=None):
        """``modes``: per node ``"key"``, ``"migrating"`` or ``"shared"`` (a node that has no key yet)."""
        self.tmp, self.wire, self.api_key = tmp_path, Wire(), api_key
        self.services: dict[str, RaftService] = {}
        self.machines: dict[str, CollectionStateMachine] = {}
        self.lives = dict.fromkeys(IDS, 0)
        self.clock = 0
        for i in IDS:
            self.start(i, (modes or {}).get(i, "key"))

    def start(self, node_id, mode="key"):
        self.lives[node_id] += 1
        db = Database(self.tmp / f"{node_id}-{self.lives[node_id]}")
        machine = CollectionStateMachine(db.create_collection("c", dim=4))
        node = RaftNode(
            node_id,
            IDS,
            seed=IDS.index(node_id) * 19 + 3,
            apply_fn=machine,
            snapshot_fn=machine.snapshot,
            restore_fn=machine.restore,
        )
        transport = HttpTransport(
            {p: f"http://{p}" for p in IDS if p != node_id},
            client=self.wire,
            api_key=None if mode == "key" else self.api_key,
            auth=None if mode == "shared" else auth(node_id, accept_shared=mode == "migrating"),
        )
        self.services[node_id] = RaftService(node, transport)
        self.machines[node_id] = machine
        app = create_app(db, raft=self.services[node_id], api_key=self.api_key)
        self.wire.apps[node_id] = TestClient(
            app, base_url="http://localhost", client=("127.0.0.1", 5)
        )

    def drive(self, ms=600, only=None):
        for _ in range(ms // 10):
            self.clock += 10
            for i in only or IDS:
                self.services[i].tick(self.clock)

    def elect(self):
        """Until there is one leader and it has been heard."""
        for _ in range(60):
            self.drive(50)
            if sum(s.is_leader for s in self.services.values()) == 1:
                return self.drive(100)
        raise AssertionError("no leader")

    def leader(self):
        (found,) = [s for s in self.services.values() if s.is_leader]
        return found


@pytest.fixture
def cluster(tmp_path):
    return Cluster(tmp_path)


def vote(src="n2", dst="n1", term=3, name=None):
    return _dumps(encode_message(Message(name or src, dst, RequestVote(term, name or src, 0, 0))))


def current(sender: NodeAuth, receiver: NodeAuth):
    """Let ``sender`` learn where ``receiver`` stands, as its first message would."""
    first = sender.seal(receiver.node_id, b"")
    met = receiver.admit(first.header, b"")
    assert not met.fresh
    assert sender.open_answer(first, receiver.answer(met, b""), b"") is False
    return sender


# ------------------------------------------------------------------ the shared secret
def x25519(scalar: bytes, u: bytes) -> bytes:
    """RFC 7748, the Montgomery ladder: another road to the same secret, sharing no code with the engine's."""
    p = 2**255 - 19
    k = int.from_bytes(scalar, "little") & ((1 << 254) - 8) | (1 << 254)
    x1 = int.from_bytes(u, "little") & ((1 << 255) - 1)
    x2, z2, x3, z3 = 1, 0, x1, 1
    for t in reversed(range(255)):
        bit = k >> t & 1
        if bit:
            x2, z2, x3, z3 = x3, z3, x2, z2
        a, b, c, d = x2 + z2, x2 - z2, x3 + z3, x3 - z3
        da, cb = d * a % p, c * b % p
        x3, z3 = (da + cb) ** 2 % p, x1 * (da - cb) ** 2 % p
        aa, bb = a * a % p, b * b % p
        x2, z2 = aa * bb % p, (aa - bb) * (aa + 121665 * (aa - bb)) % p
        if bit:
            x2, z2, x3, z3 = x3, z3, x2, z2
    return (x2 * pow(z2, p - 2, p) % p).to_bytes(32, "little")


def to_montgomery(point: bytes) -> bytes:
    p = 2**255 - 19
    y = int.from_bytes(point, "little") & ((1 << 255) - 1)
    return ((1 + y) * pow(1 - y, p - 2, p) % p).to_bytes(32, "little")


def test_the_check_itself_agrees_with_rfc_7748():
    k = bytes.fromhex("a546e36bf0527c9d3b16154b82465edd62144c0ac1fc5a18506a2244ba449ac4")
    u = bytes.fromhex("e6db6867583030db3594c1a424b15f7c726624ec26b3353b10a903a6d0ab1c4c")
    want = "c3da55379de9c6908e94ea4df28d084f32eccf03491c71f754b4075577a28552"
    assert x25519(k, u).hex() == want


def test_both_ends_compute_the_same_secret_and_it_is_the_x25519_one():
    import hashlib

    for i in range(6):
        a, b = bytes([i + 40]) * 32, bytes([i + 90]) * 32
        pa, pb = ed25519.public_key(a), ed25519.public_key(b)
        secret = ed25519.shared_secret(a, pb)
        assert secret == ed25519.shared_secret(b, pa)
        assert to_montgomery(secret) == x25519(hashlib.sha512(a).digest()[:32], to_montgomery(pb))


@pytest.mark.parametrize(
    "point",
    [
        (1).to_bytes(32, "little"),  # the identity
        (2**255 - 20).to_bytes(32, "little"),  # order 2
        bytes(32),  # order 4
        bytes.fromhex(
            "26e8958fc2b227b045c3f489f2ef98f0d5dfac05d3c63339b13802886d53fc05"
        ),  # order 8
        (2).to_bytes(32, "little"),  # not on the curve
        b"short",
    ],
)
def test_a_public_key_that_would_give_away_the_secret_is_refused(point):
    assert ed25519.shared_secret(b"\x07" * 32, point) is None


# ------------------------------------------------------------------ one node, one name
def test_a_cluster_with_node_keys_elects_and_replicates_over_http(cluster):
    cluster.elect()
    leader = cluster.leader()
    for i in range(4):
        leader.propose(encode_command("upsert", id=f"d{i}", vector=[1.0, 0.0, 0.0, float(i)]))
    cluster.drive(400)
    assert [len(m.collection) for m in cluster.machines.values()] == [4, 4, 4]
    assert set(leader.auth.status()["peers"].values()) == {"key"}
    assert all("Authorization" not in h for _, _, h in cluster.wire.sent)


def test_a_node_cannot_send_in_the_name_of_another(cluster):
    """What one leaked credential could do before: n2's holder speaking as n3."""
    n2 = current(auth("n2"), cluster.services["n1"].auth)
    body = vote("n2", name="n3")
    r = cluster.wire.again("n1", body, {HEADER: n2.seal("n1", body).header})
    assert r.status_code == 403 and "n3" in r.json()["detail"]
    assert cluster.services["n1"].node.current_term == 0

    own = vote("n2")
    r = cluster.wire.again("n1", own, {HEADER: n2.seal("n1", own).header})
    assert r.status_code == 200 and cluster.services["n1"].node.current_term == 3


def test_the_key_of_one_node_does_not_help_to_be_another():
    """Everything n2 has: its own private key and the public ones. It makes the best n3 it can from them."""
    n1 = auth("n1")
    forger = NodeAuth("n3", KEYS["n2"], {"n1": NODES["n1"], "n3": NODES["n2"]})
    with pytest.raises(AuthorizationError):
        n1.admit(forger.seal("n1", b"x").header, b"x")
    renamed = auth("n2").seal("n1", b"x").header.replace(" n2 ", " n3 ")
    with pytest.raises(AuthorizationError):
        n1.admit(renamed, b"x")
    with pytest.raises(AuthorizationError):  # n1's own message sent back to it
        n1.admit(n1.seal("n2", b"x").header.replace(" n1 ", " n2 "), b"x")


def test_no_other_credential_opens_the_endpoint(tmp_path):
    c = Cluster(tmp_path, modes=dict.fromkeys(IDS, "key"), api_key=SHARED)
    bearer = {"Authorization": f"Bearer {SHARED}"}
    assert c.wire.again("n1", vote(), bearer).status_code == 401
    assert c.wire.again("n1", vote(), {}).status_code == 401
    assert c.wire.again("n1", vote(), {**bearer, HEADER: "nonsense"}).status_code == 401
    assert c.services["n1"].node.current_term == 0
    assert c.wire.apps["n1"].get("/v1/raft/status", headers=bearer).json()["auth"] == {
        "mode": "node-keys",
        "peers": {"n2": None, "n3": None},
    }


def test_a_changed_body_is_refused(cluster):
    n2 = current(auth("n2"), cluster.services["n1"].auth)
    header = {HEADER: n2.seal("n1", vote(term=3)).header}
    assert cluster.wire.again("n1", vote(term=9), header).status_code == 401
    assert cluster.services["n1"].node.current_term == 0


@pytest.mark.parametrize("body", [b"", b"[1]", b"not json", b"\xff\xfe", b"[" * 100_000])
def test_an_authentic_body_that_is_not_a_message_is_a_bad_request(cluster, body):
    n2 = current(auth("n2"), cluster.services["n1"].auth)
    r = cluster.wire.again("n1", body, {HEADER: n2.seal("n1", body).header})
    assert r.status_code == 400


# ------------------------------------------------------------------ replay
def test_a_recorded_message_works_once_and_only_where_it_was_sent(cluster):
    cluster.elect()
    cluster.leader().propose(encode_command("upsert", id="d", vector=[1.0, 0.0, 0.0, 0.0]))
    recorded = list(cluster.wire.sent)
    before = {i: s.state() for i, s in cluster.services.items()}
    for host, body, headers in recorded:
        assert cluster.wire.again(host, body, headers).status_code == 409
        for other in IDS:
            if other != host:
                assert cluster.wire.again(other, body, headers).status_code == 401
    assert {i: s.state() for i, s in cluster.services.items()} == before


def test_a_restarted_replica_is_not_fed_the_log_of_its_previous_life(cluster):
    """The recorded traffic holds a document the cluster erased since. Raft alone would take it: to a replica that lost
    its state an old leader's messages look current."""
    cluster.elect()
    leader = cluster.leader()
    leader.propose(
        encode_command("upsert", id="secret", vector=[1.0, 0.0, 0.0, 0.0], text="erased")
    )
    cluster.drive(200)
    recorded = list(cluster.wire.sent)
    leader.propose(encode_command("erase", ids=["secret"]))
    cluster.drive(200)
    victim = next(i for i in IDS if i != leader.id)
    cluster.start(victim)
    for host, body, headers in recorded:
        if host == victim:
            assert cluster.wire.again(host, body, headers).status_code == 409
    assert cluster.services[victim].node.log == [] and len(cluster.machines[victim].collection) == 0


@pytest.mark.parametrize("who", ["leader", "follower"])
def test_a_restarted_node_is_understood_again(cluster, who):
    cluster.elect()
    leader = cluster.leader()
    leader.propose(encode_command("noop"))
    gone = leader.id if who == "leader" else next(i for i in IDS if i != leader.id)
    cluster.start(gone)
    cluster.drive(1500)
    cluster.leader().propose(
        encode_command("noop")
    )  # an entry of its own term, which commits the earlier one
    cluster.drive(200)
    assert {s.node.commit_index for s in cluster.services.values()} == {2}
    assert cluster.leader().auth.status()["peers"] == {
        i: "key" for i in IDS if i != cluster.leader().id
    }


def test_counters_may_overtake_each_other_but_not_repeat():
    n1 = auth("n1")
    n2 = current(auth("n2"), n1)
    sealed = [n2.seal("n1", b"x") for _ in range(WINDOW + 5)]
    assert n1.admit(sealed[9].header, b"x").fresh
    assert n1.admit(sealed[2].header, b"x").fresh
    assert not n1.admit(sealed[2].header, b"x").fresh and not n1.admit(sealed[9].header, b"x").fresh
    assert n1.admit(sealed[-1].header, b"x").fresh
    assert not n1.admit(sealed[3].header, b"x").fresh, "too old to tell whether it was used"
    assert n1.admit(sealed[6].header, b"x").fresh


def test_a_counter_far_ahead_costs_nothing():
    n1 = auth("n1")
    n2 = current(auth("n2"), n1)
    n2._peers["n1"].counter = 2**62
    assert n1.admit(n2.seal("n1", b"x").header, b"x").fresh
    n2._peers["n1"].counter = 2**63
    assert not n1.admit(n2.seal("n1", b"x").header, b"x").fresh
    assert n1.admit(current(auth("n3"), n1).seal("n1", b"x").header, b"x").fresh, (
        "only its own channel"
    )


# ------------------------------------------------------------------ answers
def forged_success(response, follower="n1"):
    """A quorum out of thin air: the follower "holds" entry 1."""
    reply = encode_message(Message(follower, "n2", AppendEntriesReply(1, True, follower, 1)))
    return Answer(200, _dumps({"replies": [reply]}), dict(response.headers))


@pytest.mark.parametrize("attack", ["changed", "unsigned", "from an earlier request"])
def test_an_answer_the_peer_did_not_give_to_this_request_is_dropped(cluster, attack):
    sender = HttpTransport({"n1": "http://n1"}, client=cluster.wire, auth=auth("n2"))
    beat = Message("n2", "n1", AppendEntries(1, "n2", 0, 0, (LogEntry(1, 1, {"op": "noop"}),), 0))
    (reply,) = sender.send([beat])
    assert reply.payload.match_index == 1 and sender.dropped == 0
    earlier = cluster.wire.answers[-1]

    def meddle(host, response):
        if attack == "changed":
            return forged_success(response)
        if attack == "unsigned":
            return Answer(200, forged_success(response).content, {})
        return Answer(200, earlier.content, dict(earlier.headers))

    cluster.wire.meddle = meddle
    assert sender.send([beat]) == [] and sender.dropped == 1


def test_send_again_and_a_reply_cannot_be_passed_off_as_each_other():
    n1, n2 = auth("n1"), auth("n2")
    first = n2.seal("n1", b"x")
    again = n1.answer(n1.admit(first.header, b"x"), b"{}")
    with pytest.raises(AuthorizationError):
        n2.open_answer(first, again.replace(" again ", " reply "), b"{}")
    current(n2, n1)
    second = n2.seal("n1", b"x")
    reply = n1.answer(n1.admit(second.header, b"x"), b"{}")
    with pytest.raises(AuthorizationError):
        n2.open_answer(second, reply.replace(" reply ", " again "), b"{}")
    assert n2.open_answer(second, reply, b"{}") is True


def test_a_peer_cannot_answer_in_the_name_of_another():
    """Without node keys too: the answer of the node at n1's address has to be n1's."""

    class Lying:
        def post(self, *_a, **_kw):
            return forged_success(Answer(200, b"", {}), follower="n3")

    transport = HttpTransport({"n1": "http://n1"}, client=Lying())
    assert transport.send([Message("n2", "n1", RequestVote(1, "n2", 0, 0))]) == []
    assert transport.dropped == 1


def test_a_peer_that_refuses_the_credential_is_reported_once(cluster, caplog):
    stranger = SigningKey(b"\x55" * 32)
    keys = {**NODES, "n2": stranger.public_hex}
    sender = HttpTransport(
        {"n1": "http://n1"}, client=cluster.wire, auth=NodeAuth("n2", stranger, keys)
    )
    with caplog.at_level(logging.WARNING, logger="annex.cluster.transport"):
        for _ in range(3):
            assert sender.send([Message("n2", "n1", RequestVote(1, "n2", 0, 0))]) == []
    assert [r.getMessage() for r in caplog.records] == [
        "raft: n1 refuses this node's credential (HTTP 401)"
    ]


# ------------------------------------------------------------------ moving from the shared credential
def test_a_rolling_move_from_the_shared_credential_keeps_the_cluster_up(tmp_path):
    c = Cluster(tmp_path, modes=dict.fromkeys(IDS, "shared"), api_key=SHARED)
    c.elect()
    written = 0
    for step in ("migrating", "key"):
        for node_id in IDS:
            c.start(node_id, step)
            c.drive(1000)
            c.leader().propose(encode_command("noop"))
            c.drive(150)
            written += 1
            assert {s.node.commit_index for s in c.services.values()} == {written}, (step, node_id)
            peers = c.leader().auth.status()["peers"] if c.leader().auth else {}
            if step == "migrating" and c.leader().auth:
                unmoved = set(IDS[IDS.index(node_id) + 1 :])
                assert {p for p, how in peers.items() if how == "shared"} == unmoved - {
                    c.leader().id
                }
    assert set(c.leader().auth.status()["peers"].values()) == {"key"}


def test_while_moving_a_wrong_code_is_not_excused_by_the_shared_credential(tmp_path):
    c = Cluster(tmp_path, modes=dict.fromkeys(IDS, "migrating"), api_key=SHARED)
    bearer = {"Authorization": f"Bearer {SHARED}"}
    n2 = current(auth("n2"), c.services["n1"].auth)
    good = n2.seal("n1", vote()).header
    bad = good[:-1] + ("0" if good[-1] != "0" else "1")
    assert c.wire.again("n1", vote(), {**bearer, HEADER: bad}).status_code == 401
    assert c.wire.again("n1", vote("n2", name="n3"), {**bearer, HEADER: good}).status_code == 401
    assert c.wire.again("n1", vote(), {}).status_code == 401
    assert c.services["n1"].node.current_term == 0
    assert c.wire.again("n1", vote(), bearer).status_code == 200  # the point of the flag
    assert c.services["n1"].auth.status() == {
        "mode": "migrating",
        "peers": {"n2": "shared", "n3": None},
    }


def test_a_node_with_keys_only_does_not_talk_to_one_without(tmp_path):
    """No fallback: the two do not understand each other until the flag is given."""
    c = Cluster(tmp_path, modes={"n1": "key", "n2": "shared", "n3": "shared"}, api_key=SHARED)
    sender = c.services["n1"].transport
    assert sender.send([Message("n1", "n2", RequestVote(1, "n1", 0, 0))]) == []
    assert c.services["n2"].node.current_term == 0


def test_the_server_says_when_replicas_share_a_credential(tmp_path, caplog):
    service = RaftService(RaftNode("n1", ["n1"]), InProcessTransport())
    with caplog.at_level(logging.WARNING):
        app = create_app(Database(tmp_path / "a"), raft=service, api_key=SHARED)
    assert any("share one credential" in r.getMessage() for r in caplog.records)
    with TestClient(app) as c:
        r = c.get("/v1/raft/status", headers={"Authorization": f"Bearer {SHARED}"})
        assert r.json()["auth"] == {"mode": "shared"}


# ------------------------------------------------------------------ configuration
def test_mistakes_in_the_keys_are_found_at_start():
    with pytest.raises(ConfigError, match="not in the cluster file"):
        NodeAuth("n9", KEYS["n1"], NODES)
    with pytest.raises(ConfigError, match="does not belong"):
        NodeAuth("n1", KEYS["n2"], NODES)
    with pytest.raises(ConfigError, match="same public key"):
        NodeAuth("n1", KEYS["n1"], {**NODES, "n4": NODES["n3"]})
    with pytest.raises(ConfigError, match="not a valid key"):
        NodeAuth("n1", KEYS["n1"], {**NODES, "n4": "01" + "00" * 31})
    with pytest.raises(ConfigError, match="no public key for n4"):
        HttpTransport({"n4": "http://n4"}, auth=auth("n1"), client=object())
    with pytest.raises(ConfigError, match="accept_shared"):
        HttpTransport({"n2": "http://n2"}, auth=auth("n1"), client=object(), api_key=SHARED)
    transport = HttpTransport({"n2": "http://n2"}, auth=auth("n1"), client=object())
    with pytest.raises(ConfigError, match="'n1'"):
        RaftService(RaftNode("n3", IDS), transport)
    assert "seed" not in repr(auth("n1")) and KEYS["n1"]._seed.hex() not in repr(auth("n1"))


def test_a_server_without_a_key_cannot_join_and_one_trusted_while_running_can(cluster):
    cluster.elect()
    leader = cluster.leader()
    with pytest.raises(ClusterError, match="no public key"):
        leader.add_server("n4")
    assert leader.node.quorum == 2
    new = SigningKey(b"\x77" * 32)
    leader.auth.trust("n4", new.public_hex)
    assert leader.add_server("n4") is not None
    n4 = current(NodeAuth("n4", new, {**NODES, "n4": new.public_hex}), leader.auth)
    assert leader.auth.admit(n4.seal(leader.id, b"x").header, b"x").fresh


def test_a_replaced_key_ends_the_old_one():
    n1, old = auth("n1"), auth("n2")
    current(old, n1)
    new = SigningKey(b"\x66" * 32)
    n1.trust("n2", new.public_hex)
    with pytest.raises(AuthorizationError):
        n1.admit(old.seal("n1", b"x").header, b"x")
    with pytest.raises(ConfigError, match="another node's"):
        n1.trust("n3", new.public_hex)
    with pytest.raises(ConfigError, match="restarting"):
        n1.trust("n1", new.public_hex)


def test_trusting_a_node_again_does_not_make_its_old_messages_new():
    n1, n2 = auth("n1"), auth("n2")
    recorded = current(n2, n1).seal("n1", b"x").header
    assert n1.admit(recorded, b"x").fresh
    n1.trust("n2", NODES["n2"])  # what re-reading an unchanged cluster file comes to
    assert not n1.admit(recorded, b"x").fresh
    assert n1.admit(n2.seal("n1", b"x").header, b"x").fresh, "nor does it interrupt the node"

    n1.trust("n2", SigningKey(b"\x66" * 32).public_hex)
    n1.trust("n2", NODES["n2"])
    assert not n1.admit(recorded, b"x").fresh
    assert n1.admit(current(n2, n1).seal("n1", b"x").header, b"x").fresh


def test_hashing_a_message_does_not_hold_up_the_others(monkeypatch):
    """Anybody can send a large body with a made-up code. The heartbeats of the node must not wait for it."""
    from annex.cluster import identity

    n1, n2 = auth("n1"), auth("n2")
    real, held = identity._mac, []

    def mac(*parts):
        held.append(n1._lock.locked() or n2._lock.locked())
        return real(*parts)

    monkeypatch.setattr(identity, "_mac", mac)
    current(n2, n1)
    sealed = n2.seal("n1", b"x")
    assert n2.open_answer(sealed, n1.answer(n1.admit(sealed.header, b"x"), b"{}"), b"{}")
    with pytest.raises(AuthorizationError):
        n1.admit(sealed.header, b"another body")
    assert len(held) == 9 and not any(held)


@pytest.mark.parametrize("side", ["request", "answer"])
def test_a_key_replaced_while_a_message_is_checked_ends_that_message_too(monkeypatch, side):
    from annex.cluster import identity

    n1, n2 = auth("n1"), auth("n2")
    current(n2, n1)
    sealed = n2.seal("n1", b"x")
    header = n1.answer(n1.admit(sealed.header, b"x"), b"{}") if side == "answer" else ""
    real, checker, peer = identity._mac, *((n1, "n2") if side == "request" else (n2, "n1"))

    def mac(*parts):
        tag = real(*parts)
        monkeypatch.setattr(identity, "_mac", real)
        checker.trust(peer, SigningKey(b"\x66" * 32).public_hex)
        return tag

    monkeypatch.setattr(identity, "_mac", mac)
    with pytest.raises(AuthorizationError, match="replaced"):
        if side == "request":
            n1.admit(sealed.header, b"x")
        else:
            n2.open_answer(sealed, header, b"{}")


@pytest.mark.parametrize(
    "text",
    [
        "",
        "[]",
        '{"nodes": {}}',
        '{"nodes": [], "extra": 1}',
        '{"nodes": [{"id": "a"}]}',
        '{"nodes": [{"id": ["a"], "public_key": "K1"}]}',
        '{"nodes": [{"id": "a b", "public_key": "K1"}]}',
        '{"nodes": [{"id": "a", "public_key": "zz"}]}',
        '{"nodes": [{"id": "a", "public_key": "K1", "admin": true}]}',
        '{"nodes": [{"id": "a", "id": "b", "public_key": "K1"}]}',
        '{"nodes": [{"id": "a", "public_key": "K1"}, {"id": "a", "public_key": "K2"}]}',
        '{"nodes": [{"id": "a", "public_key": "K1"}, {"id": "b", "public_key": "K1"}]}',
    ],
)
def test_a_cluster_file_that_is_not_exactly_one_is_refused(tmp_path, text):
    f = tmp_path / "cluster.json"
    f.write_text(text.replace("K1", NODES["n1"]).replace("K2", NODES["n2"]), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_nodes(f)


def test_the_cli_makes_what_a_node_loads(tmp_path):
    run = CliRunner()
    file = str(tmp_path / "cluster.json")
    for i in IDS:
        made = run.invoke(cli, ["cluster", "key", "--key-file", str(tmp_path / f"{i}.key")])
        again = run.invoke(cli, ["cluster", "key", "--key-file", str(tmp_path / f"{i}.key")])
        assert made.exit_code == 0 and made.output == again.output
        assert (
            run.invoke(cli, ["cluster", "trust", i, made.output.strip(), "--file", file]).exit_code
            == 0
        )
    if os.name == "posix":
        assert (tmp_path / "n1.key").stat().st_mode & 0o777 == 0o600
    n1, n2 = (NodeAuth.load(i, file, tmp_path / f"{i}.key") for i in ("n1", "n2"))
    assert n1.admit(current(n2, n1).seal("n1", b"x").header, b"x").fresh

    listed = run.invoke(cli, ["cluster", "list", "--file", file])
    assert [line.split()[0] for line in listed.output.splitlines()] == IDS
    other = SigningKey(b"\x33" * 32).public_hex
    assert run.invoke(cli, ["cluster", "trust", "n1", other, "--file", file]).exit_code == 1
    assert (
        run.invoke(cli, ["cluster", "trust", "n1", other, "--replace", "--file", file]).exit_code
        == 0
    )
    assert load_nodes(file)["n1"] == other
    assert run.invoke(cli, ["cluster", "trust", "n9", "junk", "--file", file]).exit_code == 1
    with pytest.raises(ConfigError, match="does not belong"):
        NodeAuth.load("n1", file, tmp_path / "n1.key")
    assert "n9" not in load_nodes(file) and [p.name for p in tmp_path.glob("*.tmp")] == []


def test_a_cluster_file_is_written_whole_or_not_at_all(tmp_path):
    f = tmp_path / "cluster.json"
    save_nodes(f, NODES)
    with pytest.raises(ConfigError):
        save_nodes(f, {**NODES, "n4": NODES["n1"]})
    assert load_nodes(f) == NODES
