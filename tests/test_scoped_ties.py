"""An exact tie between rows of two scopes is broken by insertion order, and a tenant's certificate says which that was.

A tenant sees each row numbered by its scope's own versions, so the older row can carry the higher number. A promoted copy
ties with its original exactly, so this is an ordinary case."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from annex import Database
from annex.authority import Principal, ScopedCollection

TOOL = Path(__file__).resolve().parent.parent / "tools" / "verify_certificate.py"
DIM = 4
ALICE = Principal("alice", write=("user:alice",), read=("user:alice", "shared"))
CAROL = Principal("carol", write=("shared",), read=("shared",))
ROOT = Principal("root", admin=True)
Q = [1.0, 0.0, 0.0, 0.0]
KINDS = [{"vector": Q}, {"vector": None, "text": "red fox"}, {"vector": Q, "text": "red fox"}]


@pytest.fixture
def coll(tmp_path):
    db = Database(tmp_path / "db")
    coll = db.create_collection("m", dim=DIM, index="flat", metric="l2", scoped=True)
    carol, alice = ScopedCollection(coll, CAROL), ScopedCollection(coll, ALICE)
    for i in range(5):  # the shared scope's counter runs ahead
        carol.upsert_many(
            [{"id": f"other{i}", "vector": [0.0, 1.0, float(i), 0.0], "text": "grey goose"}]
        )
    carol.upsert_many([{"id": "older", "vector": Q, "text": "red fox"}])
    alice.upsert_many([{"id": "newer", "vector": Q, "text": "red fox"}])
    assert alice.get("older", scope="shared").version > alice.get("newer").version
    yield coll
    db.close()


def certify(coll, principal, kind):
    args = dict(kind)
    result = ScopedCollection(coll, principal).search(
        args.pop("vector"), k=1, certify=True, bundle=True, **args
    )
    return result.certificate, result.bundle


def offline(bundle, path):
    path.write_text(json.dumps(bundle))
    out = subprocess.run(
        [sys.executable, "-I", str(TOOL), str(path)], capture_output=True, text=True, check=False
    )
    return out.returncode == 0 and "VERIFIED" in out.stdout, out.stdout + out.stderr


def forge(node):
    """The answer with the newer row of the tie in the older one's place, wherever the answer or a stage names it."""
    if isinstance(node, dict):
        return {k: forge(v) for k, v in node.items()}
    if isinstance(node, list):
        return [forge(v) for v in node]
    if isinstance(node, str) and node.endswith("\x1folder"):
        return node.replace("shared\x1folder", "user:alice\x1fnewer")
    return node


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("who", [ALICE, ROOT], ids=["tenant", "admin"])
def test_the_older_row_wins_the_tie_and_both_verifiers_agree(coll, tmp_path, kind, who):
    cert, bundle = certify(coll, who, kind)
    assert cert["hits"][0]["id"].endswith("\x1folder")
    assert ScopedCollection(coll, who).verify(cert, kind["vector"])["ok"]
    ok, out = offline(bundle, tmp_path / "bundle.json")
    assert ok, out


@pytest.mark.parametrize("kind", KINDS)
def test_an_answer_that_takes_the_newer_row_of_a_tie_fails_both(coll, tmp_path, kind):
    cert, bundle = certify(coll, ALICE, kind)
    forged = forge(cert)
    assert forged != cert
    assert not ScopedCollection(coll, ALICE).verify(forged, kind["vector"])["ok"]
    assert not offline({**bundle, "certificate": forged}, tmp_path / "bundle.json")[0]


@pytest.mark.parametrize("kind", KINDS)
def test_rows_listed_in_another_order_fail_offline(coll, tmp_path, kind):
    """Reordering the bundle would move the tie rule, which the certificate signs."""
    cert, bundle = certify(coll, ALICE, kind)
    swapped = copy.deepcopy(bundle)
    swapped["certificate"] = forge(cert)
    rows = swapped["rows"]
    a = next(i for i, r in enumerate(rows) if r["id"].endswith("\x1folder"))
    b = next(i for i, r in enumerate(rows) if r["id"].endswith("\x1fnewer"))
    rows[a], rows[b] = rows[b], rows[a]
    ok, out = offline(swapped, tmp_path / "bundle.json")
    assert not ok and "insertion order" in out, out


@pytest.mark.parametrize("kind", KINDS)
def test_a_changed_order_digest_fails_both(coll, tmp_path, kind):
    cert, bundle = certify(coll, ALICE, kind)
    forged = copy.deepcopy(cert)
    part = forged["lexical"]["corpus"] if "lexical" in forged else forged["scope"]
    part["order_sha256"] = "0" * 64
    assert not ScopedCollection(coll, ALICE).verify(forged, kind["vector"])["ok"]
    assert not offline({**bundle, "certificate": forged}, tmp_path / "bundle.json")[0]


@pytest.mark.parametrize("kind", KINDS)
def test_taking_out_the_numbering_fails_both(coll, tmp_path, kind):
    """Without the field the counters of different scopes would be read as one clock. Only a signature stops a forger
    who also takes out the order digests; this is the lazy edit."""
    cert, bundle = certify(coll, ALICE, kind)
    forged = forge(cert)
    for part in (forged, forged.get("dense") or {}):
        part.pop("numbering", None)
        part.pop("signature", None)
    assert not ScopedCollection(coll, ALICE).verify(forged, kind["vector"])["ok"]
    assert not offline({**bundle, "certificate": forged}, tmp_path / "bundle.json")[0]


@pytest.mark.parametrize("who", [ALICE, ROOT], ids=["tenant", "admin"])
def test_a_wrong_returned_count_fails_both(coll, tmp_path, who):
    cert, bundle = certify(coll, who, KINDS[0])
    forged = {**{k: v for k, v in cert.items() if k != "signature"}, "returned": 99}
    assert not ScopedCollection(coll, who).verify(forged, Q)["ok"]
    assert not offline({**bundle, "certificate": forged}, tmp_path / "bundle.json")[0]


@pytest.mark.parametrize("strict", [True, False])
def test_a_bundle_does_not_change_what_is_diagnosed(coll, strict):
    """The scope and time clauses the engine adds are not the caller's filter, with a proof bundle as without one."""
    args = {
        "filter": {"color": "red"},
        "time_from": "2030-01-01T00:00:00Z",
        "k": 1,
        "certify": True,
    }

    def run(**more):
        try:
            return ScopedCollection(coll, ALICE).search(Q, strict=strict, **args, **more).plan
        except Exception as exc:  # noqa: BLE001 - the two ways of asking must agree, refusals too
            return type(exc).__name__, str(exc)

    plain, bundled = run(), run(bundle=True)
    assert "_time" not in str(bundled)
    assert str(plain).count("unknown field") == str(bundled).count("unknown field")
