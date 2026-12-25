"""A certificate, a proof bundle and a verify report tell a confined caller nothing about how much other scopes write.

They used to carry the collection's commit sequence: as ``snapshot``, as each row's ``born``, inside the digests (which one
row and a guess are enough to search) and in the report of a failed check.
"""

from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from annex import Database
from annex.authority import Principal, ScopedCollection
from annex.certify import scope_digest
from annex.errors import SchemaError
from annex.mvcc import SnapshotNames

TOOL = Path(__file__).resolve().parent.parent / "tools" / "verify_certificate.py"
DIM = 4
ALICE = Principal("alice", write=("user:alice",), read=("user:alice", "shared"))
BOB = Principal("bob", write=("user:bob",), read=("user:bob",))
CAROL = Principal("carol", write=("shared",), read=("shared",))
ROOT = Principal("root", admin=True)
Q = [0.3, -0.2, 0.5, 0.1]
KINDS = [{}, {"text": "red fox"}, {"vector": None, "text": "red fox"}]  # dense, hybrid, lexical
WORDS = ("red fox", "blue fox", "red hen", "old hen", "grey goose")


def open_db(path):
    db = Database(path)
    coll = db.create_collection("m", dim=DIM, index="flat", metric="l2", scoped=True)
    return db, coll


def as_(coll, principal):
    return ScopedCollection(coll, principal)


def put(coll, principal, i, n=0):
    rng = np.random.default_rng([ord(c) for c in f"{principal.id}{i}"])
    text = WORDS[(i + n) % len(WORDS)]
    as_(coll, principal).upsert_many(
        [{"id": f"r{i}", "vector": rng.normal(size=DIM), "text": text}]
    )


def noise(coll, n):
    for i in range(n):
        put(coll, BOB, i)
    if n:
        as_(coll, BOB).delete("r0")


def fill(coll, gaps):
    """The same writes by alice and carol whatever ``gaps`` says; that many of bob's before each."""
    for i in range(6):
        noise(coll, gaps[i % len(gaps)])
        put(coll, ALICE, i)
        noise(coll, gaps[(i + 1) % len(gaps)])
        put(coll, CAROL, i)
    put(coll, ALICE, 2, 1)
    as_(coll, ALICE).delete("r4")


@pytest.fixture
def coll(tmp_path):
    db, coll = open_db(tmp_path / "db")
    fill(coll, (2, 0, 5))
    yield coll
    db.close()


def certify(coll, principal, kind, **more):
    args = {"vector": Q, **kind, "k": 3, "certify": True, "bundle": True, **more}
    result = as_(coll, principal).search(args.pop("vector"), **args)
    return result.certificate, result.bundle


def stripped(cert):
    """The certificate without the names of its snapshot, which are keyed by the collection."""
    cert = copy.deepcopy(cert)
    for part in (cert, cert.get("dense") or {}):
        part.pop("snapshot", None)
    return cert


@pytest.mark.parametrize("kind", KINDS)
def test_a_certificate_is_the_same_whatever_other_tenants_write(tmp_path, kind):
    seen = []
    for name, gaps in (("quiet", (0,)), ("busy", (3, 1, 4))):
        db, coll = open_db(tmp_path / name)
        fill(coll, gaps)
        cert, bundle = certify(coll, ALICE, kind)
        seen.append((stripped(cert), bundle["rows"], bundle["query"]))
        db.close()
    assert seen[0] == seen[1]


@pytest.mark.parametrize("kind", KINDS)
def test_another_tenants_write_does_not_change_the_snapshot_a_caller_is_shown(coll, kind):
    before, _ = certify(coll, ALICE, kind)
    noise(coll, 4)
    assert certify(coll, ALICE, kind)[0] == before
    put(coll, CAROL, 1, 1)  # a scope alice reads: that is her business
    after, _ = certify(coll, ALICE, kind)
    assert after["snapshot"] != before["snapshot"]


def test_neither_the_numbers_nor_the_digests_hold_a_commit_sequence(coll):
    cert, bundle = certify(coll, ALICE, {})
    versions = {
        h.id: h.version for h in as_(coll, ALICE).search(Q, k=50, scopes=["user:alice"]).hits
    }
    born = {r["id"].split("\x1f")[1]: r["born"] for r in bundle["rows"] if "alice" in r["id"]}
    assert born == versions
    assert cert["snapshot"] > coll.current_seq * 1000  # (a chance of 1 in 10^10 of failing)

    solo, _ = certify(coll, ALICE, {}, filter={"nothing": 1}, scopes=["user:alice"])
    assert solo["scope"]["rows"] == 0
    for kind in KINDS:
        cert, _ = certify(coll, CAROL, kind)
        text = json.dumps(cert)
        stored = [v for v in coll._versions.values() if v.is_live and "shared" in v.doc_id]
        assert scope_digest([(v.doc_id, v.born) for v in stored]) not in text
        assert scope_digest([(v.doc_id, v.version) for v in stored]) in text


@pytest.mark.parametrize("kind", KINDS)
def test_it_verifies_for_the_caller_an_administrator_and_offline(coll, tmp_path, kind):
    vector = kind.get("vector", Q)
    cert, bundle = certify(coll, ALICE, kind)
    noise(coll, 3)
    put(coll, CAROL, 2, 1)
    put(coll, ALICE, 0, 1)
    as_(coll, ALICE).delete("r1")
    for who in (ALICE, ROOT):
        report = as_(coll, who).verify(cert, vector)
        assert report["ok"], report
        assert as_(coll, who).export_proof_bundle(cert, vector)["rows"] == bundle["rows"]
    path = tmp_path / "bundle.json"
    path.write_text(json.dumps(bundle))
    out = subprocess.run(
        [sys.executable, "-I", str(TOOL), str(path)], capture_output=True, text=True, check=False
    )
    assert out.returncode == 0 and "VERIFIED" in out.stdout, out.stdout + out.stderr


def test_it_verifies_after_a_restart_and_a_rebuild(tmp_path):
    db, coll = open_db(tmp_path / "db")
    fill(coll, (1, 2))
    cert, _ = certify(coll, ALICE, KINDS[1])
    coll.rebuild_index()
    assert as_(coll, ALICE).verify(cert, Q)["ok"]
    db.close()
    with Database(tmp_path / "db") as again:
        coll = again.open_collection("m")
        assert as_(coll, ALICE).verify(cert, Q)["ok"]
        assert certify(coll, ALICE, KINDS[1])[0]["lexical"] == cert["lexical"]
        for kind in KINDS:  # and so does one issued now
            new, _ = certify(coll, ALICE, kind)
            report = as_(coll, ALICE).verify(new, kind.get("vector", Q))
            assert report["ok"], report


def test_a_forged_or_changed_certificate_still_fails(coll):
    cert, _ = certify(coll, ALICE, {})
    a = as_(coll, ALICE)
    put(coll, ALICE, 3, 2)
    later, _ = certify(coll, ALICE, {})
    assert not a.verify({**cert, "snapshot": later["snapshot"]}, Q)["ok"]
    assert not a.verify({**cert, "scope": later["scope"]}, Q)["ok"]
    bad = copy.deepcopy(cert)
    bad["hits"].reverse()
    assert not a.verify(bad, Q)["ok"]
    assert a.verify(cert, Q)["ok"] and a.verify(later, Q)["ok"]


@pytest.mark.parametrize("who", [ALICE, BOB])
def test_no_answer_depends_on_a_guessed_sequence_number(coll, who):
    """``verify`` answered for any sequence number, so a caller could search for the current one."""
    v = as_(coll, who)
    now = coll.current_seq
    for kind in KINDS:
        cert, _ = certify(coll, who, kind)
        reports = set()
        for guess in (0, 1, now - 1, now, now + 1, 10 * now):
            for forged in (
                {**cert, "snapshot": guess},
                {**cert, "snapshot": guess, "numbering": None},
            ):
                if forged.get("dense"):
                    dense = {**forged["dense"], "snapshot": guess}
                    forged["dense"] = {**dense, "numbering": forged["numbering"]}
                report = v.verify(forged, kind.get("vector", Q))
                assert not report["ok"]
                reports.add((forged["numbering"], json.dumps(report)))
            mixed = {**cert, "dense": {**(cert.get("dense") or {}), "snapshot": guess}}
            mixed["dense"].pop("numbering", None)
            assert "against" not in json.dumps(v.verify(mixed, Q))
        assert len(reports) == 2  # one per numbering, whatever the guess


def test_a_certificate_with_collection_wide_numbers_is_the_administrators(coll):
    cert, bundle = certify(coll, ROOT, {}, scopes=["user:alice"])
    assert "numbering" not in cert and cert["snapshot"] == coll.current_seq
    assert as_(coll, ROOT).verify(cert, Q)["ok"]
    report = as_(coll, ALICE).verify(cert, Q)
    assert report["ok"] is False and str(coll.current_seq) not in json.dumps(report)
    with pytest.raises(SchemaError, match="administrator"):
        as_(coll, ALICE).export_proof_bundle(cert, Q)


@pytest.mark.parametrize("numbering", ["", "scopes", 1, [], {}, True])
def test_an_unknown_numbering_fails_cleanly(coll, numbering):
    cert, _ = certify(coll, ALICE, {})
    for who in (ALICE, ROOT):
        assert as_(coll, who).verify({**cert, "numbering": numbering}, Q)["ok"] is False


def test_a_snapshot_held_open_is_named_by_what_it_sees(coll):
    """Its last change is looked up in the version table once the scope has moved on."""
    before, _ = certify(coll, ALICE, {})
    with coll.snapshot() as snap:
        noise(coll, 2)
        put(coll, ALICE, 0, 1)
        as_(coll, ALICE).delete("r5")
        held, _ = certify(coll, ALICE, {}, snapshot=snap)
    assert held == before


@pytest.mark.parametrize("kind", KINDS)
def test_an_erasure_changes_the_number_for_those_who_lost_a_row_only(coll, kind):
    """Two signed answers under one number would look like the collection contradicting itself."""
    mine, other = certify(coll, ALICE, kind)[0], certify(coll, BOB, kind)[0]
    as_(coll, ALICE).erase(["r0"])
    after = certify(coll, ALICE, kind)[0]
    assert after["snapshot"] != mine["snapshot"]
    assert as_(coll, ALICE).verify(after, kind.get("vector", Q))["ok"]
    assert certify(coll, BOB, kind)[0] == other
    as_(coll, ALICE).erase(["r1", "r2", "r3", "r5"])  # her last ones: "shared" is as it was
    assert certify(coll, ALICE, kind)[0]["snapshot"] not in (mine["snapshot"], after["snapshot"])
    assert certify(coll, BOB, kind)[0] == other


def test_an_erasure_that_reaches_another_scope_changes_the_number_there(coll):
    note = {"id": "sum", "scope": "shared", "vector": Q, "source": "summarised"}
    writer = Principal(
        "alice", write=("user:alice", "shared"), read=("user:alice",), sources=("summarised",)
    )
    source = {"id": "r0", "scope": "user:alice", "version": as_(coll, ALICE).get("r0").version}
    as_(coll, writer).upsert_many([{**note, "derived_from": [source]}])
    before = certify(coll, CAROL, {})[0]
    as_(coll, ALICE).erase(["r1"])
    assert certify(coll, CAROL, {})[0] == before
    as_(coll, ALICE).erase(["r0"])
    after = certify(coll, CAROL, {})[0]
    assert after["scope"]["rows"] == before["scope"]["rows"] - 1
    assert after["snapshot"] != before["snapshot"]


@pytest.mark.parametrize("forget", ["vacuum", "rebuild_index"])
def test_a_number_forgotten_versions_would_have_is_not_given_again(coll, forget):
    """The last change of a scope that has since moved on is looked up in the version table, which both of these cut."""
    a = as_(coll, ALICE)
    put(coll, ALICE, 0, 1)
    before, _ = certify(coll, ALICE, {})
    a.delete("r1")
    with coll.snapshot() as snap:
        getattr(coll, forget)()
        put(coll, ALICE, 3, 1)
        held, _ = certify(coll, ALICE, {}, snapshot=snap)
        assert held["scope"]["rows"] == before["scope"]["rows"] - 1
        assert held["snapshot"] != before["snapshot"] and a.verify(held, Q)["ok"]
        coll.rebuild_index()
        assert certify(coll, ALICE, {}, snapshot=snap)[0] == held


def test_a_snapshot_taken_after_an_erasure_does_not_get_the_number_from_before(coll):
    """The erased version is gone from the version table, so the erasure itself has to be remembered."""
    put(coll, ALICE, 9)  # the last change of her scope
    before, _ = certify(coll, ALICE, {})
    as_(coll, ALICE).erase(["r9"])
    now, _ = certify(coll, ALICE, {})
    with coll.snapshot() as snap:
        put(coll, ALICE, 0, 1)
        held, _ = certify(coll, ALICE, {}, snapshot=snap)
        assert as_(coll, ALICE).verify(held, Q)["ok"]
    assert held == now and held["snapshot"] != before["snapshot"]


@pytest.mark.parametrize("seed", range(6))
def test_one_number_never_stands_for_two_sets_of_rows(tmp_path, seed):
    """Whatever is written, deleted, erased, vacuumed, rebuilt or reopened; and only a caller's own scopes, or a
    reopening, give it a new one."""
    rng = np.random.default_rng(seed)
    path = tmp_path / "db"
    db, coll = open_db(path)
    rows_under: dict[tuple, dict] = {}
    last: dict[str, tuple] = {}
    for _ in range(120):
        who = [ALICE, BOB, CAROL][rng.integers(3)]
        i = int(rng.integers(4))
        step = rng.choice(["put", "put", "delete", "erase", "vacuum", "rebuild", "reopen"])
        if step == "put":
            put(coll, who, i, int(rng.integers(5)))
        elif step == "delete":
            as_(coll, who).delete(f"r{i}")
        elif step == "erase":
            as_(coll, who).erase([f"r{i}"])
        elif step == "vacuum":
            coll.vacuum()
        elif step == "rebuild":
            coll.rebuild_index()
        else:
            db.close()
            db = Database(path)
            coll = db.open_collection("m")
            last.clear()
        for reader in (ALICE, BOB, CAROL):
            cert, _ = certify(coll, reader, {})
            assert (
                rows_under.setdefault((reader.id, cert["snapshot"]), cert["scope"])
                == (cert["scope"])
            ), (step, who.id, reader.id)
            assert as_(coll, reader).verify(cert, Q)["ok"]
            now = (cert["snapshot"], cert["scope"])
            touched = step in ("put", "delete", "erase") and (
                who is reader or (reader is ALICE and who is CAROL)
            )
            if not touched:
                assert last.setdefault(reader.id, now) == now, (step, who.id, reader.id)
            last[reader.id] = now
    db.close()


def test_a_scope_with_nothing_left_has_a_snapshot_too(coll):
    a = as_(coll, ALICE)
    for i in range(6):
        a.delete(f"r{i}")
    for step in (lambda: None, coll.vacuum):
        step()
        cert, _ = certify(coll, ALICE, {}, scopes=["user:alice"])
        assert cert["scope"]["rows"] == 0 and a.verify(cert, Q)["ok"]


def test_snapshot_names_are_a_permutation_and_depend_on_the_key():
    names, other = SnapshotNames(b"k" * 32), SnapshotNames(b"j" * 32)
    seqs = [*range(2000), 2**26 - 1, 2**26, 2**52 - 1]
    given = [names.name(s) for s in seqs]
    assert [names.seq(n) for n in given] == seqs
    assert len(set(given)) == len(given) and all(0 <= n < 2**52 for n in given)
    assert not set(given) & {other.name(s) for s in seqs}
    # neighbours are nowhere near each other
    assert min(abs(a - b) for a, b in zip(given[:2000], given[1:2000], strict=False)) > 2**30
    for outside in (-1, 2**52, 2**70):
        assert names.seq(outside) is None
    with pytest.raises(ValueError, match="range"):
        names.name(2**52)
    # pinned: a name outlives the process, so the construction may not drift
    digest = hashlib.sha256(json.dumps(given[:100]).encode()).hexdigest()
    assert digest == "607251628d190cc5c57db4c29911912dac8962d9f3a76dc9f09e76c154cb5140"
