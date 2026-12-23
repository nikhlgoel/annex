"""Signed certificates (who says so) and self-contained bundles (verifiable later, with no database)."""

from __future__ import annotations

import copy
import json
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from annex import Database, ed25519
from annex.authority import Principal, ScopedCollection
from annex.errors import ConfigError, QueryError
from annex.signing import (
    SigningKey,
    canonical_bytes,
    check_signature,
    load_or_create,
    sign_certificate,
)

TOOL = Path(__file__).resolve().parent.parent / "tools" / "verify_certificate.py"
OPENSSL = shutil.which("openssl")

# RFC 8032, section 7.1
RFC = [
    (
        "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
        "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
        "",
        "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
    ),
    (
        "4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
        "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
        "72",
        "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00",
    ),
]


# ---- the Ed25519 itself ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed,pub,msg,sig", RFC)
def test_rfc8032_vectors(seed, pub, msg, sig):
    seed, pub, msg, sig = (bytes.fromhex(x) for x in (seed, pub, msg, sig))
    assert ed25519.public_key(seed) == pub
    assert ed25519.sign(seed, msg) == sig
    assert ed25519.verify(pub, msg, sig)
    assert not ed25519.verify(pub, msg + b"x", sig)


def _openssl(*args, data=None):
    return subprocess.run([OPENSSL, *args], input=data, capture_output=True, check=True).stdout


@pytest.mark.skipif(OPENSSL is None, reason="openssl not installed")
@pytest.mark.parametrize("seed_n", range(6))
def test_agrees_with_openssl_both_ways(seed_n, tmp_path):
    rng = random.Random(seed_n)
    key_pem = tmp_path / "k.pem"
    key_pem.write_bytes(_openssl("genpkey", "-algorithm", "ed25519"))
    der = _openssl("pkey", "-in", str(key_pem), "-outform", "DER")
    seed = der[-32:]  # PKCS#8: the seed is the last 32 bytes
    pub_der = _openssl("pkey", "-in", str(key_pem), "-pubout", "-outform", "DER")
    assert ed25519.public_key(seed) == pub_der[-32:]
    # an empty message is covered by the RFC vector (openssl -rawin refuses an empty file)
    msg = bytes(rng.randrange(256) for _ in range(rng.choice([1, 31, 64, 1000])))
    (tmp_path / "m").write_bytes(msg)
    theirs = _openssl(
        "pkeyutl", "-sign", "-inkey", str(key_pem), "-rawin", "-in", str(tmp_path / "m")
    )
    assert ed25519.sign(seed, msg) == theirs  # deterministic: same bytes
    assert ed25519.verify(pub_der[-32:], msg, theirs)  # theirs verifies here
    (tmp_path / "s").write_bytes(ed25519.sign(seed, msg))  # ours verifies there
    (tmp_path / "pub.pem").write_bytes(_openssl("pkey", "-in", str(key_pem), "-pubout"))
    out = subprocess.run(
        [
            OPENSSL,
            "pkeyutl",
            "-verify",
            "-pubin",
            "-inkey",
            str(tmp_path / "pub.pem"),
            "-rawin",
            "-in",
            str(tmp_path / "m"),
            "-sigfile",
            str(tmp_path / "s"),
        ],
        capture_output=True,
    )
    assert out.returncode == 0


def test_malformed_inputs_are_invalid_never_errors():
    seed = bytes(range(32))
    pub, sig = ed25519.public_key(seed), ed25519.sign(seed, b"m")
    assert ed25519.verify(pub, b"m", sig)
    for bad_pub in (b"", pub[:31], pub + b"0", b"\xff" * 32, b"\x00" * 32):
        assert not ed25519.verify(bad_pub, b"m", sig)
    for bad_sig in (b"", sig[:63], sig + b"0", b"\x00" * 64, b"\xff" * 64):
        assert not ed25519.verify(pub, b"m", bad_sig)
    # a malleable signature: s + L verifies in a lax implementation; here s >= L is refused
    s = int.from_bytes(sig[32:], "little") + ed25519.Q
    assert not ed25519.verify(pub, b"m", sig[:32] + (s % 2**256).to_bytes(32, "little"))
    for i in range(0, 64, 7):  # a flipped bit anywhere
        flipped = bytearray(sig)
        flipped[i] ^= 1
        assert not ed25519.verify(pub, b"m", bytes(flipped))


def test_a_key_does_not_show_its_seed():
    key = SigningKey(bytes(range(32)))
    assert bytes(range(32)).hex() not in repr(key) and "SigningKey(key_id=" in repr(key)
    with pytest.raises(TypeError):
        import pickle

        pickle.dumps(key)


def test_key_files(tmp_path):
    p = tmp_path / "sub" / "k"
    key = load_or_create(p)
    assert (
        sys.platform == "win32" or oct(p.stat().st_mode & 0o777) == "0o600"
    )  # Windows has no POSIX modes
    assert load_or_create(p).public == key.public
    for bad in ("", "zz", "ab" * 31, "ab" * 33):
        q = tmp_path / "bad"
        q.write_text(bad)
        os.chmod(q, 0o600)
        with pytest.raises(ConfigError):
            load_or_create(q)
    if sys.platform == "win32":
        return  # Windows has no POSIX modes, so a key file's permissions cannot be too open
    open_perm = tmp_path / "open"
    open_perm.write_text("ab" * 32)
    os.chmod(open_perm, 0o644)
    with pytest.raises(ConfigError):
        load_or_create(open_perm)


# ---- signed certificates -------------------------------------------------------------------------

DIM = 6
WORDS = ["alpha", "beta", "gamma", "delta", "index", "graph"]


@pytest.fixture
def world(tmp_path):
    key = SigningKey(bytes(range(1, 33)))
    db = Database(tmp_path / "db")
    db.signing_key = key
    c = db.create_collection("c", DIM, metric="l2", index="flat")
    rng = np.random.default_rng(3)
    r = random.Random(3)
    for i in range(60):
        c.upsert(
            f"d{i}",
            rng.standard_normal(DIM).astype(np.float32),
            {"g": i % 3},
            text=" ".join(r.choices(WORDS, k=5)),
        )
    q = rng.standard_normal(DIM).astype(np.float32)
    yield db, c, q, key, tmp_path
    db.close()


def run_tool(tmp_path, bundle, *extra):
    path = tmp_path / "b.json"
    path.write_text(json.dumps(bundle))
    return subprocess.run(
        [sys.executable, "-I", str(TOOL), str(path), *extra],
        capture_output=True,
        text=True,
        check=False,
    )


def test_certificates_are_signed_when_the_database_has_a_key(world):
    _, c, q, key, _ = world
    for kwargs in ({}, {"text": "alpha beta"}):
        cert = c.search(q, k=5, certify=True, **kwargs).certificate
        sig = check_signature(cert, [key.public_hex])
        assert sig == {"present": True, "valid": True, "key_id": key.key_id, "trusted": True}
        report = c.verify(cert, q, trusted_keys=[key.public_hex])
        assert report["ok"], report["checks"]


def test_an_unsigned_database_gives_unsigned_certificates_that_still_verify(tmp_path):
    db = Database(tmp_path / "u")
    c = db.create_collection("c", 3, metric="l2", index="flat")
    c.upsert("a", np.ones(3, dtype=np.float32))
    cert = c.search(np.ones(3, dtype=np.float32), k=1, certify=True).certificate
    assert "signature" not in cert and c.verify(cert, np.ones(3, dtype=np.float32))["ok"]
    # but asking for a trusted issuer fails an unsigned certificate
    assert c.verify(cert, np.ones(3, dtype=np.float32), trusted_keys=["00" * 32])["ok"] is False
    db.close()


def test_any_change_to_a_signed_certificate_breaks_it(world):
    _, c, q, key, _ = world
    cert = c.search(q, k=5, certify=True).certificate
    for mutate in (
        lambda x: x.update(k=4),
        lambda x: x["hits"].reverse(),
        lambda x: x["scope"].update(rows=x["scope"]["rows"] + 1),
        lambda x: x.update(extra="member"),
        lambda x: x["signature"].update(value="00" * 64),
        lambda x: x["signature"].update(public_key="11" * 32),
        lambda x: x["signature"].update(key_id="0" * 16),
        lambda x: x["signature"].update(alg="rsa"),
        lambda x: x.pop("signature"),
    ):
        bad = copy.deepcopy(cert)
        mutate(bad)
        assert c.verify(bad, q, trusted_keys=[key.public_hex])["ok"] is False


def test_a_forger_signing_their_own_certificate_passes_integrity_but_not_trust(world):
    _, c, q, key, _ = world
    forger = SigningKey(bytes(range(100, 132)))
    cert = c.search(q, k=5, certify=True).certificate
    forged = sign_certificate({k: v for k, v in cert.items() if k != "signature"}, forger)
    assert c.verify(forged, q)["ok"] is True  # integrity only: the forger's key is named in it
    assert (
        c.verify(forged, q, trusted_keys=[key.public_hex])["ok"] is False
    )  # origin is not the server's
    assert c.verify(forged, q, trusted_keys=[forger.public_hex])["ok"] is True


def test_canonical_bytes_do_not_depend_on_key_order_or_the_signature(world):
    _, c, q, _, _ = world
    cert = c.search(q, k=3, certify=True).certificate
    shuffled = dict(reversed(list(cert.items())))
    assert canonical_bytes(shuffled) == canonical_bytes(cert)
    assert b"signature" not in canonical_bytes(cert)
    assert canonical_bytes({"t": "é"}) == b'{"t":"\\u00e9"}'
    with pytest.raises(ValueError):
        canonical_bytes({"x": float("nan")})


def test_hostile_signature_members_never_raise(world):
    _, c, q, key, _ = world
    cert = c.search(q, k=3, certify=True).certificate
    for bad in (
        None,
        [],
        {},
        "x",
        7,
        {"alg": "ed25519"},
        {"alg": "ed25519", "public_key": "zz", "value": "00"},
        {"alg": "ed25519", "public_key": 5, "value": []},
    ):
        assert c.verify({**cert, "signature": bad}, q, trusted_keys=[key.public_hex])["ok"] is False
    assert c.verify(cert, q, trusted_keys=[None, 5, [], "zz"])["ok"] is False


def test_the_standalone_verifier_checks_signatures_and_trust(world):
    _, c, q, key, tmp = world
    for vec, text in ((q, None), (q, "alpha beta"), (None, "gamma")):
        cert = c.search(vec, text=text, k=4, certify=True).certificate
        bundle = c.export_proof_bundle(cert, vec)
        ok = run_tool(tmp, bundle)
        assert (
            ok.returncode == 0 and "VERIFIED" in ok.stdout and "issuer NOT checked" in ok.stdout
        ), ok.stdout
        trusted = run_tool(tmp, bundle, "--trust", key.public_hex)
        assert trusted.returncode == 0 and "is trusted" in trusted.stdout, trusted.stdout
        other = run_tool(tmp, bundle, "--trust", "ab" * 32)
        assert other.returncode == 1 and "NOT VERIFIED" in other.stdout
        tampered = copy.deepcopy(bundle)
        tampered["certificate"]["k"] += 1
        assert run_tool(tmp, tampered, "--trust", key.public_hex).returncode == 1
        unsigned = copy.deepcopy(bundle)
        del unsigned["certificate"]["signature"]
        assert run_tool(tmp, unsigned).returncode == 0  # integrity-only is allowed...
        assert (
            run_tool(tmp, unsigned, "--trust", key.public_hex).returncode == 1
        )  # ...unless an issuer is required


def test_the_two_signature_implementations_agree_on_random_certificates(world):
    _, c, q, key, tmp = world
    rng = random.Random(1)
    for _ in range(8):
        cert = c.search(
            q,
            k=rng.choice([1, 3, 9]),
            certify=True,
            filter=rng.choice([None, {"g": rng.randrange(3)}]),
        ).certificate
        assert check_signature(cert)["valid"]
        out = run_tool(tmp, c.export_proof_bundle(cert, q))
        assert out.returncode == 0, out.stdout


# ---- self-contained bundles ---------------------------------------------------------------------


def test_a_bundle_made_at_certify_time_outlives_the_database(world):
    db, c, q, key, tmp = world
    res = c.search(q, text="alpha", k=5, certify=True, bundle=True)
    assert res.bundle is not None and res.bundle["certificate"] == res.certificate
    # everything changes: rows deleted, updated, vacuumed, the database reopened
    for i in range(60):
        c.delete(f"d{i}")
    c.upsert("new", q, {"g": 0}, text="alpha")
    c.vacuum()
    assert c.verify(res.certificate, q)["ok"] is False  # the database no longer holds those rows...
    out = run_tool(
        tmp, res.bundle, "--trust", key.public_hex
    )  # ...but the bundle is self-contained
    assert out.returncode == 0 and "VERIFIED" in out.stdout, out.stdout


def test_bundle_matches_the_export_api_and_needs_certify(world):
    _, c, q, _, _ = world
    res = c.search(q, k=4, certify=True, bundle=True)
    assert res.bundle == c.export_proof_bundle(res.certificate, q)
    with pytest.raises(QueryError):
        c.search(q, k=4, bundle=True)
    assert c.search(q, k=4, certify=True).bundle is None


def test_a_bundle_is_not_corrupted_by_concurrent_writes_and_vacuums(world):
    import threading

    _, c, q, key, tmp = world
    stop = threading.Event()

    def churn():
        i = 0
        while not stop.is_set():
            c.upsert(f"d{i % 60}", q, {"g": 1}, text="alpha")
            if i % 5 == 0:
                c.vacuum()
            i += 1

    t = threading.Thread(target=churn)
    t.start()
    try:
        for _ in range(25):
            res = c.search(q, k=5, certify=True, bundle=True)
            out = run_tool(tmp, res.bundle)
            assert out.returncode == 0, out.stdout
    finally:
        stop.set()
        t.join()


# ---- scoped callers and HTTP -------------------------------------------------------------------


def test_scoped_signed_certificates_and_confined_bundles(tmp_path):
    key = SigningKey(bytes(range(7, 39)))
    db = Database(tmp_path / "s")
    db.signing_key = key
    coll = db.create_collection("m", dim=DIM, index="flat", metric="l2", scoped=True)
    alice = ScopedCollection(coll, Principal("alice", write=("user:alice",), read=("user:alice",)))
    mallory = ScopedCollection(
        coll, Principal("mallory", write=("user:mallory",), read=("user:mallory",))
    )
    rng = np.random.default_rng(4)
    for who, scope, tag in ((alice, "user:alice", "a"), (mallory, "user:mallory", "m")):
        for i in range(20):
            who.upsert_many(
                [
                    {
                        "id": f"{tag}{i}",
                        "vector": rng.standard_normal(DIM).astype(np.float32),
                        "text": "alpha beta",
                        "scope": scope,
                    }
                ]
            )
    q = rng.standard_normal(DIM).astype(np.float32)
    for kwargs in ({}, {"text": "alpha"}):
        res = alice.search(q, k=4, certify=True, bundle=True, **kwargs)
        assert check_signature(res.certificate, [key.public_hex])["trusted"] is True
        assert alice.verify(res.certificate, q, trusted_keys=[key.public_hex])["ok"]
        assert all("user:mallory" not in r["id"] for r in res.bundle["rows"])
        assert run_tool(tmp_path, res.bundle, "--trust", key.public_hex).returncode == 0
        assert mallory.verify(res.certificate, q)["ok"] is False
    db.close()


def test_http_signed_certificates_bundles_and_trusted_keys(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from annex.server.app import create_app

    keyfile = tmp_path / "signing.key"
    monkeypatch.setenv("ANNEX_SIGNING_KEY_FILE", str(keyfile))
    monkeypatch.delenv("ANNEX_API_KEY", raising=False)
    monkeypatch.delenv("ANNEX_PRINCIPALS", raising=False)
    app = create_app(Database(tmp_path / "srv"))
    key = load_or_create(keyfile)
    rng = np.random.default_rng(1)
    with TestClient(
        app, raise_server_exceptions=False, base_url="http://localhost", client=("127.0.0.1", 50000)
    ) as http:
        http.post("/v1/collections", json={"name": "d", "dim": 4, "metric": "l2", "index": "flat"})
        docs = [
            {"id": f"d{i}", "vector": rng.normal(size=4).tolist(), "text": "alpha beta"}
            for i in range(30)
        ]
        http.post("/v1/collections/d/documents", json={"documents": docs})
        qv = rng.normal(size=4).tolist()
        r = http.post(
            "/v1/collections/d/search", json={"vector": qv, "k": 3, "certify": True, "bundle": True}
        )
        assert r.status_code == 200, r.text
        body = r.json()
        cert = body["certificate"]
        assert cert["signature"]["key_id"] == key.key_id and body["bundle"]["certificate"] == cert
        v = http.post(
            "/v1/collections/d/verify",
            json={"certificate": cert, "vector": qv, "trusted_keys": [key.public_hex]},
        )
        assert v.json()["ok"] is True
        wrong = http.post(
            "/v1/collections/d/verify",
            json={"certificate": cert, "vector": qv, "trusted_keys": ["ab" * 32]},
        )
        assert wrong.status_code == 200 and wrong.json()["ok"] is False
        assert (
            http.post(
                "/v1/collections/d/search", json={"vector": qv, "k": 3, "bundle": True}
            ).status_code
            == 400
        )
        for bad in (None, [], "x", 5, [None], [[1]], ["zz"]):
            r = http.post(
                "/v1/collections/d/verify",
                json={"certificate": cert, "vector": qv, "trusted_keys": bad},
            )
            assert r.status_code < 500, (bad, r.status_code)
