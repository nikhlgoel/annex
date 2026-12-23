"""``annex principal`` commands."""

from __future__ import annotations

import json
import re
import stat
import sys

import pytest

pytest.importorskip("typer")
from typer.testing import CliRunner  # noqa: E402

from annex.authority import Authority  # noqa: E402
from annex.cli import app  # noqa: E402

runner = CliRunner()


def _key(output: str) -> str:
    m = re.search(r"annex_[A-Za-z0-9_\-]+", output)
    assert m, output
    return m.group(0)


def _new(path, *args):
    return runner.invoke(app, ["principal", "new", *args, "--file", str(path)])


def test_new_creates_a_private_file_whose_key_authenticates(tmp_path):
    path = tmp_path / "p.json"
    r = _new(path, "alice", "--write", "user:alice", "--read", "user:alice", "--read", "shared")
    assert r.exit_code == 0, r.output
    assert (
        sys.platform == "win32" or stat.S_IMODE(path.stat().st_mode) == 0o600
    )  # Windows has no POSIX modes
    key = _key(r.output)
    assert "not stored" in r.output
    principal = Authority.load(path).authenticate(key)
    assert principal is not None and principal.id == "alice"
    assert principal.write == ("user:alice",) and principal.read == ("user:alice", "shared")
    assert not principal.admin
    entry = json.loads(path.read_text())["principals"][0]
    assert set(entry) == {"id", "key_sha256", "write", "read"}  # empty lists / false flags omitted
    assert key not in path.read_text()
    assert not (tmp_path / "p.json.tmp").exists()


def test_flags_are_recorded(tmp_path):
    path = tmp_path / "q.json"
    r = _new(
        path, "ops", "--admin", "--cluster", "--promote", "shared",
        "--collections", "m", "--collections", "n",
    )  # fmt: skip
    assert r.exit_code == 0, r.output
    p = Authority.load(path).principals()[0]
    assert p.admin and p.cluster and p.promote == ("shared",) and p.collections == ("m", "n")


def test_a_second_principal_is_appended(tmp_path):
    path = tmp_path / "p.json"
    k1 = _key(_new(path, "alice", "--write", "user:alice").output)
    k2 = _key(_new(path, "bob", "--write", "user:bob").output)
    auth = Authority.load(path)
    assert [p.id for p in auth.principals()] == ["alice", "bob"]
    assert auth.authenticate(k1).id == "alice"
    assert auth.authenticate(k2).id == "bob"
    assert (
        sys.platform == "win32" or stat.S_IMODE(path.stat().st_mode) == 0o600
    )  # Windows has no POSIX modes


def test_duplicate_id_is_refused_and_file_unchanged(tmp_path):
    path = tmp_path / "p.json"
    _new(path, "alice", "--write", "user:alice")
    before = path.read_bytes()
    r = _new(path, "alice", "--write", "user:other")
    assert r.exit_code == 1
    assert path.read_bytes() == before
    assert not (tmp_path / "p.json.tmp").exists()


def test_invalid_scope_is_refused_and_file_unchanged(tmp_path):
    path = tmp_path / "p.json"
    r = _new(path, "bad", "--write", "a b")
    assert r.exit_code == 1
    assert not path.exists() and not (tmp_path / "p.json.tmp").exists()
    _new(path, "alice", "--write", "user:alice")
    before = path.read_bytes()
    r = _new(path, "bob", "--read", "a b")
    assert r.exit_code == 1
    assert path.read_bytes() == before
    assert not (tmp_path / "p.json.tmp").exists()


def test_list_shows_ids_and_never_secrets(tmp_path):
    path = tmp_path / "p.json"
    k1 = _key(_new(path, "alice", "--write", "user:alice", "--read", "shared").output)
    k2 = _key(_new(path, "root", "--admin").output)
    hashes = [e["key_sha256"] for e in json.loads(path.read_text())["principals"]]
    r = runner.invoke(app, ["principal", "list", "--file", str(path)])
    assert r.exit_code == 0, r.output
    assert "alice" in r.output and "root" in r.output and "user:alice" in r.output
    for secret in (k1, k2, "key_sha256", *hashes):
        assert secret not in r.output
    assert not any(h[:12] in r.output for h in hashes)


def test_list_of_a_missing_file_fails(tmp_path):
    r = runner.invoke(app, ["principal", "list", "--file", str(tmp_path / "none.json")])
    assert r.exit_code == 1


def test_serve_refuses_principals_together_with_an_api_key(tmp_path, monkeypatch):
    path = tmp_path / "p.json"
    _new(path, "alice", "--write", "user:alice")
    monkeypatch.setenv("ANNEX_API_KEY", "k")
    r = runner.invoke(app, ["serve", "--principals", str(path), "--data", str(tmp_path / "d")])
    assert r.exit_code == 1
