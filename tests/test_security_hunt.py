"""Security controls doing what SECURITY.md says, beside concurrent callers and hostile input.

Found by the security audit of 2026-12-16: a promotion racing an erasure left a copy of the erased record; a scoped
erasure receipt showed the collection-wide commit sequence; a promotion was not charged against the write rate; the
regex work budget was per pattern (and charged cached steps), not per query; ``annex principal new`` followed a
symlink planted at its temporary file.
"""

from __future__ import annotations

import contextlib
import json
import os
import random
import threading

import numpy as np
import pytest

from annex import Database
from annex.authority import Limits, Principal, ScopedCollection
from annex.errors import NotFoundError, QueryError
from annex.query import safe_regex
from annex.query.filter import compile_filter

DIM = 4

OWNER = Principal("owner", write=("user:o",), read=("user:o",))
CURATOR = Principal("curator", write=("shared",), read=("user:*", "shared"), promote=("shared",))
OTHER = Principal("other", write=("user:x",), read=("user:x",))


def vec(*xs):
    return np.array(list(xs) + [0.0] * (DIM - len(xs)), dtype=np.float32)


@pytest.fixture
def coll(tmp_path):
    db = Database(tmp_path / "db")
    yield db.create_collection("m", dim=DIM, index="flat", metric="l2", scoped=True)
    db.close()


def _in_thread(fn, wait: float = 0.5) -> tuple[threading.Thread, list]:
    """Run ``fn`` on another thread and give it ``wait`` seconds: enough to finish unless a lock holds it."""
    out: list = []

    def run():
        try:
            out.append(("ok", fn()))
        except Exception as exc:  # noqa: BLE001 - reported to the test
            out.append(("raised", exc))

    t = threading.Thread(target=run)
    t.start()
    t.join(wait)
    return t, out


def _texts(coll) -> list[str]:
    return sorted(v.text or "" for v in coll._versions.values())  # noqa: SLF001


# ---------------------------------------------------------------- erasure against promotion (R19)
def test_an_erasure_during_a_promotion_leaves_no_copy(coll, monkeypatch):
    owner, curator = ScopedCollection(coll, OWNER), ScopedCollection(coll, CURATOR)
    owner.upsert_many([{"id": "secret", "vector": vec(1), "text": "forget me"}])
    real_get, fired = coll.get, []

    def get(engine_id, **kw):
        hit = real_get(engine_id, **kw)
        if engine_id == "user:o\x1fsecret" and kw.get("include_vector") and not fired:
            fired.append(_in_thread(lambda: owner.erase(["secret"])))  # the owner erases now
        return hit

    monkeypatch.setattr(coll, "get", get)
    with contextlib.suppress(NotFoundError):  # the erasure came first: nothing to copy
        curator.promote("secret", from_scope="user:o", to_scope="shared")
    t, out = fired[0]
    t.join(5)
    assert out and out[0][0] == "ok", out
    assert "forget me" not in _texts(coll)  # was: the promoted copy survived the erasure


def test_a_promotion_during_an_erasure_is_erased_with_it(coll, monkeypatch):
    owner, curator = ScopedCollection(coll, OWNER), ScopedCollection(coll, CURATOR)
    owner.upsert_many([{"id": "secret", "vector": vec(1), "text": "forget me"}])
    real, fired = coll._linked, []  # noqa: SLF001

    def linked(*args):
        found = real(*args)
        if not fired:  # the erasure has looked for copies: promote now
            fired.append(
                _in_thread(
                    lambda: curator.promote("secret", from_scope="user:o", to_scope="shared")
                )
            )
        return found

    monkeypatch.setattr(coll, "_linked", linked)
    owner.erase(["secret"])
    t, _ = fired[0]
    t.join(5)
    assert "forget me" not in _texts(coll)  # was: the copy made after the lookup survived


def test_a_promotion_answers_even_if_its_copy_is_erased_at_once(coll, monkeypatch):
    owner, curator = ScopedCollection(coll, OWNER), ScopedCollection(coll, CURATOR)
    owner.upsert_many([{"id": "doc", "vector": vec(1), "text": "t"}])
    real_get, fired = coll.get, []

    def get(engine_id, **kw):
        if engine_id == "shared\x1fdoc" and not fired:
            fired.append(_in_thread(lambda: owner.erase(["doc"])))
        return real_get(engine_id, **kw)

    monkeypatch.setattr(coll, "get", get)
    hit = curator.promote("doc", from_scope="user:o", to_scope="shared")  # was AssertionError
    assert hit.id == "doc" and hit.provenance["scope"] == "shared"
    fired[0][0].join(5)


# ---------------------------------------------------------------- side channels
def test_a_scoped_erasure_receipt_does_not_show_other_tenants_writes(coll):
    owner, other = ScopedCollection(coll, OWNER), ScopedCollection(coll, OTHER)
    owner.upsert_many([{"id": "mine", "vector": vec(1)}])
    other.upsert_many([{"id": f"x{i}", "vector": vec(2, i)} for i in range(7)])
    receipt = owner.erase(["mine"])
    assert receipt["documents"] == 1 and receipt["verified"] is True
    # the collection-wide sequence (9 = 1 + 7 + the erasure) and store-wide counts are not this caller's to see
    for field in ("seq", "redacted_snapshots", "files_rewritten", "files_shredded"):
        assert field not in receipt, field
    admin = ScopedCollection(coll, Principal("root", admin=True))
    other.upsert_many([{"id": "y", "vector": vec(3)}])
    assert (
        admin.erase(["y"], scope="user:x")["seq"] == coll.current_seq
    )  # an operator still sees it


# ---------------------------------------------------------------- write budget
def test_a_promotion_is_charged_to_the_write_rate(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from annex.authority import Authority, hash_key
    from annex.server.app import create_app

    monkeypatch.delenv("ANNEX_API_KEY", raising=False)
    monkeypatch.delenv("ANNEX_PRINCIPALS", raising=False)
    slow = Principal(
        "slow",
        write=("user:s",),
        read=("user:s",),
        promote=("shared",),
        limits=Limits(write_records_per_minute=1),
    )
    root = Principal("root", admin=True)
    auth = Authority([(p, hash_key(f"key-{p.id}")) for p in (slow, root)])
    app = create_app(Database(tmp_path / "srv"), authority=auth)
    hdr = {"Authorization": "Bearer key-slow"}
    with TestClient(app, base_url="http://localhost", client=("127.0.0.1", 50000)) as c:
        r = c.post(
            "/v1/collections",
            json={"name": "m", "dim": DIM, "index": "flat", "metric": "l2"},
            headers={"Authorization": "Bearer key-root"},
        )
        assert r.status_code == 201, r.text
        r = c.post(
            "/v1/collections/m/documents",
            json={"documents": [{"id": "a", "vector": [1, 0, 0, 0]}]},
            headers=hdr,
        )
        assert r.status_code == 200, r.text  # the one write of this minute
        r = c.post(
            "/v1/collections/m/promote",
            json={"id": "a", "from_scope": "user:s", "to_scope": "shared"},
            headers=hdr,
        )
        assert r.status_code == 429, r.text  # was 200: a promotion writes a record for free


# ---------------------------------------------------------------- the $regex work budget
def test_the_regex_budget_is_one_budget_per_query(monkeypatch):
    """SECURITY.md and the WORK_BUDGET comment say "per query"; each pattern had its own, so a filter with many
    patterns could run many budgets' worth of work in one request."""
    monkeypatch.setattr(safe_regex, "WORK_BUDGET", 20_000)
    rng = random.Random(3)
    text = "".join(
        rng.choice("ab") for _ in range(800)
    )  # every step a new automaton state: ~13,000 work
    one = compile_filter({"t": {"$regex": "a.{30}c"}})
    assert one.predicate({"t": text}) is False  # one pattern fits the budget
    many = compile_filter({"$or": [{"t": {"$regex": f"a.{{{30 + i}}}c"}} for i in range(4)]})
    with pytest.raises(QueryError, match="too much work"):
        many.predicate({"t": text})  # four patterns, each under the budget, four budgets together


def test_cached_regex_steps_cost_no_budget(monkeypatch):
    """A prefix read scope is a `$regex` the engine adds to every scoped query; its steps were charged on every
    document even once cached, so a large enough scan failed with "too much work" on the caller's own scope."""
    monkeypatch.setattr(safe_regex, "WORK_BUDGET", 50)
    rx = safe_regex.SafeRegex("^(?:user:)")
    for _ in range(1000):
        assert rx.search("user:alice") is True
        assert rx.search("shared") is False


def test_a_large_scan_by_a_prefix_reader_is_not_refused(coll, monkeypatch):
    writer = ScopedCollection(coll, Principal("w", write=("user:a",), read=("user:a",)))
    writer.upsert_many([{"id": f"d{i}", "vector": vec(i)} for i in range(120)])
    monkeypatch.setattr(
        safe_regex, "WORK_BUDGET", 60
    )  # about 1 per document scanned before the fix
    reader = ScopedCollection(coll, Principal("r", read=("user:*",)))
    # an exact scan: the scope predicate runs on every row
    res = reader.search(vec(0), k=3, certify=True)
    assert [h.id for h in res.hits] == ["d0", "d1", "d2"]


# ---------------------------------------------------------------- the principals file
@pytest.mark.skipif(os.name != "posix", reason="symlinks and modes")
def test_principal_new_does_not_follow_a_planted_temporary_file(tmp_path):
    from typer.testing import CliRunner

    from annex.cli import app

    target = tmp_path / "elsewhere.json"
    target.write_text("not yours\n")
    os.chmod(target, 0o644)
    path = tmp_path / "principals.json"
    (tmp_path / "principals.json.tmp").symlink_to(target)
    r = CliRunner().invoke(app, ["principal", "new", "alice", "--read", "a", "--file", str(path)])
    assert r.exit_code == 0, r.output
    assert target.read_text() == "not yours\n"  # was overwritten with the principals file
    assert os.stat(target).st_mode & 0o777 == 0o644  # and chmod-ed
    assert not path.is_symlink()  # was: the principals file became the planted link
    assert json.loads(path.read_text())["principals"][0]["id"] == "alice"
    assert os.stat(path).st_mode & 0o777 == 0o600


def test_an_mcp_promotion_is_charged_to_the_write_rate(tmp_path):
    from annex.authority import RateLimiter
    from annex.mcp import McpServer

    db = Database(tmp_path / "mcp")
    db.create_collection("m", dim=DIM, index="flat", metric="l2", scoped=True)

    slow = Principal(
        "slow",
        write=("user:s",),
        read=("user:s",),
        promote=("shared",),
        limits=Limits(write_records_per_minute=1),
    )
    s = McpServer(db, slow, limiter=RateLimiter(lambda: 0.0))
    s.handle(
        {
            "jsonrpc": "2.0",
            "id": 0,
            "method": "initialize",
            "params": {"protocolVersion": "2025-06-18"},
        }
    )

    def call(name, **args):
        msg = {"jsonrpc": "2.0", "id": 1, "method": "tools/call"}
        return s.handle({**msg, "params": {"name": name, "arguments": args}})["result"]

    assert not call("memory_write", collection="m", id="a", vector=[1.0, 0, 0, 0])["isError"]
    res = call("memory_promote", collection="m", id="a", from_scope="user:s", to_scope="shared")
    assert res["isError"] and res["structuredContent"]["error"] == "RateLimited"  # was a free write
    db.close()


def test_a_correction_answers_even_if_it_is_erased_at_once(coll, monkeypatch):
    owner = ScopedCollection(coll, OWNER)
    owner.upsert_many([{"id": "old", "vector": vec(1), "text": "t"}])
    real_get, fired = coll.get, []

    def get(engine_id, **kw):  # fires once the correction exists: the read that answers the caller
        if engine_id == "user:o\x1fnew" and not fired and real_get(engine_id) is not None:
            fired.append(_in_thread(lambda: owner.erase(["new"])))
        return real_get(engine_id, **kw)

    monkeypatch.setattr(coll, "get", get)
    hit = owner.supersede("old", {"id": "new", "vector": vec(2), "text": "u"})  # was AssertionError
    assert hit.id == "new"
    fired[0][0].join(5)
