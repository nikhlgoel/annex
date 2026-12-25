"""tools/verify_certificate.py: a verifier that shares no code with ANNEX, run as its own process."""

from __future__ import annotations

import ast
import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from annex import Database

TOOL = Path(__file__).resolve().parent.parent / "tools" / "verify_certificate.py"


def run_tool(tmp_path, bundle) -> subprocess.CompletedProcess:
    path = tmp_path / "bundle.json"
    path.write_text(json.dumps(bundle))
    # -I: no user site, no PYTHONPATH, no current directory on the path: it cannot find ANNEX even by accident
    return subprocess.run(
        [sys.executable, "-I", str(TOOL), str(path)], capture_output=True, text=True, check=False
    )


@pytest.fixture(params=["l2", "cosine", "dot"])
def case(request, tmp_path):
    rng = np.random.default_rng(8)
    db = Database(tmp_path / "db")
    c = db.create_collection("c", 12, metric=request.param, index="flat")
    for i in range(150):
        c.upsert(f"d{i}", rng.standard_normal(12).astype(np.float32), {"g": i % 3})
    q = rng.standard_normal(12).astype(np.float32)
    cert = c.search(q, k=5, filter={"g": {"$ne": 1}}, certify=True).certificate
    yield c, cert, q
    db.close()


def test_the_standalone_verifier_accepts_what_the_engine_certified(case, tmp_path):
    c, cert, q = case
    out = run_tool(tmp_path, c.export_proof_bundle(cert, q))
    assert out.returncode == 0 and "VERIFIED" in out.stdout, out.stdout + out.stderr


def test_it_uses_only_the_standard_library():
    imported = set()
    for node in ast.walk(ast.parse(TOOL.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            imported |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add((node.module or "").split(".")[0])
    allowed = {"__future__", "base64", "hashlib", "json", "math", "re", "struct", "sys"}
    assert imported <= allowed, imported


def test_it_rejects_what_the_in_library_verifier_rejects(case, tmp_path):
    c, cert, q = case
    bundle = c.export_proof_bundle(cert, q)
    mutations = {}
    m = copy.deepcopy(bundle)
    m["certificate"]["hits"][-1] = {
        "id": next(r["id"] for r in m["rows"] if r["id"] not in {h["id"] for h in cert["hits"]}),
        "distance": cert["hits"][-1]["distance"],
    }
    mutations["a farther document swapped in"] = m
    m = copy.deepcopy(bundle)
    m["certificate"]["hits"].pop(1)
    mutations["a hit dropped"] = m
    m = copy.deepcopy(bundle)
    m["certificate"]["hits"] = [m["certificate"]["hits"][0]] * len(m["certificate"]["hits"])
    mutations["the nearest hit repeated"] = m
    m = copy.deepcopy(bundle)
    d = float.fromhex(m["certificate"]["hits"][0]["distance"])
    m["certificate"]["hits"][0]["distance"] = float(np.nextafter(d, np.inf)).hex()
    mutations["one bit in a distance"] = m
    m = copy.deepcopy(bundle)
    m["rows"].pop()
    mutations["a row withheld from the scope"] = m
    m = copy.deepcopy(bundle)
    m["rows"][0]["vector"][0] += 1.0
    mutations["a row's vector altered"] = m
    m = copy.deepcopy(bundle)
    m["query"][0] += 1e-3
    mutations["another query"] = m
    for name, mutated in mutations.items():
        assert run_tool(tmp_path, mutated).returncode == 1, f"accepted: {name}"
    # the same certificate mutations are rejected by the library verifier too
    assert c.verify(mutations["the nearest hit repeated"]["certificate"], q)["ok"] is False


def test_it_fails_cleanly_on_garbage(tmp_path):
    for bundle in (
        {},
        {"certificate": 5, "query": [], "rows": []},
        {"certificate": {"format": "x"}, "query": [1], "rows": []},
    ):
        out = run_tool(tmp_path, bundle)
        assert out.returncode == 1 and "Traceback" not in out.stderr
