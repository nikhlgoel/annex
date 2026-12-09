# ruff: noqa
"""Schema-driven fuzz of the whole HTTP API: every route, every body field, hostile values; a 5xx or a hang is a bug."""
import copy, json, random, sys, tempfile, pathlib, time
import numpy as np
from fastapi.testclient import TestClient
from annex import Database
from annex.server.app import create_app

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
random.seed(seed)
tmp = pathlib.Path(tempfile.mkdtemp())
from annex.authority import Authority, Principal, hash_key
PR = [Principal("alice", write=("user:alice",), read=("user:alice", "shared")), Principal("mallory", write=("user:mallory",), read=("user:mallory",)),
      Principal("curator", write=("shared",), read=("user:*", "shared"), promote=("shared",)), Principal("root", admin=True), Principal("peer", cluster=True)]
MODE = sys.argv[2] if len(sys.argv) > 2 else "open"
app = create_app(Database(tmp / "srv"), authority=Authority([(p, hash_key(f"key-{p.id}")) for p in PR])) if MODE != "open" else create_app(Database(tmp / "srv"))
WHO = sys.argv[3] if len(sys.argv) > 3 else "root"
HDR = {"Authorization": f"Bearer key-{WHO}"} if MODE != "open" else {}
HOSTILE = [None, [], {}, "", "x" * 3000, "../..", "%2e%2e", "a\x00b", "ü" * 50, -1, 0, 1, 2**63, 10**30, 1e308, -1e308, True, False,
           [[1, 2], [3]], {"a": {"b": [1]}}, {"$or": []}, {"$and": [{"$or": []}]}, {"$regex": "(a+)+$"}, "NaN", [None]]
bad = []
n_req = 0

def resolve(schema, spec):
    if "$ref" in schema:
        return resolve(spec["components"]["schemas"][schema["$ref"].split("/")[-1]], spec)
    return schema

def example(schema, spec, depth=0):
    schema = resolve(schema, spec)
    if "anyOf" in schema:
        for s in schema["anyOf"]:
            if s.get("type") != "null": return example(s, spec, depth)
        return None
    t = schema.get("type")
    if t == "object" or "properties" in schema:
        return {k: example(v, spec, depth + 1) for k, v in schema.get("properties", {}).items() if k in schema.get("required", [])} if depth < 4 else {}
    if t == "array": return [example(schema.get("items", {}), spec, depth + 1)] if depth < 4 else []
    if t == "integer": return max(schema.get("minimum", 1), 1)
    if t == "number": return 0.5
    if t == "boolean": return False
    if t == "string": return "d0" if "id" in str(schema.get("title", "")).lower() else "x"
    return None

with TestClient(app, raise_server_exceptions=False, base_url="http://localhost", client=("127.0.0.1", 50000), headers=HDR) as c:
    if MODE != "open":
        from fastapi.testclient import TestClient as _T
        adm = _T(app, base_url="http://localhost", client=("127.0.0.1", 50000), headers={"Authorization": "Bearer key-root"})
        adm.post("/v1/collections", json={"name": "docs", "dim": 4, "metric": "l2", "index": "flat"})
        for sc in ("user:alice", "shared"):
            adm.post("/v1/collections/docs/documents", json={"documents": [{"id": f"{sc}-{i}", "vector": [1, 0, 0, i / 10], "scope": sc, "metadata": {"g": i}} for i in range(5)]})
    else:
        c.post("/v1/collections", json={"name": "docs", "dim": 4, "metric": "l2", "index": "flat"})
    rng = np.random.default_rng(seed)
    c.post("/v1/collections/docs/documents", json={"documents": [{"id": f"d{i}", "vector": rng.normal(size=4).tolist(), "metadata": {"g": i % 3}, "text": f"t {i}"} for i in range(30)]})
    spec = app.openapi()
    for path, ops in spec["paths"].items():
        for method, op in ops.items():
            url_base = path.replace("{name}", "docs").replace("{node_id}", "n1").replace("{doc_id}", "d0").replace("{id}", "d0")
            body_schema = op.get("requestBody", {}).get("content", {}).get("application/json", {}).get("schema")
            base = example(body_schema, spec) if body_schema else None
            variants = []
            if body_schema and isinstance(base, dict):
                props = resolve(body_schema, spec).get("properties", {})
                fields = list(props) or list(base)
                for f in fields:
                    for h in random.sample(HOSTILE, 10):
                        b = copy.deepcopy(base); b[f] = h; variants.append((f"{f}={str(h)[:30]!r}", b))
            elif body_schema:
                variants = [(str(h)[:30], h) for h in HOSTILE]
            else:
                variants = [("", None)]
            # hostile path parameters too
            paths = [url_base]
            if "{" in path:
                for h in ("..", "%2e%2e", "a%00b", "x" * 5000, "ü", "%", "a/b", "."):
                    paths.append(path.replace("{name}", h).replace("{node_id}", h).replace("{doc_id}", h).replace("{id}", h))
            for u in paths:
                for label, b in variants:
                    n_req += 1
                    t = time.time()
                    try:
                        r = c.request(method.upper(), u, json=b) if b is not None else c.request(method.upper(), u)
                    except Exception as e:  # noqa
                        bad.append((method, u[:60], label, f"client exception {type(e).__name__}: {str(e)[:80]}")); continue
                    dt = time.time() - t
                    if r.status_code >= 500 or dt > 5:
                        bad.append((method, u[:60], label, r.status_code, f"{dt:.1f}s", r.text[:100]))
print("seed", seed, "requests", n_req, "problems", len(bad))
seen = set()
for b in bad:
    key = (b[0], b[1][:40], b[3] if len(b) > 3 else "")
    if key in seen: continue
    seen.add(key); print(" ", b)
