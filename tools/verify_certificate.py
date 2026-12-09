#!/usr/bin/env python3
"""Check an ANNEX certificate with nothing but the Python standard library.

    python3 tools/verify_certificate.py bundle.json

``bundle.json`` comes from ``Collection.export_proof_bundle(certificate, vector)``: the certificate, the query, and every row of the
certified scope. This file imports nothing from ANNEX and not even NumPy, so a third party can read it in a few minutes and
run it on a machine that has never seen ANNEX. It does not trust the engine, an index, a planner or a kernel: it recomputes, with the
canonical definition, the distance of **every** row in the scope, and then checks the claim exactly (no tolerance).

The canonical definition (ANNEX `kernel.py`): every value is a float32 widened to a float64 double; the squared L2 distance is the
sequential sum, in index order, of ``(x_i - q_i)**2``; the inner product is the sequential sum of ``x_i * q_i``; the distance is
that sum for L2, ``1 - dot`` for cosine (vectors are normalised when stored) and ``-dot`` for dot. Python floats are IEEE doubles and
a ``for`` loop adds in order, so the standard library computes it bit for bit.

What this checks: the query is the one named; the scope is the one named (a digest of every row's id and birth sequence); every
returned distance is the canonical value; the hits are distinct, in order, and the right number; and no row outside the answer is
nearer than the k-th hit. The certificate commits to the scope's vector values too (a digest of every stored float32), so a bundle whose vectors were
altered, or a row withheld, does not verify. What it takes on trust: that what ANNEX stored is what the application meant to store.

Exit status 0 when every check holds, 1 otherwise.
"""

from __future__ import annotations

import hashlib
import json
import struct
import sys


def canonical(x: list[float], q: list[float], metric: str) -> float:
    s = 0.0
    if metric == "l2":
        for a, b in zip(x, q, strict=True):
            t = a - b
            s += t * t
        return s
    for a, b in zip(x, q, strict=True):
        s += a * b
    return -s if metric == "dot" else 1.0 - s


def scope_digest(pairs: list[tuple[str, int]]) -> str:
    h = hashlib.sha256()
    for doc_id, born in sorted(pairs):
        h.update(repr((doc_id, int(born))).encode())
        h.update(b"\n")
    return h.hexdigest()


def f32_bytes(values: list[float]) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def verify(bundle: dict) -> list[tuple[str, bool, str]]:
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> bool:
        checks.append((name, bool(ok), detail))
        return bool(ok)

    cert, q, rows = bundle["certificate"], [float(v) for v in bundle["query"]], bundle["rows"]
    metric = cert["metric"]
    if not check(
        "format", cert.get("format") == "annex-certificate/1" and cert.get("claim") == "exact_top_k"
    ):
        return checks
    if not check("canonical definition", cert.get("canonical") == "annex-canonical-f64-v1"):
        return checks
    if not check("metric", metric in ("l2", "cosine", "dot")):
        return checks
    check(
        "query is the one named", hashlib.sha256(f32_bytes(q)).hexdigest() == cert["query_sha256"]
    )
    check(
        "scope is the one named",
        scope_digest([(r["id"], r["born"]) for r in rows]) == cert["scope"]["digest"],
    )
    check(
        "scope size",
        len(rows) == cert["scope"]["rows"],
        f"{len(rows)} rows, {cert['scope']['rows']} certified",
    )
    dim = int(cert["dim"])
    if not check(
        "every vector has the certified dimension",
        all(len(r["vector"]) == dim for r in rows) and len(q) == dim,
    ):
        return checks
    packed = hashlib.sha256()
    for r in sorted(rows, key=lambda r: (r["id"], r["born"])):
        packed.update(f32_bytes([float(x) for x in r["vector"]]))
    check(
        "the scope's vectors are the certified ones",
        packed.hexdigest() == cert["scope"]["vectors_sha256"],
    )
    hits = cert["hits"]
    check("count", len(hits) == min(int(cert["k"]), len(rows)))
    if not check("hits are distinct", len({h["id"] for h in hits}) == len(hits)):
        return checks

    dist = {
        r["id"]: canonical([float(v) for v in r["vector"]], q, metric) for r in rows
    }  # every row, by the definition
    if not check("hits are in the scope", all(h["id"] in dist for h in hits)):
        return checks
    check(
        "returned distances are the canonical values",
        all(float(dist[h["id"]]).hex() == h["distance"] for h in hits),
    )
    ds = [dist[h["id"]] for h in hits]
    check("order", all(ds[i] <= ds[i + 1] for i in range(len(ds) - 1)))
    if hits:
        kth = ds[-1]
        got = {h["id"] for h in hits}
        nearer = [i for i, d in dist.items() if i not in got and d < kth]
        check(
            "no row outside the answer is nearer than the k-th hit",
            not nearer,
            f"{len(nearer)} nearer, first: {nearer[:1]}",
        )
    return checks


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    with open(argv[1], encoding="utf-8") as fh:
        bundle = json.load(fh)
    try:
        checks = verify(bundle)
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        print(f"FAIL  the bundle is malformed: {type(exc).__name__}: {exc}")
        return 1
    for name, ok, detail in checks:
        print(
            ("ok    " if ok else "FAIL  ") + name + (f"  ({detail})" if detail and not ok else "")
        )
    good = all(ok for _, ok, _ in checks)
    print("VERIFIED" if good else "NOT VERIFIED")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
