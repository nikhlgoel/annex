#!/usr/bin/env python3
"""Check an ANNEX certificate with nothing but the Python standard library.

    python3 tools/verify_certificate.py bundle.json [--trust PUBLIC_KEY_HEX ...]

``bundle.json`` comes from ``Collection.export_proof_bundle(certificate, vector)``: the certificate, the query, and every row of the
certified scope. This file imports nothing from ANNEX and not even NumPy, so a third party can read it in a few minutes and
run it on a machine that has never seen ANNEX. It does not trust the engine, an index, a planner or a kernel: it recomputes, with the
canonical definition, the distance of **every** row in the scope, and then checks the claim exactly (no tolerance).

The canonical definition (ANNEX `kernel.py`): every value is a float32 widened to a float64 double; the squared L2 distance is the
sequential sum, in index order, of ``(x_i - q_i)**2``; the inner product is the sequential sum of ``x_i * q_i``; the distance is
that sum for L2, ``1 - dot`` for cosine (vectors are normalised when stored) and ``-dot`` for dot. Python floats are IEEE doubles and
a ``for`` loop adds in order, so the standard library computes it bit for bit.

The scope digest names the certified rows. For ``"format": "annex-certificate/2"`` it is SHA-256 of the ASCII bytes
``annex-scope-digest/2\n`` followed, for each row in sorted order of ``(id, birth)`` (ids compared by code point), by the
length of the id's UTF-8 form as 8 little-endian bytes, that UTF-8 form, and the birth sequence as 8 little-endian bytes.
``annex-certificate/1`` hashed Python's ``repr((id, birth))`` and a newline per row instead. ``repr`` escapes the characters
the running Python's Unicode tables do not know, so a version 1 certificate whose ids hold a newly added character verifies
only on a Python whose tables agree with the issuer's. The two formats are otherwise the same, both are accepted, and a
hybrid claim's dense stage has the format of the claim.

What this checks: the query is the one named; the scope is the one named (that digest); every
returned distance is the canonical value; the hits are distinct, in order, and the right number; and no row outside the answer is
nearer than the k-th hit, or as near and first by the tie rule: equal distances (and equal text scores) keep insertion order, the
lower birth sequence first. The certificate commits to the scope's vector values too (a digest of every stored float32), so a bundle whose vectors were
altered, or a row withheld, does not verify. Every bundle has always carried the birth sequences, under the scope digest, so old bundles get the same check.

What it takes on trust, because only the database can say it: that what ANNEX stored is what the application meant to store; that
the rows named are the ones the certificate's filter selects (a bundle has no metadata); that no row was already deleted at the
snapshot; that the snapshot had been reached; and, for a text-only claim, the collection's metric and dimension, which nothing
in the answer rests on. ``Collection.verify`` checks all but the first; a signature (below) says who vouches for them.

A vector in a bundle is a list of numbers, or a string: base64 of its little-endian float32 bytes (``compact=True``). Either way
the arithmetic runs on the float32 values the digest covers, never on a number a bundle spells more precisely.

A hybrid (text) claim, ``"claim": "exact_hybrid"``, is checked the same way: the bundle then also carries every document of the corpus
with its text. This file re-implements the analyzer (``annex-tok-v2``: lowercase and word characters from tables frozen from Unicode 16.0.0, a stop list, a light suffix stripper)
and BM25 (``annex-bm25-v1``, ``k1 = 1.2``, ``b = 0.75``, ``idf = ln(1 + (N - df + 0.5) / (df + 0.5))``, terms added in query
order), recomputes the score of every candidate document from its text, and checks the lexical top-F against it: exactly when the
claimed scores are the recomputed ones bit for bit (the engine computes the same expression in the same order), otherwise within a
few dozen ulps, since ``math.log`` may differ by an ulp between C libraries. Even then the claimed scores must be in order, and rows
that differ in nothing a score depends on must have one score and keep the tie rule. It checks the dense stage as above, and recomputes the fusion
(reciprocal rank, ``w / (K + rank + 1)``, summed dense first then lexical, stable sort by descending score) exactly. The analyzer does not depend on the Python that runs this file: its word characters and lower-casing are the tables in this file, frozen from Unicode 16.0.0 (spec/TOKENIZER.md).

Signatures. A certificate may carry an Ed25519 signature (``annex-certificate-signature/1``: the canonical JSON of the certificate
without its ``signature`` member, ASCII, sorted keys, no spaces, behind a fixed domain prefix). It is checked here with a pure
Python Ed25519 (RFC 8032). A signature by a key the certificate itself names proves only that it was not altered; to prove who
issued it, pass the issuer's public key with ``--trust``: any other key, and an unsigned certificate, then fail.

Exit status 0 when every check holds, 1 otherwise.
"""

# ruff: noqa: SIM905  (the stop list is written as one string on purpose: it is easier to read and to port)
from __future__ import annotations

import base64
import hashlib
import json
import math
import re
import struct
import sys


def canonical(x: tuple[float, ...], q: tuple[float, ...], metric: str) -> float:
    s = 0.0
    if metric == "l2":
        for a, b in zip(x, q, strict=True):
            t = a - b
            s += t * t
        return s
    for a, b in zip(x, q, strict=True):
        s += a * b
    return -s if metric == "dot" else 1.0 - s


def count_field(value, name: str, least: int = 0) -> int:
    """An integer field, exactly as JSON gives it: not a string, a float or a boolean."""
    if type(value) is not int or value < least:
        raise TypeError(f"{name} must be an integer of at least {least}, got {value!r}")
    return value


def number_field(value, name: str) -> float:
    """A finite, non-negative JSON number (``rrf_k``, a weight), not a string or a boolean."""
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise TypeError(f"{name} must be a finite, non-negative number, got {value!r}")
    return float(value)


FORMAT_1, FORMAT_2 = "annex-certificate/1", "annex-certificate/2"


def scope_digest(pairs: list[tuple[str, int]], fmt: str = FORMAT_2) -> str:
    h = hashlib.sha256(b"" if fmt == FORMAT_1 else b"annex-scope-digest/2\n")
    for doc_id, born in sorted(pairs):
        if fmt == FORMAT_1:
            h.update(repr((doc_id, int(born))).encode() + b"\n")
            continue
        raw = doc_id.encode("utf-8")
        h.update(len(raw).to_bytes(8, "little") + raw + born.to_bytes(8, "little"))
    return h.hexdigest()


def f32_bytes(vector) -> bytes:
    """The little-endian float32 bytes of a vector of the bundle: what the digests cover."""
    if type(vector) is str:
        return base64.b64decode(vector, validate=True)
    if type(vector) is not list:
        raise TypeError(
            f"a vector must be a list of numbers or base64, not {type(vector).__name__}"
        )
    try:
        return struct.pack(f"<{len(vector)}f", *vector)
    except struct.error as exc:
        raise ValueError(f"a vector holds something that is not a number: {exc}") from exc


def f32_values(raw: bytes) -> tuple[float, ...]:
    return struct.unpack(f"<{len(raw) // 4}f", raw)


def ids_digest(rows: list[dict]) -> str:
    """Digest of the ids in the order given, each framed by its length."""
    h = hashlib.sha256()
    for r in rows:
        raw = r["id"].encode("utf-8")
        h.update(len(raw).to_bytes(8, "little"))
        h.update(raw)
    return h.hexdigest()


def births(rows: list[dict]) -> dict[str, int]:
    """Birth sequence of every row by id: the tie rule. One snapshot sees an id once; a bundle that repeats one could hide
    a row behind it."""
    found: dict[str, int] = {}
    for r in rows:
        if type(r["id"]) is not str or r["id"] in found:
            raise ValueError(f"row ids must be distinct strings, got {r['id']!r} (again)")
        found[r["id"]] = count_field(r["born"], "born")
    return found


def verify_dense(bundle: dict) -> list[tuple[str, bool, str]]:
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> bool:
        checks.append((name, bool(ok), detail))
        return bool(ok)

    cert, rows = bundle["certificate"], bundle["rows"]
    metric = cert["metric"]
    if not check(
        "format",
        cert.get("format") in (FORMAT_1, FORMAT_2) and cert.get("claim") == "exact_top_k",
    ):
        return checks
    if not check("canonical definition", cert.get("canonical") == "annex-canonical-f64-v1"):
        return checks
    if not check("metric", metric in ("l2", "cosine", "dot")):
        return checks
    dim = count_field(cert["dim"], "dim", 1)
    k = count_field(cert["k"], "k", 1)
    snapshot = count_field(cert["snapshot"], "snapshot")
    certified_rows = count_field(cert["scope"]["rows"], "scope.rows")
    check("the filter is stated", "filter" in cert)  # null when there was none, never absent
    q_raw = f32_bytes(bundle["query"])
    check("query is the one named", hashlib.sha256(q_raw).hexdigest() == cert["query_sha256"])
    born = births(rows)
    check(
        "scope is the one named",
        scope_digest([(r["id"], r["born"]) for r in rows], cert["format"])
        == cert["scope"]["digest"],
    )
    check(
        "scope size",
        len(rows) == certified_rows,
        f"{len(rows)} rows, {certified_rows} certified",
    )
    numbering = cert.get("numbering")
    if not check("numbering", numbering in (None, "scope")):
        return checks
    if numbering is None:
        # (only a signature pins how a claim is numbered; this catches the field alone being taken out)
        check("numbering is stated", "order_sha256" not in cert["scope"])
        check("every row was written by the snapshot", all(b <= snapshot for b in born.values()))
    else:
        # a row's number is then its scope's own and the snapshot is a name: neither orders rows. The certificate
        # signs the insertion order, and the bundle lists the rows in it
        check(
            "insertion order is the certified one",
            ids_digest(rows) == cert["scope"]["order_sha256"],
        )
        born = {r["id"]: i for i, r in enumerate(rows)}
    stored = {r["id"]: f32_bytes(r["vector"]) for r in rows}
    if not check(
        "every vector has the certified dimension",
        all(len(raw) == 4 * dim for raw in stored.values()) and len(q_raw) == 4 * dim,
    ):
        return checks
    packed = hashlib.sha256()
    for doc_id in sorted(stored):
        packed.update(stored[doc_id])
    check(
        "the scope's vectors are the certified ones",
        packed.hexdigest() == cert["scope"]["vectors_sha256"],
    )
    hits = cert["hits"]
    check("count", len(hits) == min(k, len(rows)) == count_field(cert["returned"], "returned"))
    if not check("hits are distinct", len({h["id"] for h in hits}) == len(hits)):
        return checks

    q = f32_values(q_raw)
    dist = {d: canonical(f32_values(raw), q, metric) for d, raw in stored.items()}  # every row
    if not check("every distance is a number", all(math.isfinite(d) for d in dist.values())):
        return checks
    if not check("hits are in the scope", all(h["id"] in dist for h in hits)):
        return checks
    check(
        "returned distances are the canonical values",
        all(float(dist[h["id"]]).hex() == h["distance"] for h in hits),
    )
    # equal distances keep insertion order: the lower birth sequence first
    ranked = [(dist[h["id"]], born[h["id"]]) for h in hits]
    check("order", all(ranked[i] < ranked[i + 1] for i in range(len(ranked) - 1)))
    if hits:
        got = {h["id"] for h in hits}
        nearer = [i for i, d in dist.items() if i not in got and (d, born[i]) < ranked[-1]]
        check(
            "no row outside the answer is nearer than the k-th hit",
            not nearer,
            f"{len(nearer)} nearer (or as near and first by the tie rule), first: {nearer[:1]}",
        )
    return checks


# ---- the text stage -----------------------------------------------------------------------------

# BEGIN GENERATED: tokenizer tables (tools/gen_tokenizer_tables.py)
# fmt: off
UNICODE_VERSION = '16.0.0'
WORD_RANGES = (
    (0x30, 0x39), (0x41, 0x5a), (0x61, 0x7a), (0xaa, 0xaa), (0xb2, 0xb3), (0xb5, 0xb5),
    (0xb9, 0xba), (0xbc, 0xbe), (0xc0, 0xd6), (0xd8, 0xf6), (0xf8, 0x2c1), (0x2c6, 0x2d1),
    (0x2e0, 0x2e4), (0x2ec, 0x2ec), (0x2ee, 0x2ee), (0x370, 0x374), (0x376, 0x377), (0x37a, 0x37d),
    (0x37f, 0x37f), (0x386, 0x386), (0x388, 0x38a), (0x38c, 0x38c), (0x38e, 0x3a1), (0x3a3, 0x3f5),
    (0x3f7, 0x481), (0x48a, 0x52f), (0x531, 0x556), (0x559, 0x559), (0x560, 0x588), (0x5d0, 0x5ea),
    (0x5ef, 0x5f2), (0x620, 0x64a), (0x660, 0x669), (0x66e, 0x66f), (0x671, 0x6d3), (0x6d5, 0x6d5),
    (0x6e5, 0x6e6), (0x6ee, 0x6fc), (0x6ff, 0x6ff), (0x710, 0x710), (0x712, 0x72f), (0x74d, 0x7a5),
    (0x7b1, 0x7b1), (0x7c0, 0x7ea), (0x7f4, 0x7f5), (0x7fa, 0x7fa), (0x800, 0x815), (0x81a, 0x81a),
    (0x824, 0x824), (0x828, 0x828), (0x840, 0x858), (0x860, 0x86a), (0x870, 0x887), (0x889, 0x88e),
    (0x8a0, 0x8c9), (0x904, 0x939), (0x93d, 0x93d), (0x950, 0x950), (0x958, 0x961), (0x966, 0x96f),
    (0x971, 0x980), (0x985, 0x98c), (0x98f, 0x990), (0x993, 0x9a8), (0x9aa, 0x9b0), (0x9b2, 0x9b2),
    (0x9b6, 0x9b9), (0x9bd, 0x9bd), (0x9ce, 0x9ce), (0x9dc, 0x9dd), (0x9df, 0x9e1), (0x9e6, 0x9f1),
    (0x9f4, 0x9f9), (0x9fc, 0x9fc), (0xa05, 0xa0a), (0xa0f, 0xa10), (0xa13, 0xa28), (0xa2a, 0xa30),
    (0xa32, 0xa33), (0xa35, 0xa36), (0xa38, 0xa39), (0xa59, 0xa5c), (0xa5e, 0xa5e), (0xa66, 0xa6f),
    (0xa72, 0xa74), (0xa85, 0xa8d), (0xa8f, 0xa91), (0xa93, 0xaa8), (0xaaa, 0xab0), (0xab2, 0xab3),
    (0xab5, 0xab9), (0xabd, 0xabd), (0xad0, 0xad0), (0xae0, 0xae1), (0xae6, 0xaef), (0xaf9, 0xaf9),
    (0xb05, 0xb0c), (0xb0f, 0xb10), (0xb13, 0xb28), (0xb2a, 0xb30), (0xb32, 0xb33), (0xb35, 0xb39),
    (0xb3d, 0xb3d), (0xb5c, 0xb5d), (0xb5f, 0xb61), (0xb66, 0xb6f), (0xb71, 0xb77), (0xb83, 0xb83),
    (0xb85, 0xb8a), (0xb8e, 0xb90), (0xb92, 0xb95), (0xb99, 0xb9a), (0xb9c, 0xb9c), (0xb9e, 0xb9f),
    (0xba3, 0xba4), (0xba8, 0xbaa), (0xbae, 0xbb9), (0xbd0, 0xbd0), (0xbe6, 0xbf2), (0xc05, 0xc0c),
    (0xc0e, 0xc10), (0xc12, 0xc28), (0xc2a, 0xc39), (0xc3d, 0xc3d), (0xc58, 0xc5a), (0xc5d, 0xc5d),
    (0xc60, 0xc61), (0xc66, 0xc6f), (0xc78, 0xc7e), (0xc80, 0xc80), (0xc85, 0xc8c), (0xc8e, 0xc90),
    (0xc92, 0xca8), (0xcaa, 0xcb3), (0xcb5, 0xcb9), (0xcbd, 0xcbd), (0xcdd, 0xcde), (0xce0, 0xce1),
    (0xce6, 0xcef), (0xcf1, 0xcf2), (0xd04, 0xd0c), (0xd0e, 0xd10), (0xd12, 0xd3a), (0xd3d, 0xd3d),
    (0xd4e, 0xd4e), (0xd54, 0xd56), (0xd58, 0xd61), (0xd66, 0xd78), (0xd7a, 0xd7f), (0xd85, 0xd96),
    (0xd9a, 0xdb1), (0xdb3, 0xdbb), (0xdbd, 0xdbd), (0xdc0, 0xdc6), (0xde6, 0xdef), (0xe01, 0xe30),
    (0xe32, 0xe33), (0xe40, 0xe46), (0xe50, 0xe59), (0xe81, 0xe82), (0xe84, 0xe84), (0xe86, 0xe8a),
    (0xe8c, 0xea3), (0xea5, 0xea5), (0xea7, 0xeb0), (0xeb2, 0xeb3), (0xebd, 0xebd), (0xec0, 0xec4),
    (0xec6, 0xec6), (0xed0, 0xed9), (0xedc, 0xedf), (0xf00, 0xf00), (0xf20, 0xf33), (0xf40, 0xf47),
    (0xf49, 0xf6c), (0xf88, 0xf8c), (0x1000, 0x102a), (0x103f, 0x1049), (0x1050, 0x1055), (0x105a, 0x105d),
    (0x1061, 0x1061), (0x1065, 0x1066), (0x106e, 0x1070), (0x1075, 0x1081), (0x108e, 0x108e), (0x1090, 0x1099),
    (0x10a0, 0x10c5), (0x10c7, 0x10c7), (0x10cd, 0x10cd), (0x10d0, 0x10fa), (0x10fc, 0x1248), (0x124a, 0x124d),
    (0x1250, 0x1256), (0x1258, 0x1258), (0x125a, 0x125d), (0x1260, 0x1288), (0x128a, 0x128d), (0x1290, 0x12b0),
    (0x12b2, 0x12b5), (0x12b8, 0x12be), (0x12c0, 0x12c0), (0x12c2, 0x12c5), (0x12c8, 0x12d6), (0x12d8, 0x1310),
    (0x1312, 0x1315), (0x1318, 0x135a), (0x1369, 0x137c), (0x1380, 0x138f), (0x13a0, 0x13f5), (0x13f8, 0x13fd),
    (0x1401, 0x166c), (0x166f, 0x167f), (0x1681, 0x169a), (0x16a0, 0x16ea), (0x16ee, 0x16f8), (0x1700, 0x1711),
    (0x171f, 0x1731), (0x1740, 0x1751), (0x1760, 0x176c), (0x176e, 0x1770), (0x1780, 0x17b3), (0x17d7, 0x17d7),
    (0x17dc, 0x17dc), (0x17e0, 0x17e9), (0x17f0, 0x17f9), (0x1810, 0x1819), (0x1820, 0x1878), (0x1880, 0x1884),
    (0x1887, 0x18a8), (0x18aa, 0x18aa), (0x18b0, 0x18f5), (0x1900, 0x191e), (0x1946, 0x196d), (0x1970, 0x1974),
    (0x1980, 0x19ab), (0x19b0, 0x19c9), (0x19d0, 0x19da), (0x1a00, 0x1a16), (0x1a20, 0x1a54), (0x1a80, 0x1a89),
    (0x1a90, 0x1a99), (0x1aa7, 0x1aa7), (0x1b05, 0x1b33), (0x1b45, 0x1b4c), (0x1b50, 0x1b59), (0x1b83, 0x1ba0),
    (0x1bae, 0x1be5), (0x1c00, 0x1c23), (0x1c40, 0x1c49), (0x1c4d, 0x1c7d), (0x1c80, 0x1c8a), (0x1c90, 0x1cba),
    (0x1cbd, 0x1cbf), (0x1ce9, 0x1cec), (0x1cee, 0x1cf3), (0x1cf5, 0x1cf6), (0x1cfa, 0x1cfa), (0x1d00, 0x1dbf),
    (0x1e00, 0x1f15), (0x1f18, 0x1f1d), (0x1f20, 0x1f45), (0x1f48, 0x1f4d), (0x1f50, 0x1f57), (0x1f59, 0x1f59),
    (0x1f5b, 0x1f5b), (0x1f5d, 0x1f5d), (0x1f5f, 0x1f7d), (0x1f80, 0x1fb4), (0x1fb6, 0x1fbc), (0x1fbe, 0x1fbe),
    (0x1fc2, 0x1fc4), (0x1fc6, 0x1fcc), (0x1fd0, 0x1fd3), (0x1fd6, 0x1fdb), (0x1fe0, 0x1fec), (0x1ff2, 0x1ff4),
    (0x1ff6, 0x1ffc), (0x2070, 0x2071), (0x2074, 0x2079), (0x207f, 0x2089), (0x2090, 0x209c), (0x2102, 0x2102),
    (0x2107, 0x2107), (0x210a, 0x2113), (0x2115, 0x2115), (0x2119, 0x211d), (0x2124, 0x2124), (0x2126, 0x2126),
    (0x2128, 0x2128), (0x212a, 0x212d), (0x212f, 0x2139), (0x213c, 0x213f), (0x2145, 0x2149), (0x214e, 0x214e),
    (0x2150, 0x2189), (0x2460, 0x249b), (0x24ea, 0x24ff), (0x2776, 0x2793), (0x2c00, 0x2ce4), (0x2ceb, 0x2cee),
    (0x2cf2, 0x2cf3), (0x2cfd, 0x2cfd), (0x2d00, 0x2d25), (0x2d27, 0x2d27), (0x2d2d, 0x2d2d), (0x2d30, 0x2d67),
    (0x2d6f, 0x2d6f), (0x2d80, 0x2d96), (0x2da0, 0x2da6), (0x2da8, 0x2dae), (0x2db0, 0x2db6), (0x2db8, 0x2dbe),
    (0x2dc0, 0x2dc6), (0x2dc8, 0x2dce), (0x2dd0, 0x2dd6), (0x2dd8, 0x2dde), (0x2e2f, 0x2e2f), (0x3005, 0x3007),
    (0x3021, 0x3029), (0x3031, 0x3035), (0x3038, 0x303c), (0x3041, 0x3096), (0x309d, 0x309f), (0x30a1, 0x30fa),
    (0x30fc, 0x30ff), (0x3105, 0x312f), (0x3131, 0x318e), (0x3192, 0x3195), (0x31a0, 0x31bf), (0x31f0, 0x31ff),
    (0x3220, 0x3229), (0x3248, 0x324f), (0x3251, 0x325f), (0x3280, 0x3289), (0x32b1, 0x32bf), (0x3400, 0x4dbf),
    (0x4e00, 0xa48c), (0xa4d0, 0xa4fd), (0xa500, 0xa60c), (0xa610, 0xa62b), (0xa640, 0xa66e), (0xa67f, 0xa69d),
    (0xa6a0, 0xa6ef), (0xa717, 0xa71f), (0xa722, 0xa788), (0xa78b, 0xa7cd), (0xa7d0, 0xa7d1), (0xa7d3, 0xa7d3),
    (0xa7d5, 0xa7dc), (0xa7f2, 0xa801), (0xa803, 0xa805), (0xa807, 0xa80a), (0xa80c, 0xa822), (0xa830, 0xa835),
    (0xa840, 0xa873), (0xa882, 0xa8b3), (0xa8d0, 0xa8d9), (0xa8f2, 0xa8f7), (0xa8fb, 0xa8fb), (0xa8fd, 0xa8fe),
    (0xa900, 0xa925), (0xa930, 0xa946), (0xa960, 0xa97c), (0xa984, 0xa9b2), (0xa9cf, 0xa9d9), (0xa9e0, 0xa9e4),
    (0xa9e6, 0xa9fe), (0xaa00, 0xaa28), (0xaa40, 0xaa42), (0xaa44, 0xaa4b), (0xaa50, 0xaa59), (0xaa60, 0xaa76),
    (0xaa7a, 0xaa7a), (0xaa7e, 0xaaaf), (0xaab1, 0xaab1), (0xaab5, 0xaab6), (0xaab9, 0xaabd), (0xaac0, 0xaac0),
    (0xaac2, 0xaac2), (0xaadb, 0xaadd), (0xaae0, 0xaaea), (0xaaf2, 0xaaf4), (0xab01, 0xab06), (0xab09, 0xab0e),
    (0xab11, 0xab16), (0xab20, 0xab26), (0xab28, 0xab2e), (0xab30, 0xab5a), (0xab5c, 0xab69), (0xab70, 0xabe2),
    (0xabf0, 0xabf9), (0xac00, 0xd7a3), (0xd7b0, 0xd7c6), (0xd7cb, 0xd7fb), (0xf900, 0xfa6d), (0xfa70, 0xfad9),
    (0xfb00, 0xfb06), (0xfb13, 0xfb17), (0xfb1d, 0xfb1d), (0xfb1f, 0xfb28), (0xfb2a, 0xfb36), (0xfb38, 0xfb3c),
    (0xfb3e, 0xfb3e), (0xfb40, 0xfb41), (0xfb43, 0xfb44), (0xfb46, 0xfbb1), (0xfbd3, 0xfd3d), (0xfd50, 0xfd8f),
    (0xfd92, 0xfdc7), (0xfdf0, 0xfdfb), (0xfe70, 0xfe74), (0xfe76, 0xfefc), (0xff10, 0xff19), (0xff21, 0xff3a),
    (0xff41, 0xff5a), (0xff66, 0xffbe), (0xffc2, 0xffc7), (0xffca, 0xffcf), (0xffd2, 0xffd7), (0xffda, 0xffdc),
    (0x10000, 0x1000b), (0x1000d, 0x10026), (0x10028, 0x1003a), (0x1003c, 0x1003d), (0x1003f, 0x1004d), (0x10050, 0x1005d),
    (0x10080, 0x100fa), (0x10107, 0x10133), (0x10140, 0x10178), (0x1018a, 0x1018b), (0x10280, 0x1029c), (0x102a0, 0x102d0),
    (0x102e1, 0x102fb), (0x10300, 0x10323), (0x1032d, 0x1034a), (0x10350, 0x10375), (0x10380, 0x1039d), (0x103a0, 0x103c3),
    (0x103c8, 0x103cf), (0x103d1, 0x103d5), (0x10400, 0x1049d), (0x104a0, 0x104a9), (0x104b0, 0x104d3), (0x104d8, 0x104fb),
    (0x10500, 0x10527), (0x10530, 0x10563), (0x10570, 0x1057a), (0x1057c, 0x1058a), (0x1058c, 0x10592), (0x10594, 0x10595),
    (0x10597, 0x105a1), (0x105a3, 0x105b1), (0x105b3, 0x105b9), (0x105bb, 0x105bc), (0x105c0, 0x105f3), (0x10600, 0x10736),
    (0x10740, 0x10755), (0x10760, 0x10767), (0x10780, 0x10785), (0x10787, 0x107b0), (0x107b2, 0x107ba), (0x10800, 0x10805),
    (0x10808, 0x10808), (0x1080a, 0x10835), (0x10837, 0x10838), (0x1083c, 0x1083c), (0x1083f, 0x10855), (0x10858, 0x10876),
    (0x10879, 0x1089e), (0x108a7, 0x108af), (0x108e0, 0x108f2), (0x108f4, 0x108f5), (0x108fb, 0x1091b), (0x10920, 0x10939),
    (0x10980, 0x109b7), (0x109bc, 0x109cf), (0x109d2, 0x10a00), (0x10a10, 0x10a13), (0x10a15, 0x10a17), (0x10a19, 0x10a35),
    (0x10a40, 0x10a48), (0x10a60, 0x10a7e), (0x10a80, 0x10a9f), (0x10ac0, 0x10ac7), (0x10ac9, 0x10ae4), (0x10aeb, 0x10aef),
    (0x10b00, 0x10b35), (0x10b40, 0x10b55), (0x10b58, 0x10b72), (0x10b78, 0x10b91), (0x10ba9, 0x10baf), (0x10c00, 0x10c48),
    (0x10c80, 0x10cb2), (0x10cc0, 0x10cf2), (0x10cfa, 0x10d23), (0x10d30, 0x10d39), (0x10d40, 0x10d65), (0x10d6f, 0x10d85),
    (0x10e60, 0x10e7e), (0x10e80, 0x10ea9), (0x10eb0, 0x10eb1), (0x10ec2, 0x10ec4), (0x10f00, 0x10f27), (0x10f30, 0x10f45),
    (0x10f51, 0x10f54), (0x10f70, 0x10f81), (0x10fb0, 0x10fcb), (0x10fe0, 0x10ff6), (0x11003, 0x11037), (0x11052, 0x1106f),
    (0x11071, 0x11072), (0x11075, 0x11075), (0x11083, 0x110af), (0x110d0, 0x110e8), (0x110f0, 0x110f9), (0x11103, 0x11126),
    (0x11136, 0x1113f), (0x11144, 0x11144), (0x11147, 0x11147), (0x11150, 0x11172), (0x11176, 0x11176), (0x11183, 0x111b2),
    (0x111c1, 0x111c4), (0x111d0, 0x111da), (0x111dc, 0x111dc), (0x111e1, 0x111f4), (0x11200, 0x11211), (0x11213, 0x1122b),
    (0x1123f, 0x11240), (0x11280, 0x11286), (0x11288, 0x11288), (0x1128a, 0x1128d), (0x1128f, 0x1129d), (0x1129f, 0x112a8),
    (0x112b0, 0x112de), (0x112f0, 0x112f9), (0x11305, 0x1130c), (0x1130f, 0x11310), (0x11313, 0x11328), (0x1132a, 0x11330),
    (0x11332, 0x11333), (0x11335, 0x11339), (0x1133d, 0x1133d), (0x11350, 0x11350), (0x1135d, 0x11361), (0x11380, 0x11389),
    (0x1138b, 0x1138b), (0x1138e, 0x1138e), (0x11390, 0x113b5), (0x113b7, 0x113b7), (0x113d1, 0x113d1), (0x113d3, 0x113d3),
    (0x11400, 0x11434), (0x11447, 0x1144a), (0x11450, 0x11459), (0x1145f, 0x11461), (0x11480, 0x114af), (0x114c4, 0x114c5),
    (0x114c7, 0x114c7), (0x114d0, 0x114d9), (0x11580, 0x115ae), (0x115d8, 0x115db), (0x11600, 0x1162f), (0x11644, 0x11644),
    (0x11650, 0x11659), (0x11680, 0x116aa), (0x116b8, 0x116b8), (0x116c0, 0x116c9), (0x116d0, 0x116e3), (0x11700, 0x1171a),
    (0x11730, 0x1173b), (0x11740, 0x11746), (0x11800, 0x1182b), (0x118a0, 0x118f2), (0x118ff, 0x11906), (0x11909, 0x11909),
    (0x1190c, 0x11913), (0x11915, 0x11916), (0x11918, 0x1192f), (0x1193f, 0x1193f), (0x11941, 0x11941), (0x11950, 0x11959),
    (0x119a0, 0x119a7), (0x119aa, 0x119d0), (0x119e1, 0x119e1), (0x119e3, 0x119e3), (0x11a00, 0x11a00), (0x11a0b, 0x11a32),
    (0x11a3a, 0x11a3a), (0x11a50, 0x11a50), (0x11a5c, 0x11a89), (0x11a9d, 0x11a9d), (0x11ab0, 0x11af8), (0x11bc0, 0x11be0),
    (0x11bf0, 0x11bf9), (0x11c00, 0x11c08), (0x11c0a, 0x11c2e), (0x11c40, 0x11c40), (0x11c50, 0x11c6c), (0x11c72, 0x11c8f),
    (0x11d00, 0x11d06), (0x11d08, 0x11d09), (0x11d0b, 0x11d30), (0x11d46, 0x11d46), (0x11d50, 0x11d59), (0x11d60, 0x11d65),
    (0x11d67, 0x11d68), (0x11d6a, 0x11d89), (0x11d98, 0x11d98), (0x11da0, 0x11da9), (0x11ee0, 0x11ef2), (0x11f02, 0x11f02),
    (0x11f04, 0x11f10), (0x11f12, 0x11f33), (0x11f50, 0x11f59), (0x11fb0, 0x11fb0), (0x11fc0, 0x11fd4), (0x12000, 0x12399),
    (0x12400, 0x1246e), (0x12480, 0x12543), (0x12f90, 0x12ff0), (0x13000, 0x1342f), (0x13441, 0x13446), (0x13460, 0x143fa),
    (0x14400, 0x14646), (0x16100, 0x1611d), (0x16130, 0x16139), (0x16800, 0x16a38), (0x16a40, 0x16a5e), (0x16a60, 0x16a69),
    (0x16a70, 0x16abe), (0x16ac0, 0x16ac9), (0x16ad0, 0x16aed), (0x16b00, 0x16b2f), (0x16b40, 0x16b43), (0x16b50, 0x16b59),
    (0x16b5b, 0x16b61), (0x16b63, 0x16b77), (0x16b7d, 0x16b8f), (0x16d40, 0x16d6c), (0x16d70, 0x16d79), (0x16e40, 0x16e96),
    (0x16f00, 0x16f4a), (0x16f50, 0x16f50), (0x16f93, 0x16f9f), (0x16fe0, 0x16fe1), (0x16fe3, 0x16fe3), (0x17000, 0x187f7),
    (0x18800, 0x18cd5), (0x18cff, 0x18d08), (0x1aff0, 0x1aff3), (0x1aff5, 0x1affb), (0x1affd, 0x1affe), (0x1b000, 0x1b122),
    (0x1b132, 0x1b132), (0x1b150, 0x1b152), (0x1b155, 0x1b155), (0x1b164, 0x1b167), (0x1b170, 0x1b2fb), (0x1bc00, 0x1bc6a),
    (0x1bc70, 0x1bc7c), (0x1bc80, 0x1bc88), (0x1bc90, 0x1bc99), (0x1ccf0, 0x1ccf9), (0x1d2c0, 0x1d2d3), (0x1d2e0, 0x1d2f3),
    (0x1d360, 0x1d378), (0x1d400, 0x1d454), (0x1d456, 0x1d49c), (0x1d49e, 0x1d49f), (0x1d4a2, 0x1d4a2), (0x1d4a5, 0x1d4a6),
    (0x1d4a9, 0x1d4ac), (0x1d4ae, 0x1d4b9), (0x1d4bb, 0x1d4bb), (0x1d4bd, 0x1d4c3), (0x1d4c5, 0x1d505), (0x1d507, 0x1d50a),
    (0x1d50d, 0x1d514), (0x1d516, 0x1d51c), (0x1d51e, 0x1d539), (0x1d53b, 0x1d53e), (0x1d540, 0x1d544), (0x1d546, 0x1d546),
    (0x1d54a, 0x1d550), (0x1d552, 0x1d6a5), (0x1d6a8, 0x1d6c0), (0x1d6c2, 0x1d6da), (0x1d6dc, 0x1d6fa), (0x1d6fc, 0x1d714),
    (0x1d716, 0x1d734), (0x1d736, 0x1d74e), (0x1d750, 0x1d76e), (0x1d770, 0x1d788), (0x1d78a, 0x1d7a8), (0x1d7aa, 0x1d7c2),
    (0x1d7c4, 0x1d7cb), (0x1d7ce, 0x1d7ff), (0x1df00, 0x1df1e), (0x1df25, 0x1df2a), (0x1e030, 0x1e06d), (0x1e100, 0x1e12c),
    (0x1e137, 0x1e13d), (0x1e140, 0x1e149), (0x1e14e, 0x1e14e), (0x1e290, 0x1e2ad), (0x1e2c0, 0x1e2eb), (0x1e2f0, 0x1e2f9),
    (0x1e4d0, 0x1e4eb), (0x1e4f0, 0x1e4f9), (0x1e5d0, 0x1e5ed), (0x1e5f0, 0x1e5fa), (0x1e7e0, 0x1e7e6), (0x1e7e8, 0x1e7eb),
    (0x1e7ed, 0x1e7ee), (0x1e7f0, 0x1e7fe), (0x1e800, 0x1e8c4), (0x1e8c7, 0x1e8cf), (0x1e900, 0x1e943), (0x1e94b, 0x1e94b),
    (0x1e950, 0x1e959), (0x1ec71, 0x1ecab), (0x1ecad, 0x1ecaf), (0x1ecb1, 0x1ecb4), (0x1ed01, 0x1ed2d), (0x1ed2f, 0x1ed3d),
    (0x1ee00, 0x1ee03), (0x1ee05, 0x1ee1f), (0x1ee21, 0x1ee22), (0x1ee24, 0x1ee24), (0x1ee27, 0x1ee27), (0x1ee29, 0x1ee32),
    (0x1ee34, 0x1ee37), (0x1ee39, 0x1ee39), (0x1ee3b, 0x1ee3b), (0x1ee42, 0x1ee42), (0x1ee47, 0x1ee47), (0x1ee49, 0x1ee49),
    (0x1ee4b, 0x1ee4b), (0x1ee4d, 0x1ee4f), (0x1ee51, 0x1ee52), (0x1ee54, 0x1ee54), (0x1ee57, 0x1ee57), (0x1ee59, 0x1ee59),
    (0x1ee5b, 0x1ee5b), (0x1ee5d, 0x1ee5d), (0x1ee5f, 0x1ee5f), (0x1ee61, 0x1ee62), (0x1ee64, 0x1ee64), (0x1ee67, 0x1ee6a),
    (0x1ee6c, 0x1ee72), (0x1ee74, 0x1ee77), (0x1ee79, 0x1ee7c), (0x1ee7e, 0x1ee7e), (0x1ee80, 0x1ee89), (0x1ee8b, 0x1ee9b),
    (0x1eea1, 0x1eea3), (0x1eea5, 0x1eea9), (0x1eeab, 0x1eebb), (0x1f100, 0x1f10c), (0x1fbf0, 0x1fbf9), (0x20000, 0x2a6df),
    (0x2a700, 0x2b739), (0x2b740, 0x2b81d), (0x2b820, 0x2cea1), (0x2ceb0, 0x2ebe0), (0x2ebf0, 0x2ee5d), (0x2f800, 0x2fa1d),
    (0x30000, 0x3134a), (0x31350, 0x323af),
)
LOWER = {
    0x41: 'a', 0x42: 'b', 0x43: 'c', 0x44: 'd', 0x45: 'e',
    0x46: 'f', 0x47: 'g', 0x48: 'h', 0x49: 'i', 0x4a: 'j',
    0x4b: 'k', 0x4c: 'l', 0x4d: 'm', 0x4e: 'n', 0x4f: 'o',
    0x50: 'p', 0x51: 'q', 0x52: 'r', 0x53: 's', 0x54: 't',
    0x55: 'u', 0x56: 'v', 0x57: 'w', 0x58: 'x', 0x59: 'y',
    0x5a: 'z', 0xc0: 'à', 0xc1: 'á', 0xc2: 'â', 0xc3: 'ã',
    0xc4: 'ä', 0xc5: 'å', 0xc6: 'æ', 0xc7: 'ç', 0xc8: 'è',
    0xc9: 'é', 0xca: 'ê', 0xcb: 'ë', 0xcc: 'ì', 0xcd: 'í',
    0xce: 'î', 0xcf: 'ï', 0xd0: 'ð', 0xd1: 'ñ', 0xd2: 'ò',
    0xd3: 'ó', 0xd4: 'ô', 0xd5: 'õ', 0xd6: 'ö', 0xd8: 'ø',
    0xd9: 'ù', 0xda: 'ú', 0xdb: 'û', 0xdc: 'ü', 0xdd: 'ý',
    0xde: 'þ', 0x100: 'ā', 0x102: 'ă', 0x104: 'ą', 0x106: 'ć',
    0x108: 'ĉ', 0x10a: 'ċ', 0x10c: 'č', 0x10e: 'ď', 0x110: 'đ',
    0x112: 'ē', 0x114: 'ĕ', 0x116: 'ė', 0x118: 'ę', 0x11a: 'ě',
    0x11c: 'ĝ', 0x11e: 'ğ', 0x120: 'ġ', 0x122: 'ģ', 0x124: 'ĥ',
    0x126: 'ħ', 0x128: 'ĩ', 0x12a: 'ī', 0x12c: 'ĭ', 0x12e: 'į',
    0x130: 'i̇', 0x132: 'ĳ', 0x134: 'ĵ', 0x136: 'ķ', 0x139: 'ĺ',
    0x13b: 'ļ', 0x13d: 'ľ', 0x13f: 'ŀ', 0x141: 'ł', 0x143: 'ń',
    0x145: 'ņ', 0x147: 'ň', 0x14a: 'ŋ', 0x14c: 'ō', 0x14e: 'ŏ',
    0x150: 'ő', 0x152: 'œ', 0x154: 'ŕ', 0x156: 'ŗ', 0x158: 'ř',
    0x15a: 'ś', 0x15c: 'ŝ', 0x15e: 'ş', 0x160: 'š', 0x162: 'ţ',
    0x164: 'ť', 0x166: 'ŧ', 0x168: 'ũ', 0x16a: 'ū', 0x16c: 'ŭ',
    0x16e: 'ů', 0x170: 'ű', 0x172: 'ų', 0x174: 'ŵ', 0x176: 'ŷ',
    0x178: 'ÿ', 0x179: 'ź', 0x17b: 'ż', 0x17d: 'ž', 0x181: 'ɓ',
    0x182: 'ƃ', 0x184: 'ƅ', 0x186: 'ɔ', 0x187: 'ƈ', 0x189: 'ɖ',
    0x18a: 'ɗ', 0x18b: 'ƌ', 0x18e: 'ǝ', 0x18f: 'ə', 0x190: 'ɛ',
    0x191: 'ƒ', 0x193: 'ɠ', 0x194: 'ɣ', 0x196: 'ɩ', 0x197: 'ɨ',
    0x198: 'ƙ', 0x19c: 'ɯ', 0x19d: 'ɲ', 0x19f: 'ɵ', 0x1a0: 'ơ',
    0x1a2: 'ƣ', 0x1a4: 'ƥ', 0x1a6: 'ʀ', 0x1a7: 'ƨ', 0x1a9: 'ʃ',
    0x1ac: 'ƭ', 0x1ae: 'ʈ', 0x1af: 'ư', 0x1b1: 'ʊ', 0x1b2: 'ʋ',
    0x1b3: 'ƴ', 0x1b5: 'ƶ', 0x1b7: 'ʒ', 0x1b8: 'ƹ', 0x1bc: 'ƽ',
    0x1c4: 'ǆ', 0x1c5: 'ǆ', 0x1c7: 'ǉ', 0x1c8: 'ǉ', 0x1ca: 'ǌ',
    0x1cb: 'ǌ', 0x1cd: 'ǎ', 0x1cf: 'ǐ', 0x1d1: 'ǒ', 0x1d3: 'ǔ',
    0x1d5: 'ǖ', 0x1d7: 'ǘ', 0x1d9: 'ǚ', 0x1db: 'ǜ', 0x1de: 'ǟ',
    0x1e0: 'ǡ', 0x1e2: 'ǣ', 0x1e4: 'ǥ', 0x1e6: 'ǧ', 0x1e8: 'ǩ',
    0x1ea: 'ǫ', 0x1ec: 'ǭ', 0x1ee: 'ǯ', 0x1f1: 'ǳ', 0x1f2: 'ǳ',
    0x1f4: 'ǵ', 0x1f6: 'ƕ', 0x1f7: 'ƿ', 0x1f8: 'ǹ', 0x1fa: 'ǻ',
    0x1fc: 'ǽ', 0x1fe: 'ǿ', 0x200: 'ȁ', 0x202: 'ȃ', 0x204: 'ȅ',
    0x206: 'ȇ', 0x208: 'ȉ', 0x20a: 'ȋ', 0x20c: 'ȍ', 0x20e: 'ȏ',
    0x210: 'ȑ', 0x212: 'ȓ', 0x214: 'ȕ', 0x216: 'ȗ', 0x218: 'ș',
    0x21a: 'ț', 0x21c: 'ȝ', 0x21e: 'ȟ', 0x220: 'ƞ', 0x222: 'ȣ',
    0x224: 'ȥ', 0x226: 'ȧ', 0x228: 'ȩ', 0x22a: 'ȫ', 0x22c: 'ȭ',
    0x22e: 'ȯ', 0x230: 'ȱ', 0x232: 'ȳ', 0x23a: 'ⱥ', 0x23b: 'ȼ',
    0x23d: 'ƚ', 0x23e: 'ⱦ', 0x241: 'ɂ', 0x243: 'ƀ', 0x244: 'ʉ',
    0x245: 'ʌ', 0x246: 'ɇ', 0x248: 'ɉ', 0x24a: 'ɋ', 0x24c: 'ɍ',
    0x24e: 'ɏ', 0x370: 'ͱ', 0x372: 'ͳ', 0x376: 'ͷ', 0x37f: 'ϳ',
    0x386: 'ά', 0x388: 'έ', 0x389: 'ή', 0x38a: 'ί', 0x38c: 'ό',
    0x38e: 'ύ', 0x38f: 'ώ', 0x391: 'α', 0x392: 'β', 0x393: 'γ',
    0x394: 'δ', 0x395: 'ε', 0x396: 'ζ', 0x397: 'η', 0x398: 'θ',
    0x399: 'ι', 0x39a: 'κ', 0x39b: 'λ', 0x39c: 'μ', 0x39d: 'ν',
    0x39e: 'ξ', 0x39f: 'ο', 0x3a0: 'π', 0x3a1: 'ρ', 0x3a3: 'σ',
    0x3a4: 'τ', 0x3a5: 'υ', 0x3a6: 'φ', 0x3a7: 'χ', 0x3a8: 'ψ',
    0x3a9: 'ω', 0x3aa: 'ϊ', 0x3ab: 'ϋ', 0x3cf: 'ϗ', 0x3d8: 'ϙ',
    0x3da: 'ϛ', 0x3dc: 'ϝ', 0x3de: 'ϟ', 0x3e0: 'ϡ', 0x3e2: 'ϣ',
    0x3e4: 'ϥ', 0x3e6: 'ϧ', 0x3e8: 'ϩ', 0x3ea: 'ϫ', 0x3ec: 'ϭ',
    0x3ee: 'ϯ', 0x3f4: 'θ', 0x3f7: 'ϸ', 0x3f9: 'ϲ', 0x3fa: 'ϻ',
    0x3fd: 'ͻ', 0x3fe: 'ͼ', 0x3ff: 'ͽ', 0x400: 'ѐ', 0x401: 'ё',
    0x402: 'ђ', 0x403: 'ѓ', 0x404: 'є', 0x405: 'ѕ', 0x406: 'і',
    0x407: 'ї', 0x408: 'ј', 0x409: 'љ', 0x40a: 'њ', 0x40b: 'ћ',
    0x40c: 'ќ', 0x40d: 'ѝ', 0x40e: 'ў', 0x40f: 'џ', 0x410: 'а',
    0x411: 'б', 0x412: 'в', 0x413: 'г', 0x414: 'д', 0x415: 'е',
    0x416: 'ж', 0x417: 'з', 0x418: 'и', 0x419: 'й', 0x41a: 'к',
    0x41b: 'л', 0x41c: 'м', 0x41d: 'н', 0x41e: 'о', 0x41f: 'п',
    0x420: 'р', 0x421: 'с', 0x422: 'т', 0x423: 'у', 0x424: 'ф',
    0x425: 'х', 0x426: 'ц', 0x427: 'ч', 0x428: 'ш', 0x429: 'щ',
    0x42a: 'ъ', 0x42b: 'ы', 0x42c: 'ь', 0x42d: 'э', 0x42e: 'ю',
    0x42f: 'я', 0x460: 'ѡ', 0x462: 'ѣ', 0x464: 'ѥ', 0x466: 'ѧ',
    0x468: 'ѩ', 0x46a: 'ѫ', 0x46c: 'ѭ', 0x46e: 'ѯ', 0x470: 'ѱ',
    0x472: 'ѳ', 0x474: 'ѵ', 0x476: 'ѷ', 0x478: 'ѹ', 0x47a: 'ѻ',
    0x47c: 'ѽ', 0x47e: 'ѿ', 0x480: 'ҁ', 0x48a: 'ҋ', 0x48c: 'ҍ',
    0x48e: 'ҏ', 0x490: 'ґ', 0x492: 'ғ', 0x494: 'ҕ', 0x496: 'җ',
    0x498: 'ҙ', 0x49a: 'қ', 0x49c: 'ҝ', 0x49e: 'ҟ', 0x4a0: 'ҡ',
    0x4a2: 'ң', 0x4a4: 'ҥ', 0x4a6: 'ҧ', 0x4a8: 'ҩ', 0x4aa: 'ҫ',
    0x4ac: 'ҭ', 0x4ae: 'ү', 0x4b0: 'ұ', 0x4b2: 'ҳ', 0x4b4: 'ҵ',
    0x4b6: 'ҷ', 0x4b8: 'ҹ', 0x4ba: 'һ', 0x4bc: 'ҽ', 0x4be: 'ҿ',
    0x4c0: 'ӏ', 0x4c1: 'ӂ', 0x4c3: 'ӄ', 0x4c5: 'ӆ', 0x4c7: 'ӈ',
    0x4c9: 'ӊ', 0x4cb: 'ӌ', 0x4cd: 'ӎ', 0x4d0: 'ӑ', 0x4d2: 'ӓ',
    0x4d4: 'ӕ', 0x4d6: 'ӗ', 0x4d8: 'ә', 0x4da: 'ӛ', 0x4dc: 'ӝ',
    0x4de: 'ӟ', 0x4e0: 'ӡ', 0x4e2: 'ӣ', 0x4e4: 'ӥ', 0x4e6: 'ӧ',
    0x4e8: 'ө', 0x4ea: 'ӫ', 0x4ec: 'ӭ', 0x4ee: 'ӯ', 0x4f0: 'ӱ',
    0x4f2: 'ӳ', 0x4f4: 'ӵ', 0x4f6: 'ӷ', 0x4f8: 'ӹ', 0x4fa: 'ӻ',
    0x4fc: 'ӽ', 0x4fe: 'ӿ', 0x500: 'ԁ', 0x502: 'ԃ', 0x504: 'ԅ',
    0x506: 'ԇ', 0x508: 'ԉ', 0x50a: 'ԋ', 0x50c: 'ԍ', 0x50e: 'ԏ',
    0x510: 'ԑ', 0x512: 'ԓ', 0x514: 'ԕ', 0x516: 'ԗ', 0x518: 'ԙ',
    0x51a: 'ԛ', 0x51c: 'ԝ', 0x51e: 'ԟ', 0x520: 'ԡ', 0x522: 'ԣ',
    0x524: 'ԥ', 0x526: 'ԧ', 0x528: 'ԩ', 0x52a: 'ԫ', 0x52c: 'ԭ',
    0x52e: 'ԯ', 0x531: 'ա', 0x532: 'բ', 0x533: 'գ', 0x534: 'դ',
    0x535: 'ե', 0x536: 'զ', 0x537: 'է', 0x538: 'ը', 0x539: 'թ',
    0x53a: 'ժ', 0x53b: 'ի', 0x53c: 'լ', 0x53d: 'խ', 0x53e: 'ծ',
    0x53f: 'կ', 0x540: 'հ', 0x541: 'ձ', 0x542: 'ղ', 0x543: 'ճ',
    0x544: 'մ', 0x545: 'յ', 0x546: 'ն', 0x547: 'շ', 0x548: 'ո',
    0x549: 'չ', 0x54a: 'պ', 0x54b: 'ջ', 0x54c: 'ռ', 0x54d: 'ս',
    0x54e: 'վ', 0x54f: 'տ', 0x550: 'ր', 0x551: 'ց', 0x552: 'ւ',
    0x553: 'փ', 0x554: 'ք', 0x555: 'օ', 0x556: 'ֆ', 0x10a0: 'ⴀ',
    0x10a1: 'ⴁ', 0x10a2: 'ⴂ', 0x10a3: 'ⴃ', 0x10a4: 'ⴄ', 0x10a5: 'ⴅ',
    0x10a6: 'ⴆ', 0x10a7: 'ⴇ', 0x10a8: 'ⴈ', 0x10a9: 'ⴉ', 0x10aa: 'ⴊ',
    0x10ab: 'ⴋ', 0x10ac: 'ⴌ', 0x10ad: 'ⴍ', 0x10ae: 'ⴎ', 0x10af: 'ⴏ',
    0x10b0: 'ⴐ', 0x10b1: 'ⴑ', 0x10b2: 'ⴒ', 0x10b3: 'ⴓ', 0x10b4: 'ⴔ',
    0x10b5: 'ⴕ', 0x10b6: 'ⴖ', 0x10b7: 'ⴗ', 0x10b8: 'ⴘ', 0x10b9: 'ⴙ',
    0x10ba: 'ⴚ', 0x10bb: 'ⴛ', 0x10bc: 'ⴜ', 0x10bd: 'ⴝ', 0x10be: 'ⴞ',
    0x10bf: 'ⴟ', 0x10c0: 'ⴠ', 0x10c1: 'ⴡ', 0x10c2: 'ⴢ', 0x10c3: 'ⴣ',
    0x10c4: 'ⴤ', 0x10c5: 'ⴥ', 0x10c7: 'ⴧ', 0x10cd: 'ⴭ', 0x13a0: 'ꭰ',
    0x13a1: 'ꭱ', 0x13a2: 'ꭲ', 0x13a3: 'ꭳ', 0x13a4: 'ꭴ', 0x13a5: 'ꭵ',
    0x13a6: 'ꭶ', 0x13a7: 'ꭷ', 0x13a8: 'ꭸ', 0x13a9: 'ꭹ', 0x13aa: 'ꭺ',
    0x13ab: 'ꭻ', 0x13ac: 'ꭼ', 0x13ad: 'ꭽ', 0x13ae: 'ꭾ', 0x13af: 'ꭿ',
    0x13b0: 'ꮀ', 0x13b1: 'ꮁ', 0x13b2: 'ꮂ', 0x13b3: 'ꮃ', 0x13b4: 'ꮄ',
    0x13b5: 'ꮅ', 0x13b6: 'ꮆ', 0x13b7: 'ꮇ', 0x13b8: 'ꮈ', 0x13b9: 'ꮉ',
    0x13ba: 'ꮊ', 0x13bb: 'ꮋ', 0x13bc: 'ꮌ', 0x13bd: 'ꮍ', 0x13be: 'ꮎ',
    0x13bf: 'ꮏ', 0x13c0: 'ꮐ', 0x13c1: 'ꮑ', 0x13c2: 'ꮒ', 0x13c3: 'ꮓ',
    0x13c4: 'ꮔ', 0x13c5: 'ꮕ', 0x13c6: 'ꮖ', 0x13c7: 'ꮗ', 0x13c8: 'ꮘ',
    0x13c9: 'ꮙ', 0x13ca: 'ꮚ', 0x13cb: 'ꮛ', 0x13cc: 'ꮜ', 0x13cd: 'ꮝ',
    0x13ce: 'ꮞ', 0x13cf: 'ꮟ', 0x13d0: 'ꮠ', 0x13d1: 'ꮡ', 0x13d2: 'ꮢ',
    0x13d3: 'ꮣ', 0x13d4: 'ꮤ', 0x13d5: 'ꮥ', 0x13d6: 'ꮦ', 0x13d7: 'ꮧ',
    0x13d8: 'ꮨ', 0x13d9: 'ꮩ', 0x13da: 'ꮪ', 0x13db: 'ꮫ', 0x13dc: 'ꮬ',
    0x13dd: 'ꮭ', 0x13de: 'ꮮ', 0x13df: 'ꮯ', 0x13e0: 'ꮰ', 0x13e1: 'ꮱ',
    0x13e2: 'ꮲ', 0x13e3: 'ꮳ', 0x13e4: 'ꮴ', 0x13e5: 'ꮵ', 0x13e6: 'ꮶ',
    0x13e7: 'ꮷ', 0x13e8: 'ꮸ', 0x13e9: 'ꮹ', 0x13ea: 'ꮺ', 0x13eb: 'ꮻ',
    0x13ec: 'ꮼ', 0x13ed: 'ꮽ', 0x13ee: 'ꮾ', 0x13ef: 'ꮿ', 0x13f0: 'ᏸ',
    0x13f1: 'ᏹ', 0x13f2: 'ᏺ', 0x13f3: 'ᏻ', 0x13f4: 'ᏼ', 0x13f5: 'ᏽ',
    0x1c89: 'ᲊ', 0x1c90: 'ა', 0x1c91: 'ბ', 0x1c92: 'გ', 0x1c93: 'დ',
    0x1c94: 'ე', 0x1c95: 'ვ', 0x1c96: 'ზ', 0x1c97: 'თ', 0x1c98: 'ი',
    0x1c99: 'კ', 0x1c9a: 'ლ', 0x1c9b: 'მ', 0x1c9c: 'ნ', 0x1c9d: 'ო',
    0x1c9e: 'პ', 0x1c9f: 'ჟ', 0x1ca0: 'რ', 0x1ca1: 'ს', 0x1ca2: 'ტ',
    0x1ca3: 'უ', 0x1ca4: 'ფ', 0x1ca5: 'ქ', 0x1ca6: 'ღ', 0x1ca7: 'ყ',
    0x1ca8: 'შ', 0x1ca9: 'ჩ', 0x1caa: 'ც', 0x1cab: 'ძ', 0x1cac: 'წ',
    0x1cad: 'ჭ', 0x1cae: 'ხ', 0x1caf: 'ჯ', 0x1cb0: 'ჰ', 0x1cb1: 'ჱ',
    0x1cb2: 'ჲ', 0x1cb3: 'ჳ', 0x1cb4: 'ჴ', 0x1cb5: 'ჵ', 0x1cb6: 'ჶ',
    0x1cb7: 'ჷ', 0x1cb8: 'ჸ', 0x1cb9: 'ჹ', 0x1cba: 'ჺ', 0x1cbd: 'ჽ',
    0x1cbe: 'ჾ', 0x1cbf: 'ჿ', 0x1e00: 'ḁ', 0x1e02: 'ḃ', 0x1e04: 'ḅ',
    0x1e06: 'ḇ', 0x1e08: 'ḉ', 0x1e0a: 'ḋ', 0x1e0c: 'ḍ', 0x1e0e: 'ḏ',
    0x1e10: 'ḑ', 0x1e12: 'ḓ', 0x1e14: 'ḕ', 0x1e16: 'ḗ', 0x1e18: 'ḙ',
    0x1e1a: 'ḛ', 0x1e1c: 'ḝ', 0x1e1e: 'ḟ', 0x1e20: 'ḡ', 0x1e22: 'ḣ',
    0x1e24: 'ḥ', 0x1e26: 'ḧ', 0x1e28: 'ḩ', 0x1e2a: 'ḫ', 0x1e2c: 'ḭ',
    0x1e2e: 'ḯ', 0x1e30: 'ḱ', 0x1e32: 'ḳ', 0x1e34: 'ḵ', 0x1e36: 'ḷ',
    0x1e38: 'ḹ', 0x1e3a: 'ḻ', 0x1e3c: 'ḽ', 0x1e3e: 'ḿ', 0x1e40: 'ṁ',
    0x1e42: 'ṃ', 0x1e44: 'ṅ', 0x1e46: 'ṇ', 0x1e48: 'ṉ', 0x1e4a: 'ṋ',
    0x1e4c: 'ṍ', 0x1e4e: 'ṏ', 0x1e50: 'ṑ', 0x1e52: 'ṓ', 0x1e54: 'ṕ',
    0x1e56: 'ṗ', 0x1e58: 'ṙ', 0x1e5a: 'ṛ', 0x1e5c: 'ṝ', 0x1e5e: 'ṟ',
    0x1e60: 'ṡ', 0x1e62: 'ṣ', 0x1e64: 'ṥ', 0x1e66: 'ṧ', 0x1e68: 'ṩ',
    0x1e6a: 'ṫ', 0x1e6c: 'ṭ', 0x1e6e: 'ṯ', 0x1e70: 'ṱ', 0x1e72: 'ṳ',
    0x1e74: 'ṵ', 0x1e76: 'ṷ', 0x1e78: 'ṹ', 0x1e7a: 'ṻ', 0x1e7c: 'ṽ',
    0x1e7e: 'ṿ', 0x1e80: 'ẁ', 0x1e82: 'ẃ', 0x1e84: 'ẅ', 0x1e86: 'ẇ',
    0x1e88: 'ẉ', 0x1e8a: 'ẋ', 0x1e8c: 'ẍ', 0x1e8e: 'ẏ', 0x1e90: 'ẑ',
    0x1e92: 'ẓ', 0x1e94: 'ẕ', 0x1e9e: 'ß', 0x1ea0: 'ạ', 0x1ea2: 'ả',
    0x1ea4: 'ấ', 0x1ea6: 'ầ', 0x1ea8: 'ẩ', 0x1eaa: 'ẫ', 0x1eac: 'ậ',
    0x1eae: 'ắ', 0x1eb0: 'ằ', 0x1eb2: 'ẳ', 0x1eb4: 'ẵ', 0x1eb6: 'ặ',
    0x1eb8: 'ẹ', 0x1eba: 'ẻ', 0x1ebc: 'ẽ', 0x1ebe: 'ế', 0x1ec0: 'ề',
    0x1ec2: 'ể', 0x1ec4: 'ễ', 0x1ec6: 'ệ', 0x1ec8: 'ỉ', 0x1eca: 'ị',
    0x1ecc: 'ọ', 0x1ece: 'ỏ', 0x1ed0: 'ố', 0x1ed2: 'ồ', 0x1ed4: 'ổ',
    0x1ed6: 'ỗ', 0x1ed8: 'ộ', 0x1eda: 'ớ', 0x1edc: 'ờ', 0x1ede: 'ở',
    0x1ee0: 'ỡ', 0x1ee2: 'ợ', 0x1ee4: 'ụ', 0x1ee6: 'ủ', 0x1ee8: 'ứ',
    0x1eea: 'ừ', 0x1eec: 'ử', 0x1eee: 'ữ', 0x1ef0: 'ự', 0x1ef2: 'ỳ',
    0x1ef4: 'ỵ', 0x1ef6: 'ỷ', 0x1ef8: 'ỹ', 0x1efa: 'ỻ', 0x1efc: 'ỽ',
    0x1efe: 'ỿ', 0x1f08: 'ἀ', 0x1f09: 'ἁ', 0x1f0a: 'ἂ', 0x1f0b: 'ἃ',
    0x1f0c: 'ἄ', 0x1f0d: 'ἅ', 0x1f0e: 'ἆ', 0x1f0f: 'ἇ', 0x1f18: 'ἐ',
    0x1f19: 'ἑ', 0x1f1a: 'ἒ', 0x1f1b: 'ἓ', 0x1f1c: 'ἔ', 0x1f1d: 'ἕ',
    0x1f28: 'ἠ', 0x1f29: 'ἡ', 0x1f2a: 'ἢ', 0x1f2b: 'ἣ', 0x1f2c: 'ἤ',
    0x1f2d: 'ἥ', 0x1f2e: 'ἦ', 0x1f2f: 'ἧ', 0x1f38: 'ἰ', 0x1f39: 'ἱ',
    0x1f3a: 'ἲ', 0x1f3b: 'ἳ', 0x1f3c: 'ἴ', 0x1f3d: 'ἵ', 0x1f3e: 'ἶ',
    0x1f3f: 'ἷ', 0x1f48: 'ὀ', 0x1f49: 'ὁ', 0x1f4a: 'ὂ', 0x1f4b: 'ὃ',
    0x1f4c: 'ὄ', 0x1f4d: 'ὅ', 0x1f59: 'ὑ', 0x1f5b: 'ὓ', 0x1f5d: 'ὕ',
    0x1f5f: 'ὗ', 0x1f68: 'ὠ', 0x1f69: 'ὡ', 0x1f6a: 'ὢ', 0x1f6b: 'ὣ',
    0x1f6c: 'ὤ', 0x1f6d: 'ὥ', 0x1f6e: 'ὦ', 0x1f6f: 'ὧ', 0x1f88: 'ᾀ',
    0x1f89: 'ᾁ', 0x1f8a: 'ᾂ', 0x1f8b: 'ᾃ', 0x1f8c: 'ᾄ', 0x1f8d: 'ᾅ',
    0x1f8e: 'ᾆ', 0x1f8f: 'ᾇ', 0x1f98: 'ᾐ', 0x1f99: 'ᾑ', 0x1f9a: 'ᾒ',
    0x1f9b: 'ᾓ', 0x1f9c: 'ᾔ', 0x1f9d: 'ᾕ', 0x1f9e: 'ᾖ', 0x1f9f: 'ᾗ',
    0x1fa8: 'ᾠ', 0x1fa9: 'ᾡ', 0x1faa: 'ᾢ', 0x1fab: 'ᾣ', 0x1fac: 'ᾤ',
    0x1fad: 'ᾥ', 0x1fae: 'ᾦ', 0x1faf: 'ᾧ', 0x1fb8: 'ᾰ', 0x1fb9: 'ᾱ',
    0x1fba: 'ὰ', 0x1fbb: 'ά', 0x1fbc: 'ᾳ', 0x1fc8: 'ὲ', 0x1fc9: 'έ',
    0x1fca: 'ὴ', 0x1fcb: 'ή', 0x1fcc: 'ῃ', 0x1fd8: 'ῐ', 0x1fd9: 'ῑ',
    0x1fda: 'ὶ', 0x1fdb: 'ί', 0x1fe8: 'ῠ', 0x1fe9: 'ῡ', 0x1fea: 'ὺ',
    0x1feb: 'ύ', 0x1fec: 'ῥ', 0x1ff8: 'ὸ', 0x1ff9: 'ό', 0x1ffa: 'ὼ',
    0x1ffb: 'ώ', 0x1ffc: 'ῳ', 0x2126: 'ω', 0x212a: 'k', 0x212b: 'å',
    0x2132: 'ⅎ', 0x2160: 'ⅰ', 0x2161: 'ⅱ', 0x2162: 'ⅲ', 0x2163: 'ⅳ',
    0x2164: 'ⅴ', 0x2165: 'ⅵ', 0x2166: 'ⅶ', 0x2167: 'ⅷ', 0x2168: 'ⅸ',
    0x2169: 'ⅹ', 0x216a: 'ⅺ', 0x216b: 'ⅻ', 0x216c: 'ⅼ', 0x216d: 'ⅽ',
    0x216e: 'ⅾ', 0x216f: 'ⅿ', 0x2183: 'ↄ', 0x24b6: 'ⓐ', 0x24b7: 'ⓑ',
    0x24b8: 'ⓒ', 0x24b9: 'ⓓ', 0x24ba: 'ⓔ', 0x24bb: 'ⓕ', 0x24bc: 'ⓖ',
    0x24bd: 'ⓗ', 0x24be: 'ⓘ', 0x24bf: 'ⓙ', 0x24c0: 'ⓚ', 0x24c1: 'ⓛ',
    0x24c2: 'ⓜ', 0x24c3: 'ⓝ', 0x24c4: 'ⓞ', 0x24c5: 'ⓟ', 0x24c6: 'ⓠ',
    0x24c7: 'ⓡ', 0x24c8: 'ⓢ', 0x24c9: 'ⓣ', 0x24ca: 'ⓤ', 0x24cb: 'ⓥ',
    0x24cc: 'ⓦ', 0x24cd: 'ⓧ', 0x24ce: 'ⓨ', 0x24cf: 'ⓩ', 0x2c00: 'ⰰ',
    0x2c01: 'ⰱ', 0x2c02: 'ⰲ', 0x2c03: 'ⰳ', 0x2c04: 'ⰴ', 0x2c05: 'ⰵ',
    0x2c06: 'ⰶ', 0x2c07: 'ⰷ', 0x2c08: 'ⰸ', 0x2c09: 'ⰹ', 0x2c0a: 'ⰺ',
    0x2c0b: 'ⰻ', 0x2c0c: 'ⰼ', 0x2c0d: 'ⰽ', 0x2c0e: 'ⰾ', 0x2c0f: 'ⰿ',
    0x2c10: 'ⱀ', 0x2c11: 'ⱁ', 0x2c12: 'ⱂ', 0x2c13: 'ⱃ', 0x2c14: 'ⱄ',
    0x2c15: 'ⱅ', 0x2c16: 'ⱆ', 0x2c17: 'ⱇ', 0x2c18: 'ⱈ', 0x2c19: 'ⱉ',
    0x2c1a: 'ⱊ', 0x2c1b: 'ⱋ', 0x2c1c: 'ⱌ', 0x2c1d: 'ⱍ', 0x2c1e: 'ⱎ',
    0x2c1f: 'ⱏ', 0x2c20: 'ⱐ', 0x2c21: 'ⱑ', 0x2c22: 'ⱒ', 0x2c23: 'ⱓ',
    0x2c24: 'ⱔ', 0x2c25: 'ⱕ', 0x2c26: 'ⱖ', 0x2c27: 'ⱗ', 0x2c28: 'ⱘ',
    0x2c29: 'ⱙ', 0x2c2a: 'ⱚ', 0x2c2b: 'ⱛ', 0x2c2c: 'ⱜ', 0x2c2d: 'ⱝ',
    0x2c2e: 'ⱞ', 0x2c2f: 'ⱟ', 0x2c60: 'ⱡ', 0x2c62: 'ɫ', 0x2c63: 'ᵽ',
    0x2c64: 'ɽ', 0x2c67: 'ⱨ', 0x2c69: 'ⱪ', 0x2c6b: 'ⱬ', 0x2c6d: 'ɑ',
    0x2c6e: 'ɱ', 0x2c6f: 'ɐ', 0x2c70: 'ɒ', 0x2c72: 'ⱳ', 0x2c75: 'ⱶ',
    0x2c7e: 'ȿ', 0x2c7f: 'ɀ', 0x2c80: 'ⲁ', 0x2c82: 'ⲃ', 0x2c84: 'ⲅ',
    0x2c86: 'ⲇ', 0x2c88: 'ⲉ', 0x2c8a: 'ⲋ', 0x2c8c: 'ⲍ', 0x2c8e: 'ⲏ',
    0x2c90: 'ⲑ', 0x2c92: 'ⲓ', 0x2c94: 'ⲕ', 0x2c96: 'ⲗ', 0x2c98: 'ⲙ',
    0x2c9a: 'ⲛ', 0x2c9c: 'ⲝ', 0x2c9e: 'ⲟ', 0x2ca0: 'ⲡ', 0x2ca2: 'ⲣ',
    0x2ca4: 'ⲥ', 0x2ca6: 'ⲧ', 0x2ca8: 'ⲩ', 0x2caa: 'ⲫ', 0x2cac: 'ⲭ',
    0x2cae: 'ⲯ', 0x2cb0: 'ⲱ', 0x2cb2: 'ⲳ', 0x2cb4: 'ⲵ', 0x2cb6: 'ⲷ',
    0x2cb8: 'ⲹ', 0x2cba: 'ⲻ', 0x2cbc: 'ⲽ', 0x2cbe: 'ⲿ', 0x2cc0: 'ⳁ',
    0x2cc2: 'ⳃ', 0x2cc4: 'ⳅ', 0x2cc6: 'ⳇ', 0x2cc8: 'ⳉ', 0x2cca: 'ⳋ',
    0x2ccc: 'ⳍ', 0x2cce: 'ⳏ', 0x2cd0: 'ⳑ', 0x2cd2: 'ⳓ', 0x2cd4: 'ⳕ',
    0x2cd6: 'ⳗ', 0x2cd8: 'ⳙ', 0x2cda: 'ⳛ', 0x2cdc: 'ⳝ', 0x2cde: 'ⳟ',
    0x2ce0: 'ⳡ', 0x2ce2: 'ⳣ', 0x2ceb: 'ⳬ', 0x2ced: 'ⳮ', 0x2cf2: 'ⳳ',
    0xa640: 'ꙁ', 0xa642: 'ꙃ', 0xa644: 'ꙅ', 0xa646: 'ꙇ', 0xa648: 'ꙉ',
    0xa64a: 'ꙋ', 0xa64c: 'ꙍ', 0xa64e: 'ꙏ', 0xa650: 'ꙑ', 0xa652: 'ꙓ',
    0xa654: 'ꙕ', 0xa656: 'ꙗ', 0xa658: 'ꙙ', 0xa65a: 'ꙛ', 0xa65c: 'ꙝ',
    0xa65e: 'ꙟ', 0xa660: 'ꙡ', 0xa662: 'ꙣ', 0xa664: 'ꙥ', 0xa666: 'ꙧ',
    0xa668: 'ꙩ', 0xa66a: 'ꙫ', 0xa66c: 'ꙭ', 0xa680: 'ꚁ', 0xa682: 'ꚃ',
    0xa684: 'ꚅ', 0xa686: 'ꚇ', 0xa688: 'ꚉ', 0xa68a: 'ꚋ', 0xa68c: 'ꚍ',
    0xa68e: 'ꚏ', 0xa690: 'ꚑ', 0xa692: 'ꚓ', 0xa694: 'ꚕ', 0xa696: 'ꚗ',
    0xa698: 'ꚙ', 0xa69a: 'ꚛ', 0xa722: 'ꜣ', 0xa724: 'ꜥ', 0xa726: 'ꜧ',
    0xa728: 'ꜩ', 0xa72a: 'ꜫ', 0xa72c: 'ꜭ', 0xa72e: 'ꜯ', 0xa732: 'ꜳ',
    0xa734: 'ꜵ', 0xa736: 'ꜷ', 0xa738: 'ꜹ', 0xa73a: 'ꜻ', 0xa73c: 'ꜽ',
    0xa73e: 'ꜿ', 0xa740: 'ꝁ', 0xa742: 'ꝃ', 0xa744: 'ꝅ', 0xa746: 'ꝇ',
    0xa748: 'ꝉ', 0xa74a: 'ꝋ', 0xa74c: 'ꝍ', 0xa74e: 'ꝏ', 0xa750: 'ꝑ',
    0xa752: 'ꝓ', 0xa754: 'ꝕ', 0xa756: 'ꝗ', 0xa758: 'ꝙ', 0xa75a: 'ꝛ',
    0xa75c: 'ꝝ', 0xa75e: 'ꝟ', 0xa760: 'ꝡ', 0xa762: 'ꝣ', 0xa764: 'ꝥ',
    0xa766: 'ꝧ', 0xa768: 'ꝩ', 0xa76a: 'ꝫ', 0xa76c: 'ꝭ', 0xa76e: 'ꝯ',
    0xa779: 'ꝺ', 0xa77b: 'ꝼ', 0xa77d: 'ᵹ', 0xa77e: 'ꝿ', 0xa780: 'ꞁ',
    0xa782: 'ꞃ', 0xa784: 'ꞅ', 0xa786: 'ꞇ', 0xa78b: 'ꞌ', 0xa78d: 'ɥ',
    0xa790: 'ꞑ', 0xa792: 'ꞓ', 0xa796: 'ꞗ', 0xa798: 'ꞙ', 0xa79a: 'ꞛ',
    0xa79c: 'ꞝ', 0xa79e: 'ꞟ', 0xa7a0: 'ꞡ', 0xa7a2: 'ꞣ', 0xa7a4: 'ꞥ',
    0xa7a6: 'ꞧ', 0xa7a8: 'ꞩ', 0xa7aa: 'ɦ', 0xa7ab: 'ɜ', 0xa7ac: 'ɡ',
    0xa7ad: 'ɬ', 0xa7ae: 'ɪ', 0xa7b0: 'ʞ', 0xa7b1: 'ʇ', 0xa7b2: 'ʝ',
    0xa7b3: 'ꭓ', 0xa7b4: 'ꞵ', 0xa7b6: 'ꞷ', 0xa7b8: 'ꞹ', 0xa7ba: 'ꞻ',
    0xa7bc: 'ꞽ', 0xa7be: 'ꞿ', 0xa7c0: 'ꟁ', 0xa7c2: 'ꟃ', 0xa7c4: 'ꞔ',
    0xa7c5: 'ʂ', 0xa7c6: 'ᶎ', 0xa7c7: 'ꟈ', 0xa7c9: 'ꟊ', 0xa7cb: 'ɤ',
    0xa7cc: 'ꟍ', 0xa7d0: 'ꟑ', 0xa7d6: 'ꟗ', 0xa7d8: 'ꟙ', 0xa7da: 'ꟛ',
    0xa7dc: 'ƛ', 0xa7f5: 'ꟶ', 0xff21: 'ａ', 0xff22: 'ｂ', 0xff23: 'ｃ',
    0xff24: 'ｄ', 0xff25: 'ｅ', 0xff26: 'ｆ', 0xff27: 'ｇ', 0xff28: 'ｈ',
    0xff29: 'ｉ', 0xff2a: 'ｊ', 0xff2b: 'ｋ', 0xff2c: 'ｌ', 0xff2d: 'ｍ',
    0xff2e: 'ｎ', 0xff2f: 'ｏ', 0xff30: 'ｐ', 0xff31: 'ｑ', 0xff32: 'ｒ',
    0xff33: 'ｓ', 0xff34: 'ｔ', 0xff35: 'ｕ', 0xff36: 'ｖ', 0xff37: 'ｗ',
    0xff38: 'ｘ', 0xff39: 'ｙ', 0xff3a: 'ｚ', 0x10400: '𐐨', 0x10401: '𐐩',
    0x10402: '𐐪', 0x10403: '𐐫', 0x10404: '𐐬', 0x10405: '𐐭', 0x10406: '𐐮',
    0x10407: '𐐯', 0x10408: '𐐰', 0x10409: '𐐱', 0x1040a: '𐐲', 0x1040b: '𐐳',
    0x1040c: '𐐴', 0x1040d: '𐐵', 0x1040e: '𐐶', 0x1040f: '𐐷', 0x10410: '𐐸',
    0x10411: '𐐹', 0x10412: '𐐺', 0x10413: '𐐻', 0x10414: '𐐼', 0x10415: '𐐽',
    0x10416: '𐐾', 0x10417: '𐐿', 0x10418: '𐑀', 0x10419: '𐑁', 0x1041a: '𐑂',
    0x1041b: '𐑃', 0x1041c: '𐑄', 0x1041d: '𐑅', 0x1041e: '𐑆', 0x1041f: '𐑇',
    0x10420: '𐑈', 0x10421: '𐑉', 0x10422: '𐑊', 0x10423: '𐑋', 0x10424: '𐑌',
    0x10425: '𐑍', 0x10426: '𐑎', 0x10427: '𐑏', 0x104b0: '𐓘', 0x104b1: '𐓙',
    0x104b2: '𐓚', 0x104b3: '𐓛', 0x104b4: '𐓜', 0x104b5: '𐓝', 0x104b6: '𐓞',
    0x104b7: '𐓟', 0x104b8: '𐓠', 0x104b9: '𐓡', 0x104ba: '𐓢', 0x104bb: '𐓣',
    0x104bc: '𐓤', 0x104bd: '𐓥', 0x104be: '𐓦', 0x104bf: '𐓧', 0x104c0: '𐓨',
    0x104c1: '𐓩', 0x104c2: '𐓪', 0x104c3: '𐓫', 0x104c4: '𐓬', 0x104c5: '𐓭',
    0x104c6: '𐓮', 0x104c7: '𐓯', 0x104c8: '𐓰', 0x104c9: '𐓱', 0x104ca: '𐓲',
    0x104cb: '𐓳', 0x104cc: '𐓴', 0x104cd: '𐓵', 0x104ce: '𐓶', 0x104cf: '𐓷',
    0x104d0: '𐓸', 0x104d1: '𐓹', 0x104d2: '𐓺', 0x104d3: '𐓻', 0x10570: '𐖗',
    0x10571: '𐖘', 0x10572: '𐖙', 0x10573: '𐖚', 0x10574: '𐖛', 0x10575: '𐖜',
    0x10576: '𐖝', 0x10577: '𐖞', 0x10578: '𐖟', 0x10579: '𐖠', 0x1057a: '𐖡',
    0x1057c: '𐖣', 0x1057d: '𐖤', 0x1057e: '𐖥', 0x1057f: '𐖦', 0x10580: '𐖧',
    0x10581: '𐖨', 0x10582: '𐖩', 0x10583: '𐖪', 0x10584: '𐖫', 0x10585: '𐖬',
    0x10586: '𐖭', 0x10587: '𐖮', 0x10588: '𐖯', 0x10589: '𐖰', 0x1058a: '𐖱',
    0x1058c: '𐖳', 0x1058d: '𐖴', 0x1058e: '𐖵', 0x1058f: '𐖶', 0x10590: '𐖷',
    0x10591: '𐖸', 0x10592: '𐖹', 0x10594: '𐖻', 0x10595: '𐖼', 0x10c80: '𐳀',
    0x10c81: '𐳁', 0x10c82: '𐳂', 0x10c83: '𐳃', 0x10c84: '𐳄', 0x10c85: '𐳅',
    0x10c86: '𐳆', 0x10c87: '𐳇', 0x10c88: '𐳈', 0x10c89: '𐳉', 0x10c8a: '𐳊',
    0x10c8b: '𐳋', 0x10c8c: '𐳌', 0x10c8d: '𐳍', 0x10c8e: '𐳎', 0x10c8f: '𐳏',
    0x10c90: '𐳐', 0x10c91: '𐳑', 0x10c92: '𐳒', 0x10c93: '𐳓', 0x10c94: '𐳔',
    0x10c95: '𐳕', 0x10c96: '𐳖', 0x10c97: '𐳗', 0x10c98: '𐳘', 0x10c99: '𐳙',
    0x10c9a: '𐳚', 0x10c9b: '𐳛', 0x10c9c: '𐳜', 0x10c9d: '𐳝', 0x10c9e: '𐳞',
    0x10c9f: '𐳟', 0x10ca0: '𐳠', 0x10ca1: '𐳡', 0x10ca2: '𐳢', 0x10ca3: '𐳣',
    0x10ca4: '𐳤', 0x10ca5: '𐳥', 0x10ca6: '𐳦', 0x10ca7: '𐳧', 0x10ca8: '𐳨',
    0x10ca9: '𐳩', 0x10caa: '𐳪', 0x10cab: '𐳫', 0x10cac: '𐳬', 0x10cad: '𐳭',
    0x10cae: '𐳮', 0x10caf: '𐳯', 0x10cb0: '𐳰', 0x10cb1: '𐳱', 0x10cb2: '𐳲',
    0x10d50: '𐵰', 0x10d51: '𐵱', 0x10d52: '𐵲', 0x10d53: '𐵳', 0x10d54: '𐵴',
    0x10d55: '𐵵', 0x10d56: '𐵶', 0x10d57: '𐵷', 0x10d58: '𐵸', 0x10d59: '𐵹',
    0x10d5a: '𐵺', 0x10d5b: '𐵻', 0x10d5c: '𐵼', 0x10d5d: '𐵽', 0x10d5e: '𐵾',
    0x10d5f: '𐵿', 0x10d60: '𐶀', 0x10d61: '𐶁', 0x10d62: '𐶂', 0x10d63: '𐶃',
    0x10d64: '𐶄', 0x10d65: '𐶅', 0x118a0: '𑣀', 0x118a1: '𑣁', 0x118a2: '𑣂',
    0x118a3: '𑣃', 0x118a4: '𑣄', 0x118a5: '𑣅', 0x118a6: '𑣆', 0x118a7: '𑣇',
    0x118a8: '𑣈', 0x118a9: '𑣉', 0x118aa: '𑣊', 0x118ab: '𑣋', 0x118ac: '𑣌',
    0x118ad: '𑣍', 0x118ae: '𑣎', 0x118af: '𑣏', 0x118b0: '𑣐', 0x118b1: '𑣑',
    0x118b2: '𑣒', 0x118b3: '𑣓', 0x118b4: '𑣔', 0x118b5: '𑣕', 0x118b6: '𑣖',
    0x118b7: '𑣗', 0x118b8: '𑣘', 0x118b9: '𑣙', 0x118ba: '𑣚', 0x118bb: '𑣛',
    0x118bc: '𑣜', 0x118bd: '𑣝', 0x118be: '𑣞', 0x118bf: '𑣟', 0x16e40: '𖹠',
    0x16e41: '𖹡', 0x16e42: '𖹢', 0x16e43: '𖹣', 0x16e44: '𖹤', 0x16e45: '𖹥',
    0x16e46: '𖹦', 0x16e47: '𖹧', 0x16e48: '𖹨', 0x16e49: '𖹩', 0x16e4a: '𖹪',
    0x16e4b: '𖹫', 0x16e4c: '𖹬', 0x16e4d: '𖹭', 0x16e4e: '𖹮', 0x16e4f: '𖹯',
    0x16e50: '𖹰', 0x16e51: '𖹱', 0x16e52: '𖹲', 0x16e53: '𖹳', 0x16e54: '𖹴',
    0x16e55: '𖹵', 0x16e56: '𖹶', 0x16e57: '𖹷', 0x16e58: '𖹸', 0x16e59: '𖹹',
    0x16e5a: '𖹺', 0x16e5b: '𖹻', 0x16e5c: '𖹼', 0x16e5d: '𖹽', 0x16e5e: '𖹾',
    0x16e5f: '𖹿', 0x1e900: '𞤢', 0x1e901: '𞤣', 0x1e902: '𞤤', 0x1e903: '𞤥',
    0x1e904: '𞤦', 0x1e905: '𞤧', 0x1e906: '𞤨', 0x1e907: '𞤩', 0x1e908: '𞤪',
    0x1e909: '𞤫', 0x1e90a: '𞤬', 0x1e90b: '𞤭', 0x1e90c: '𞤮', 0x1e90d: '𞤯',
    0x1e90e: '𞤰', 0x1e90f: '𞤱', 0x1e910: '𞤲', 0x1e911: '𞤳', 0x1e912: '𞤴',
    0x1e913: '𞤵', 0x1e914: '𞤶', 0x1e915: '𞤷', 0x1e916: '𞤸', 0x1e917: '𞤹',
    0x1e918: '𞤺', 0x1e919: '𞤻', 0x1e91a: '𞤼', 0x1e91b: '𞤽', 0x1e91c: '𞤾',
    0x1e91d: '𞤿', 0x1e91e: '𞥀', 0x1e91f: '𞥁', 0x1e920: '𞥂', 0x1e921: '𞥃',
}
# fmt: on
# END GENERATED

STOP = frozenset(
    "a an and are as at be but by for from has have he her his i if in into is it its of on or she that the their them there these they this to was were will with you your".split()
)  # noqa: SIM905
SUFFIXES = (
    "ational", "iveness", "fulness", "ousness", "ization", "ation", "ingly", "edly", "ing", "ies", "ied", "ess", "ers", "er", "ly",
    "es", "s",
)  # fmt: skip


def _word_class(ranges) -> str:
    return (
        "["
        + "".join(f"\\U{lo:08x}" if lo == hi else f"\\U{lo:08x}-\\U{hi:08x}" for lo, hi in ranges)
        + "_']+"
    )


WORD = re.compile(_word_class(WORD_RANGES))
K1, B = 1.2, 0.75


def stem(token: str) -> str:
    if len(token) <= 3:
        return token
    for suf in SUFFIXES:
        if token.endswith(suf) and len(token) - len(suf) >= 3:
            base = token[: -len(suf)]
            return base + "y" if suf in ("ies", "ied") else base
    return token


def tokenize(text: str, stems: dict[str, str] | None = None) -> list[str]:
    """The words of ``text``, stemmed. ``stems`` remembers the stem of each distinct word over many texts."""
    known = {} if stems is None else stems
    out = []
    for t in WORD.findall(text.translate(LOWER)):
        if t not in STOP:
            if t not in known:
                known[t] = stem(t)
            out.append(known[t])
    return out


def texts_digest(rows: list[dict]) -> str:
    h = hashlib.sha256()
    for r in sorted(rows, key=lambda r: (r["id"], r["born"])):
        raw = r["text"].encode("utf-8")
        h.update(len(raw).to_bytes(8, "little"))
        h.update(raw)
    return h.hexdigest()


def lexical_slack(score: float, n_terms: int) -> float:
    """How far a score can move when another C library's ``math.log`` gives each idf an ulp or so differently, with a
    wide margin. Nothing else in BM25 depends on the platform."""
    return 64.0 * (n_terms + 2) * 2.0**-53 * abs(score)


def bm25(
    corpus: list[dict], candidates: set[str], query: str
) -> tuple[dict[str, float], dict[str, tuple]]:
    """The score of every candidate with a query word, and everything it depends on but the logarithm: two rows equal in
    that have equal scores on every machine."""
    terms = tokenize(query)
    stems: dict[str, str] = {}
    toks = {r["id"]: tokenize(r["text"], stems) for r in corpus}
    n = len(toks)
    if not terms or n == 0:
        return {}, {}
    avgdl = (sum(len(t) for t in toks.values()) / n) or 1.0
    df: dict[str, int] = {}
    for t in toks.values():
        for w in set(t):
            df[w] = df.get(w, 0) + 1
    out: dict[str, float] = {}
    alike: dict[str, tuple] = {}
    for term in terms:
        if df.get(term, 0) == 0:
            continue
        idf = math.log(1.0 + (n - df[term] + 0.5) / (df[term] + 0.5))
        for doc in candidates:
            tf = toks[doc].count(term)
            if tf:
                out[doc] = out.get(doc, 0.0) + idf * (tf * (K1 + 1.0)) / (
                    tf + K1 * (1.0 - B + B * len(toks[doc]) / avgdl)
                )
                alike[doc] = (*alike.get(doc, (len(toks[doc]),)), (df[term], tf))
    return out, alike


def verify(bundle: dict) -> list[tuple[str, bool, str]]:
    if bundle["certificate"].get("claim") != "exact_hybrid":
        return verify_dense(bundle)
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> bool:
        checks.append((name, bool(ok), detail))
        return bool(ok)

    cert, rows = bundle["certificate"], bundle["rows"]
    lex, fusion = cert["lexical"], cert["fusion"]
    if not check(
        "format",
        cert.get("format") in (FORMAT_1, FORMAT_2)
        and cert.get("canonical") == "annex-canonical-f64-v1"
        and lex.get("definition") == "annex-bm25-v1"
        and lex.get("tokenizer") == "annex-tok-v2"
        and lex.get("k1") == K1
        and lex.get("b") == B
        and fusion.get("rule") == "annex-rrf-v1"
        and isinstance(cert["text"], str),
    ):
        return checks
    metric = cert["metric"]
    k = count_field(cert["k"], "k", 1)
    fetch_k = count_field(fusion["fetch_k"], "fusion.fetch_k", 1)
    snapshot = count_field(cert["snapshot"], "snapshot")
    rrf_k = number_field(fusion["rrf_k"], "fusion.rrf_k")
    if type(fusion["weights"]) is not list or len(fusion["weights"]) != 2:
        raise TypeError(f"fusion.weights must be a list of two numbers, got {fusion['weights']!r}")
    weights = [number_field(x, "fusion.weights") for x in fusion["weights"]]
    count_field(cert["dim"], "dim", 1)
    corpus_rows = count_field(lex["corpus"]["rows"], "lexical.corpus.rows")
    cand_rows = count_field(lex["candidates"]["rows"], "lexical.candidates.rows")
    if not check("metric", metric in ("l2", "cosine", "dot")) or not check(
        "fetch depth covers k", fetch_k >= k >= 1
    ):
        return checks
    check("the filter is stated", "filter" in cert)
    born = births(rows)
    corpus = [r for r in rows if r["corpus"]]
    cands = [r for r in rows if r["candidate"]]
    numbering = cert.get("numbering")
    if not check("numbering", numbering in (None, "scope")):
        return checks
    if numbering is None:
        check("numbering is stated", "order_sha256" not in lex["corpus"])
        check(
            "every row was written by the snapshot",
            all(born[r["id"]] <= snapshot for r in rows if r["corpus"] or r["dense"]),
        )
    check(
        "corpus is the one named",
        len(corpus) == corpus_rows
        and scope_digest([(r["id"], r["born"]) for r in corpus], cert["format"])
        == lex["corpus"]["digest"],
    )
    check(
        "corpus texts are the certified ones", texts_digest(corpus) == lex["corpus"]["texts_sha256"]
    )
    ranks = born  # what breaks a tie: the lower, the older
    if numbering is not None:
        check(
            "insertion order is the certified one",
            ids_digest(corpus) == lex["corpus"]["order_sha256"],
        )
        ranks = {r["id"]: i for i, r in enumerate(corpus)}
    cand_ids = {r["id"] for r in cands}
    check(
        "candidates are the one named, and inside the corpus",
        len(cands) == cand_rows
        and scope_digest([(r["id"], r["born"]) for r in cands], cert["format"])
        == lex["candidates"]["digest"]
        and cand_ids <= {r["id"] for r in corpus},
    )

    scores, alike = bm25(corpus, cand_ids, cert["text"])  # every candidate, by the definition
    n_terms = len(tokenize(cert["text"]))
    claimed = [(h["id"], float.fromhex(h["score"])) for h in lex["hits"]]
    ids = [d for d, _ in claimed]
    if not check(
        "lexical hits are distinct candidates", len(set(ids)) == len(ids) and set(ids) <= cand_ids
    ):
        return checks
    check("lexical count", len(claimed) == min(fetch_k, len(scores)))
    rec = [scores.get(d) for d in ids]
    if not check(
        "lexical scores are the recomputed values",
        all(
            r is not None and abs(r - s) <= lexical_slack(r, n_terms)
            for r, (_, s) in zip(rec, claimed, strict=True)
        ),
    ):
        return checks
    # bit for bit: this machine's arithmetic is the engine's, so nothing is left to rounding
    same = all(r == s for r, (_, s) in zip(rec, claimed, strict=True))
    # the claimed scores are all of the machine that searched, whatever its logarithm: their order is exact, and equal
    # scores keep insertion order, as equal distances do
    ranked = [(-s, ranks[d]) for d, s in claimed]
    check("lexical order", all(ranked[i] < ranked[i + 1] for i in range(len(ranked) - 1)))
    of: dict[tuple, float] = {}  # and what it gave one row it gave every row that scores alike
    check(
        "lexical hits that score alike have one score",
        all(of.setdefault(alike[d], s) == s for d, s in claimed),
    )

    def outranks_the_last(d: str) -> bool:
        there = scores[d] if same else of.get(alike[d])
        if there is not None:
            return (-there, ranks[d]) < ranked[-1]
        # not known to the last bit: two scores closer than the slack cannot be told apart
        s, low = scores[d], min(rec)
        return s - low > lexical_slack(s, n_terms) + lexical_slack(low, n_terms)

    if claimed:
        got = set(ids)
        if len(claimed) < fetch_k:
            worse = [d for d in scores if d not in got]
        else:
            worse = [d for d in scores if d not in got and outranks_the_last(d)]
        check(
            "no candidate left out scores above the last lexical hit",
            not worse,
            f"{len(worse)} left out, first: {worse[:1]}",
        )
    else:
        check("no candidate matches when the lexical list is empty", not scores)

    dense_cert = cert.get("dense")
    dense: list[tuple[str, float]] | None = None
    if dense_cert is not None:
        check(
            "the dense stage is numbered as the claim is", dense_cert.get("numbering") == numbering
        )
        check("the dense stage has the claim's format", dense_cert.get("format") == cert["format"])
        sub = {
            "certificate": dense_cert,
            "query": bundle["query"],
            "rows": [
                {"id": r["id"], "born": r["born"], "vector": r["vector"]}
                for r in rows
                if r["dense"]
            ],
        }
        for name, ok, detail in verify_dense(sub):
            checks.append((f"dense: {name}", ok, detail))
        check(
            "the dense stage is the same query, filter and snapshot, to the fetch depth",
            count_field(dense_cert["k"], "dense.k") == fetch_k
            and dense_cert["filter"] == cert["filter"]
            and count_field(dense_cert["snapshot"], "dense.snapshot") == snapshot
            and dense_cert["query_sha256"] == cert["query_sha256"],
        )
        check(
            "the dense stage is over the same kind of vectors",
            dense_cert["metric"] == metric and dense_cert["dim"] == cert["dim"],
        )
        # one filter chose both: the corpus rows it passes are the candidates
        check(
            "the candidates are the corpus rows in the dense scope",
            cand_ids == {r["id"] for r in corpus if r["dense"]},
        )
        dense = [(h["id"], float.fromhex(h["distance"])) for h in dense_cert["hits"]]
    else:
        check("a text-only claim has no query vector", cert.get("query_sha256") is None)

    # the fusion, recomputed from the two certified lists
    if dense is None:
        want = claimed[:k]
    elif not claimed:
        want = [(d, -x if metric != "cosine" else 1.0 - x) for d, x in dense[:k]]
    elif not dense:
        want = claimed[:k]
    else:
        fused: dict[str, float] = {}
        for w, ranking in zip(weights, (dense, claimed), strict=True):
            for rank, (doc, _) in enumerate(ranking):
                fused[doc] = fused.get(doc, 0.0) + w / (rrf_k + rank + 1.0)
        want = sorted(fused.items(), key=lambda kv: -kv[1])[:k]
    check(
        "the answer is the fusion of the two certified lists",
        [(h["id"], h["score"]) for h in cert["hits"]] == [(d, float(s).hex()) for d, s in want],
    )
    return checks


# ---- signatures: Ed25519 (RFC 8032), verification only -----------------------------------------------------------

_P = 2**255 - 19
_L = 2**252 + 27742317777372353535851937790883648493
_D = -121665 * pow(121666, _P - 2, _P) % _P
_I = pow(2, (_P - 1) // 4, _P)


def _padd(a, b):
    A, B = (a[1] - a[0]) * (b[1] - b[0]) % _P, (a[1] + a[0]) * (b[1] + b[0]) % _P
    C, D = 2 * a[3] * b[3] * _D % _P, 2 * a[2] * b[2] % _P
    E, F, G, H = B - A, D - C, D + C, B + A
    return (E * F % _P, G * H % _P, F * G % _P, E * H % _P)


def _pmul(s, pt):
    r = (0, 1, 1, 0)
    while s > 0:
        if s & 1:
            r = _padd(r, pt)
        pt = _padd(pt, pt)
        s >>= 1
    return r


def _x_of(y, sign):
    if y >= _P:
        return None
    x2 = (y * y - 1) * pow(_D * y * y + 1, _P - 2, _P) % _P
    if x2 == 0:
        return None if sign else 0
    x = pow(x2, (_P + 3) // 8, _P)
    if (x * x - x2) % _P:
        x = x * _I % _P
    if (x * x - x2) % _P:
        return None
    return _P - x if (x & 1) != sign else x


def _pt(s):
    if len(s) != 32:
        return None
    y = int.from_bytes(s, "little")
    sign, y = y >> 255, y & ((1 << 255) - 1)
    x = _x_of(y, sign)
    return None if x is None else (x, y, 1, x * y % _P)


_GY = 4 * pow(5, _P - 2, _P) % _P
_G = (_x_of(_GY, 0), _GY, 1, _x_of(_GY, 0) * _GY % _P)


def ed25519_verify(public: bytes, message: bytes, signature: bytes) -> bool:
    if len(public) != 32 or len(signature) != 64:
        return False
    a, r = _pt(public), _pt(signature[:32])
    s = int.from_bytes(signature[32:], "little")
    if a is None or r is None or s >= _L:
        return False
    h = int.from_bytes(hashlib.sha512(signature[:32] + public + message).digest(), "little") % _L
    lhs, rhs = _pmul(s, _G), _padd(r, _pmul(h, a))
    return (lhs[0] * rhs[2] - rhs[0] * lhs[2]) % _P == 0 and (
        lhs[1] * rhs[2] - rhs[1] * lhs[2]
    ) % _P == 0


DOMAIN = b"annex-certificate-signature/1\n"


def signature_checks(cert: dict, trust: list[str]) -> list[tuple[str, bool, str]]:
    sig = cert.get("signature")
    if sig is None:
        if trust:
            return [
                ("signature (a trusted key was required)", False, "the certificate is not signed")
            ]
        return [("not signed: integrity of the data only, no issuer", True, "")]
    body = {k: v for k, v in cert.items() if k != "signature"}
    msg = DOMAIN + json.dumps(
        body, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("ascii")
    try:
        public, value = bytes.fromhex(sig["public_key"]), bytes.fromhex(sig["value"])
        valid = (
            sig["alg"] == "ed25519"
            and len(public) == 32
            and sig.get("key_id") == hashlib.sha256(public).hexdigest()[:16]
            and ed25519_verify(public, msg, value)
        )
    except (KeyError, TypeError, ValueError, AttributeError):
        return [("signature is well formed", False, "")]
    if not valid:
        return [("signature is valid", False, "does not verify over the certificate")]
    kid = hashlib.sha256(public).hexdigest()[:16]
    if trust:
        return [
            (
                f"signature is valid and the key {kid} is trusted",
                public.hex() in trust,
                "not one of the trusted keys",
            )
        ]
    return [
        (f"signature is valid (key {kid}); issuer NOT checked: pass --trust <public key>", True, "")
    ]


def main(argv: list[str]) -> int:
    args, trust, paths = argv[1:], [], []
    i = 0
    while i < len(args):
        if args[i] == "--trust" and i + 1 < len(args):
            trust.append(args[i + 1].strip().lower())
            i += 2
        else:
            paths.append(args[i])
            i += 1
    if len(paths) != 1:
        print(__doc__)
        return 2
    try:
        with open(paths[0], encoding="utf-8") as fh:
            bundle = json.load(fh)
        checks = verify(bundle)
        checks += signature_checks(bundle["certificate"], trust)
    except (
        KeyError,
        TypeError,
        ValueError,
        AttributeError,
        IndexError,
        ArithmeticError,
        RecursionError,
    ) as exc:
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
