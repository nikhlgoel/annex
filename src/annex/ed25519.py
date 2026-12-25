"""Ed25519 (RFC 8032, section 5.1) in pure Python, standard library only.

This is the reference construction of the RFC, written for clarity: extended twisted-Edwards coordinates, SHA-512, a
variable-time double-and-add. It is used to sign and to verify ANNEX certificates (:mod:`annex.signing`), so that a
certificate can be checked by a party that has nothing but Python. Its outputs are checked in the test suite against the
RFC's test vectors and against OpenSSL (an independent implementation), both ways: our signatures verify there, theirs
verify here, and for the same key and message the bytes are identical (Ed25519 is deterministic).

Not constant time: signing leaks timing about the secret scalar to a local observer who can time individual operations.
Signing a certificate over a network service does not expose such timing in practice, but a deployment that signs
adversary-timed requests should hold its key in an HSM or sign through OpenSSL; verification uses only public values.
"""

from __future__ import annotations

import hashlib
import secrets

P = 2**255 - 19
Q = 2**252 + 27742317777372353535851937790883648493
_D = -121665 * pow(121666, P - 2, P) % P
_SQRT_M1 = pow(2, (P - 1) // 4, P)


def _sha512(s: bytes) -> bytes:
    return hashlib.sha512(s).digest()


def _sha512_modq(s: bytes) -> int:
    return int.from_bytes(_sha512(s), "little") % Q


def _add(a, b):
    A = (a[1] - a[0]) * (b[1] - b[0]) % P
    B = (a[1] + a[0]) * (b[1] + b[0]) % P
    C = 2 * a[3] * b[3] * _D % P
    D = 2 * a[2] * b[2] % P
    E, F, G, H = B - A, D - C, D + C, B + A
    return (E * F % P, G * H % P, F * G % P, E * H % P)


def _mul(s: int, pt):
    r = (0, 1, 1, 0)
    while s > 0:
        if s & 1:
            r = _add(r, pt)
        pt = _add(pt, pt)
        s >>= 1
    return r


def _equal(a, b) -> bool:
    return (a[0] * b[2] - b[0] * a[2]) % P == 0 and (a[1] * b[2] - b[1] * a[2]) % P == 0


def _recover_x(y: int, sign: int):
    if y >= P:
        return None
    x2 = (y * y - 1) * pow(_D * y * y + 1, P - 2, P) % P
    if x2 == 0:
        return None if sign else 0
    x = pow(x2, (P + 3) // 8, P)
    if (x * x - x2) % P != 0:
        x = x * _SQRT_M1 % P
    if (x * x - x2) % P != 0:
        return None
    if (x & 1) != sign:
        x = P - x
    return x


_GY = 4 * pow(5, P - 2, P) % P
_GX = _recover_x(_GY, 0)
assert _GX is not None
_G = (_GX, _GY, 1, _GX * _GY % P)


def _compress(pt) -> bytes:
    zinv = pow(pt[2], P - 2, P)
    x, y = pt[0] * zinv % P, pt[1] * zinv % P
    return int.to_bytes(y | ((x & 1) << 255), 32, "little")


def _decompress(s: bytes):
    if len(s) != 32:
        return None
    y = int.from_bytes(s, "little")
    sign = y >> 255
    y &= (1 << 255) - 1
    x = _recover_x(y, sign)
    return None if x is None else (x, y, 1, x * y % P)


def _expand(seed: bytes) -> tuple[int, bytes]:
    if len(seed) != 32:
        raise ValueError("an Ed25519 seed is 32 bytes")
    h = _sha512(seed)
    a = int.from_bytes(h[:32], "little")
    a &= (1 << 254) - 8
    a |= 1 << 254
    return a, h[32:]


def generate_seed() -> bytes:
    return secrets.token_bytes(32)


def public_key(seed: bytes) -> bytes:
    a, _ = _expand(seed)
    return _compress(_mul(a, _G))


def shared_secret(seed: bytes, public: bytes) -> bytes | None:
    """Diffie-Hellman between this key and another's: ``shared_secret(a, public_key(b)) == shared_secret(b, public_key(a))``,
    and nobody without one of the two seeds can compute it. ``None`` if ``public`` is not a point of the curve or has small
    order. Hash the result with both public keys before using it as a key.

    The secret scalar is a multiple of the cofactor 8, so a small-order component added to ``public`` drops out."""
    pt = _decompress(public)
    if pt is None:
        return None
    a, _ = _expand(seed)
    s = _mul(a, pt)
    return None if _equal(s, (0, 1, 1, 0)) else _compress(s)


def sign(seed: bytes, message: bytes) -> bytes:
    a, prefix = _expand(seed)
    pub = _compress(_mul(a, _G))
    r = _sha512_modq(prefix + message)
    rs = _compress(_mul(r, _G))
    h = _sha512_modq(rs + pub + message)
    s = (r + h * a) % Q
    return rs + int.to_bytes(s, 32, "little")


def verify(public: bytes, message: bytes, signature: bytes) -> bool:
    """True only for a valid signature. Never raises on malformed input: wrong lengths, points off the curve and a
    non-canonical ``s`` (``s >= L``, the malleable form) are simply invalid."""
    if len(public) != 32 or len(signature) != 64:
        return False
    a_pt = _decompress(public)
    if a_pt is None:
        return False
    rs = signature[:32]
    r_pt = _decompress(rs)
    if r_pt is None:
        return False
    s = int.from_bytes(signature[32:], "little")
    if s >= Q:
        return False
    h = _sha512_modq(rs + public + message)
    return _equal(_mul(s, _G), _add(r_pt, _mul(h, a_pt)))
