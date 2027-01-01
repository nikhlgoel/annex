"""Signed certificates: who says so.

A certificate (:mod:`annex.certify`) proves *what* is true of a set of rows. A signature says *who stands behind it*:
the holder of an Ed25519 key. Without one, anyone who can reach a certificate can write another; with one, a third party who
trusts a public key can check that a certificate came from that key's holder and was not altered.

* The signed bytes are ``annex-certificate-signature/1\\n`` followed by the **canonical JSON** of the certificate without its
  ``signature`` member: keys sorted, separators ``,`` and ``:``, ASCII only (non-ASCII as ``\\uXXXX``), no NaN or infinity.
* The signature member is ``{"alg": "ed25519", "key_id": ..., "public_key": <hex>, "value": <hex>}``; ``key_id`` is the first
  16 hex digits of the SHA-256 of the public key.
* A signature made with a key *named in the certificate itself* proves integrity only. To prove origin a verifier must hold
  the expected public key out of band and pass it as trusted; ``verify(..., trusted_keys=[...])`` and
  ``tools/verify_certificate.py --trust <public key>`` then fail on any other key, and on a certificate with no signature.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import secrets
import stat
from pathlib import Path
from typing import Any

from . import ed25519
from .errors import ConfigError
from .storage.durable import fsync
from .storage.shred import fsync_dir

DOMAIN = b"annex-certificate-signature/1\n"
ALG = "ed25519"


def canonical_bytes(cert: dict[str, Any]) -> bytes:
    """The bytes a signature covers: the certificate without its ``signature`` member, as canonical JSON."""
    body = {k: v for k, v in cert.items() if k != "signature"}
    return json.dumps(
        body, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("ascii")


def key_id(public: bytes) -> str:
    return hashlib.sha256(public).hexdigest()[:16]


class SigningKey:
    """An Ed25519 signing key (a 32-byte seed). Its ``repr`` does not show the seed."""

    __slots__ = ("_seed", "public")

    def __init__(self, seed: bytes) -> None:
        if not isinstance(seed, bytes | bytearray) or len(seed) != 32:
            raise ConfigError("a signing key is 32 bytes")
        self._seed = bytes(seed)
        self.public = ed25519.public_key(self._seed)

    @classmethod
    def generate(cls) -> SigningKey:
        return cls(ed25519.generate_seed())

    @classmethod
    def from_hex(cls, text: str) -> SigningKey:
        try:
            raw = bytes.fromhex(text.strip())
        except (ValueError, AttributeError) as exc:
            raise ConfigError("a signing key is 64 hex digits") from exc
        return cls(raw)

    @property
    def key_id(self) -> str:
        return key_id(self.public)

    @property
    def public_hex(self) -> str:
        return self.public.hex()

    def sign(self, message: bytes) -> bytes:
        return ed25519.sign(self._seed, message)

    def __repr__(self) -> str:
        return f"SigningKey(key_id={self.key_id})"

    def __reduce__(self):  # pragma: no cover - a key is never pickled by accident
        raise TypeError("a SigningKey cannot be pickled")


def _read_key_file(p: Path) -> SigningKey:
    """Read a stored key without following a symlink, and refuse one that others can read or that another user owns."""
    try:
        fd = os.open(p, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as exc:
        raise ConfigError(f"cannot read the signing key at {p}: {exc.strerror or exc}") from exc
    with os.fdopen(fd, "r", encoding="ascii", errors="replace") as fh:
        if os.name == "posix":
            st = os.fstat(fh.fileno())
            if stat.S_IMODE(st.st_mode) & 0o077:
                raise ConfigError(
                    f"{p} holds a signing key and is readable by others: chmod 600 it"
                )
            if st.st_uid != os.geteuid():
                raise ConfigError(f"{p} holds a signing key that another user owns")
        return SigningKey.from_hex(fh.read())


def load(path: str | Path) -> SigningKey:
    """Read the key stored at ``path``; unlike :func:`load_or_create` it never makes one (a missing file is a ``ConfigError``)."""
    p = Path(path)
    if not os.path.lexists(p):
        raise ConfigError(f"no signing key at {p}; this command signs with an existing key only")
    return _read_key_file(p)


def load_or_create(path: str | Path) -> SigningKey:
    """Read the key stored at ``path`` (64 hex digits), or create one there, readable by the owner only.

    Two processes creating it at once both get the same key: the key is written to a private temporary file and linked
    into place, which fails for the second one, and that one reads what the first stored. It is on the disk before it is
    used: a power cut would otherwise leave an empty file in its place.
    """
    p = Path(path)
    if os.path.lexists(p):
        return _read_key_file(p)
    key = SigningKey.generate()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="ascii") as fh:
            fh.write(key._seed.hex() + chr(10))
            fh.flush()
            fsync(fh.fileno())
        try:
            os.link(tmp, p)
        except FileExistsError:
            return _read_key_file(p)
    finally:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
    fsync_dir(p.parent)
    return key


def sign_certificate(cert: dict[str, Any], key: SigningKey) -> dict[str, Any]:
    """A copy of ``cert`` with a ``signature`` member (an existing one is replaced)."""
    body = {k: v for k, v in cert.items() if k != "signature"}
    sig = key.sign(DOMAIN + canonical_bytes(body))
    body["signature"] = {
        "alg": ALG,
        "key_id": key.key_id,
        "public_key": key.public_hex,
        "value": sig.hex(),
    }
    return body


def check_signature(cert: dict[str, Any], trusted_keys: list[str] | None = None) -> dict[str, Any]:
    """``{"present", "valid", "key_id", "trusted"}``. Never raises on a malformed signature member. ``trusted`` is ``None``
    when no trusted keys were given, else whether the signing key is one of them."""
    sig = cert.get("signature")
    out: dict[str, Any] = {
        "present": sig is not None,
        "valid": False,
        "key_id": None,
        "trusted": None,
    }
    wanted = None if trusted_keys is None else {str(k).lower() for k in trusted_keys}
    if sig is None:
        if wanted is not None:
            out["trusted"] = False
        return out
    try:
        if sig["alg"] != ALG:
            return out
        public = bytes.fromhex(sig["public_key"])
        value = bytes.fromhex(sig["value"])
        out["key_id"] = key_id(public) if len(public) == 32 else None
        out["valid"] = (
            len(public) == 32
            and sig.get("key_id") == key_id(public)
            and ed25519.verify(public, DOMAIN + canonical_bytes(cert), value)
        )
        if wanted is not None:
            out["trusted"] = public.hex() in wanted
    except (KeyError, TypeError, ValueError, AttributeError):
        out["valid"] = False
    return out
