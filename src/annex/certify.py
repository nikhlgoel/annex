"""Certified search: an exact answer that carries what is needed to check it.

``Collection.search(vector, k=..., certify=True)`` returns the usual hits and a *certificate*: a plain,
JSON-serialisable record of the claim ("these are the exact ``k`` nearest, by the canonical score, of this scope,
at this snapshot"), of what was read to establish it, and of the numbers the proof rests on. ``Collection.verify``
checks a certificate **without using the search path**: no planner, no index, no fast pass and no kernel. It
rebuilds the scope from the version table, recomputes the returned distances from their definition (a sequential
float64 chain, in plain Python), recomputes *every other row's* distance a second way (NumPy, with a bound on its
rounding), and settles every row that bound cannot settle by the definition itself. It fails if any row outside the answer
is nearer than the k-th hit, or as near and first by the engine's tie rule. So a bug in the engine's pruning, in an index
or in a kernel cannot pass: it is caught by arithmetic the engine did not do.

What a certificate does and does not say (PROVE rules R1, R3, R6):

* It speaks for one query: a vector, a filter, a snapshot. A text or hybrid query gets a ``claim: "exact_hybrid"``
  certificate (see :mod:`annex.certify_hybrid`); the dense stage inside it is an ordinary certificate of this kind.
* "Exact" is relative to the canonical score (``annex.kernel`` docstring), identical on every machine. Rows outside the
  answer whose canonical distance *equals* the k-th hit's are reported as ``ties_within_rounding`` and are not failures
  when they come after it by the engine's tie rule. A row strictly nearer, however slightly, is a wrong answer.
* The tie rule is **insertion order: the lower birth sequence first**. The engine orders by row key, which is the same order:
  every write takes the next sequence number and the next key, and a rebuild or a reopen renumbers keys in that order. The
  birth sequence of every row is in the bundle and under the scope digest, so a verifier with no database applies the same
  rule, to certificates of any age.
* A certificate is untrusted input: its numbers must have their exact JSON types (an integer is not ``"2"``, ``2.0`` or
  ``true``), and its filter is plain JSON (:func:`certificate_filter`), so what is signed is what the verifier recompiles.
* The scope is named by a digest of ``(document id, birth sequence)`` of every visible row, so a certificate cannot be
  replayed against a different set of rows. In ``annex-certificate/2`` it is SHA-256 of ``annex-scope-digest/2\n`` and
  then, for each row in sorted order of ``(id, birth)`` (ids by code point), the id's UTF-8 length as 8 little-endian
  bytes, those bytes, and the birth as 8 little-endian bytes. ``annex-certificate/1`` hashed Python's ``repr`` of each
  pair and a newline; ``repr`` escapes what the running Python's Unicode tables do not know, so such a certificate over
  a newly added character verifies only where those tables agree with the issuer's. It is still verified, never issued.
* A certificate for a caller confined to some scopes has ``numbering: "scope"``: a row's birth is its record version, which
  counts its own scope's writes, and ``snapshot`` is an opaque number that the collection reads back
  (:class:`annex.mvcc.SnapshotNames`). A commit sequence in either place, the digests included (a digest of one row and
  a number can be searched), would count other tenants' writes.
"""

from __future__ import annotations

import base64
import hashlib
import math
import struct
import threading
from bisect import insort
from collections import OrderedDict
from collections.abc import Callable, Iterator, Sequence
from itertools import chain
from operator import itemgetter
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np

from .errors import AnnexError, QueryError
from .index.space import ExactSpace
from .mvcc import Snapshot
from .query.filter import compile_filter
from .types import Metric

if TYPE_CHECKING:  # pragma: no cover
    from .db import Collection
    from .mvcc import Version

FORMAT = "annex-certificate/2"
FORMAT_1 = "annex-certificate/1"  # still verified, never issued: see the scope digest above
FORMATS = (FORMAT, FORMAT_1)
# so that not even an empty scope reads the same under both names
_SCOPE_DOMAIN = b"annex-scope-digest/2\n"
CANONICAL = "annex-canonical-f64-v1"
_U64 = 2.0**-53
_R = TypeVar("_R")


def read_scope(col: Collection, snap: int, build: Callable[[list[tuple[int, Any]]], _R]) -> _R:
    """Run ``build`` over the versions visible at ``snap`` without holding the collection lock while it runs.

    The certificate names the filter and the verifier reads every vector of the scope, so work done under the lock is
    work any caller allowed to verify could make as long as it likes (L31). Under the lock only the version table is
    walked, with integer comparisons, and the snapshot is pinned so that vacuum cannot drop what the certificate covers
    (it reads the horizon under the same lock). ``build`` then evaluates filters and reads vectors with no lock held.

    An erasure removes versions a pin cannot protect and a rebuild renumbers keys, so, as :meth:`Collection._consistent_read`
    does, the epoch is read before and after; if it moved, ``build`` runs again under the lock, where nothing can change.
    """
    with col._lock:
        pin = Snapshot(col._snapshots, snap)
        epoch = col._epoch
        items = [(key, ver) for key, ver in col._versions.items() if ver.born <= snap < ver.dead]
    try:
        if not epoch & 1:
            try:
                out = build(items)
            except Exception:
                if col._epoch == epoch:
                    raise
            else:
                if col._epoch == epoch:
                    return out
        with col._lock:
            items = [
                (key, ver) for key, ver in col._versions.items() if ver.born <= snap < ver.dead
            ]
            return build(items)
    finally:
        pin.close()


def _gamma64(n: int) -> float:
    return n * _U64 / (1.0 - n * _U64)


def count_field(value: Any, name: str, *, least: int = 0) -> int:
    """An integer field of a certificate, exactly as JSON gives it: an ``int``, not a string, a float or a boolean
    (``int("2")`` and ``int(2.5)`` would let a certificate claim one thing and be checked as another)."""
    if type(value) is not int or value < least:
        raise TypeError(f"{name} must be an integer of at least {least}, got {value!r}")
    return value


def number_field(value: Any, name: str) -> float:
    """A real-valued field of a certificate (``rrf_k``, a weight): a finite, non-negative JSON number, not a string or a
    boolean."""
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise TypeError(f"{name} must be a finite, non-negative number, got {value!r}")
    return float(value)


_OPERAND_LISTS = ("$in", "$nin", "$between")


def certificate_filter(spec: Any) -> Any:
    """The filter a certificate carries: a plain JSON copy of ``spec`` that compiles to the same predicate, so what is
    signed, what is exported and what a verifier recompiles are one thing (and a caller who later changes its own dict
    does not change the certificate).

    NumPy integers, booleans, strings and 64-bit floats become the Python values they equal; a set or tuple holding the
    operands of ``$in``, ``$nin`` or ``$between`` becomes a list (the operator reads it the same way). Refused with
    :class:`QueryError`, because JSON cannot carry them or the predicate would change on the way: NaN and infinities,
    narrower NumPy floats (a ``float32`` compares in float32, its JSON value would not), a tuple anywhere else (a tuple never
    equals the list that JSON makes of it), a non-string key, and any other type."""
    return _plain(spec, None)


def _plain(value: Any, op: str | None) -> Any:
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float or isinstance(value, np.float64):
        if not math.isfinite(value):
            raise QueryError(
                f"a certified search's filter cannot hold {float(value)!r}: JSON has no such number"
            )
        return float(value)
    if isinstance(value, np.bool_ | np.integer | np.str_):
        return value.item()
    if isinstance(value, dict):
        out = {}
        for key, sub in value.items():
            if type(key) is not str:
                raise QueryError(f"a certified search's filter has a non-string key {key!r}")
            out[key] = _plain(sub, key)
        return out
    if isinstance(value, list):
        return [_plain(v, None) for v in value]
    if op in _OPERAND_LISTS and isinstance(value, tuple | set | frozenset):
        items = [_plain(v, None) for v in value]
        if isinstance(value, tuple):
            return items
        # a set has no order of its own: sort it so the certificate (and its signature) is the same every time
        return sorted(items, key=lambda v: (type(v).__name__, repr(v)))
    raise QueryError(
        f"a certified search's filter must be plain JSON values; {type(value).__name__} {value!r} is not"
        + (" (pass a Python number)" if isinstance(value, np.generic) else "")
    )


def read_snapshot(col: Collection, cert: dict[str, Any]) -> tuple[int, Callable[[Any], int]]:
    """The sequence number a certificate's ``snapshot`` stands for (-1: a name this collection never gave out), and what
    numbers a row's birth in it."""
    snap = count_field(cert["snapshot"], "snapshot")
    numbering = cert.get("numbering")
    if numbering is None:
        return snap, lambda ver: int(ver.born)
    if numbering != "scope":
        raise ValueError(f"unknown numbering {numbering!r}")
    seq = col._snapshot_names.seq(snap)
    if seq is None or seq > col.current_seq:
        seq = -1
    return seq, lambda ver: int(ver.version)


#: rows hashed per step: a digest then needs a small buffer (that stays in the CPU's cache), not a second copy of the scope
_CHUNK = 1024


def scope_digest(pairs: Sequence[tuple[str, int]], fmt: str = FORMAT) -> str:
    """Digest of the scope: every visible row as ``(document id, birth sequence)``, in sorted order, as a certificate
    of format ``fmt`` defines it."""
    return _sorted_digest(sorted((doc_id, int(born)) for doc_id, born in pairs), fmt)


def _sorted_digest(ordered: list[tuple[str, int]], fmt: str = FORMAT) -> str:
    h = hashlib.sha256(b"" if fmt == FORMAT_1 else _SCOPE_DOMAIN)
    u64 = struct.Struct("<Q").pack
    for at in range(0, len(ordered), _CHUNK):
        part = ordered[at : at + _CHUNK]
        if fmt == FORMAT_1:  # ``repr`` of each pair and a newline, formatted in one call
            h.update((("(%r, %d)\n" * len(part)) % tuple(chain.from_iterable(part))).encode())
            continue
        framed = [
            u64(len(raw := doc_id.encode("utf-8"))) + raw + u64(birth) for doc_id, birth in part
        ]
        h.update(b"".join(framed))
    return h.hexdigest()


def vectors_digest(rows: np.ndarray, order: np.ndarray | None = None) -> str:
    """Digest of the scope's vectors as stored (float32, little endian), rows in the order of :func:`scope_digest`: that of
    ``rows`` itself, or of ``rows[order]``."""
    h = hashlib.sha256()
    for at in range(0, len(rows) if order is None else len(order), _CHUNK):
        part = rows[at : at + _CHUNK] if order is None else rows[order[at : at + _CHUNK]]
        h.update(np.ascontiguousarray(part, dtype="<f4").reshape(-1).view(np.uint8))
    return h.hexdigest()


class ScopeDigests:
    """The digests of the scopes a collection has certified lately, so that certifying a scope again does not read it again.

    A digest is a function of the rows it covers, and a row never changes under its key: an overwrite takes a new key, a
    delete or a vacuum takes a key out of the set, and keys are not reused. Only an erasure (which wipes rows) and an index
    rebuild (which renumbers them) break that, and both move the collection's epoch. So an entry is named by the exact set
    of keys and by the epoch: nothing has to be invalidated on a write, and a wrong set can only miss. The collection also
    empties the cache when an erasure or a rebuild starts.

    After a write the digests are computed again (a digest is one hash over all the rows in order), but the rows need not
    be sorted again: the order of the last scope is kept, and the few new rows are placed into it.

    An entry holds two hashes and an order holds row keys: no id, text or vector. Only certifying uses either: a verifier
    reads and sorts every row, always.
    """

    LIMIT = 64

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple[str, bytes], tuple[int, str]] = OrderedDict()
        self._order: tuple[int, np.ndarray] | None = None

    def __len__(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._order = None

    def get(
        self, col: Collection, epoch: int, kind: str, keys: np.ndarray, compute: Callable[[], str]
    ) -> str:
        """The ``kind`` digest of the rows at ``keys`` (ascending), from the cache or from ``compute()``. ``epoch`` is the
        collection's, read before the first of the rows that ``compute`` uses."""
        name = (kind, hashlib.sha256(np.ascontiguousarray(keys, dtype="<i8").tobytes()).digest())
        with self._lock:
            hit = self._entries.get(name)
            if hit is not None and hit[0] == epoch:
                self._entries.move_to_end(name)
                return hit[1]
        value = compute()
        with self._lock:
            # an erasure or a rebuild that overlapped (or is under way: an odd epoch) may have changed the rows as they
            # were read. The epoch moves before the cache is emptied, so nothing of the old rows is stored after that
            if not epoch & 1 and col._epoch == epoch:
                self._entries[name] = (epoch, value)
                while len(self._entries) > self.LIMIT:
                    self._entries.popitem(last=False)
        return value

    def order(self, col: Collection, epoch: int, keys: np.ndarray) -> np.ndarray:
        """``keys`` (ascending) in the order of the digests, by ``(id, birth)``. ``epoch`` as for :meth:`get`."""
        versions = col._versions

        def rank(key: int) -> tuple[str, int]:
            ver = versions[key]
            return ver.doc_id, ver.born

        last = self._order
        known = last[1] if last is not None and last[0] == epoch else keys[:0]
        if not keys.size:
            return keys
        wanted = np.zeros(int(max(keys[-1], known.max(initial=0))) + 1, dtype=bool)
        wanted[keys] = True
        placed = known[wanted[known]]
        wanted[placed] = False
        fresh = np.flatnonzero(wanted).tolist()
        if not fresh:
            return placed
        if len(fresh) > max(64, keys.size // 64):
            out = sorted(keys.tolist(), key=rank)
        else:
            out = placed.tolist()
            for key in fresh:
                insort(out, key, key=rank)
        order = np.array(out, dtype=np.int64)
        with self._lock:
            # (the order of a small part of the collection does not replace that of the whole)
            if not epoch & 1 and col._epoch == epoch and 2 * order.size >= known.size:
                self._order = (epoch, order)
        return order


class CertifiedRows:
    """The rows at ``keys`` (ascending, visible at one snapshot) as a certificate names them. Reads nothing that
    :class:`ScopeDigests` can answer for."""

    def __init__(
        self, col: Collection, keys: np.ndarray | Sequence[int], *, numbered: bool = False
    ) -> None:
        self._col = col
        self._numbered = numbered  # by each scope's own versions, as a confined caller is told
        # of every row read below: `_order` is kept from one digest to the next
        self._epoch = col._epoch
        self.keys = np.asarray(keys, dtype=np.int64)
        self._sorted: np.ndarray | None = None

    def __len__(self) -> int:
        return int(self.keys.size)

    def _order(self) -> np.ndarray:
        if self._sorted is None:
            self._sorted = self._col._scope_digests.order(self._col, self._epoch, self.keys)
        return self._sorted

    def _rows(self) -> Iterator[Version]:
        return map(self._col._versions.__getitem__, self._order().tolist())

    def _digest(self, kind: str, compute: Callable[[], str]) -> str:
        return self._col._scope_digests.get(self._col, self._epoch, kind, self.keys, compute)

    def scope(self) -> str:
        if self._numbered:  # (the order is the same: one snapshot sees an id once)
            return self._digest(
                "scope:version",
                lambda: _sorted_digest([(ver.doc_id, ver.version) for ver in self._rows()]),
            )
        return self._digest(
            "scope", lambda: _sorted_digest([(ver.doc_id, ver.born) for ver in self._rows()])
        )

    def insertion_order(self) -> str:
        """Digest of the ids in insertion order, the tie rule. A claim numbered by versions signs it, because those
        numbers do not order rows of different scopes."""
        versions = self._col._versions
        return self._digest(
            "order", lambda: framed_digest([versions[k].doc_id for k in self.keys.tolist()])
        )

    def vectors(self) -> str:
        space = self._col._index.space
        assert isinstance(space, ExactSpace)  # certify=True is refused for other spaces
        return self._digest("vectors", lambda: vectors_digest(space.data, self._order()))

    def texts(self) -> str:
        return self._digest(
            "texts", lambda: framed_digest([ver.text or "" for ver in self._rows()])
        )


def framed_digest(texts: Sequence[str]) -> str:
    """Digest of ``texts`` in the given order, each framed by its length so no two lists collide."""
    h = hashlib.sha256()
    for text in texts:
        raw = text.encode("utf-8")
        h.update(len(raw).to_bytes(8, "little"))
        h.update(raw)
    return h.hexdigest()


def stored_rows(col: Collection, keys: list[int]) -> np.ndarray:
    """A copy of the stored float32 vectors at ``keys``, one row each, for a verifier or a bundle."""
    space = col._index.space
    if not keys:
        return np.empty((0, col.config.dim), np.float32)
    if isinstance(space, ExactSpace):
        return space.data[np.array(keys, dtype=np.int64)]
    return np.stack([np.array(space.get(key), dtype=np.float32) for key in keys])


def build_certificate(
    col: Collection,
    proof: dict[str, Any],
    dense: list[tuple[int, float]],
    query: np.ndarray,
    k: int,
    snap: int,
    flt: dict | None,
    keys: np.ndarray,
    name: int | None = None,
) -> dict[str, Any]:
    """The certificate of an exact search that has just run (``proof`` comes from :func:`annex.kernel.exact_topk`).
    ``name`` is what to call the snapshot for a confined caller; the rows are then numbered by their versions."""
    from . import kernel  # local: kernel imports nothing from here

    versions = col._versions
    scope = CertifiedRows(col, keys, numbered=name is not None)
    rows = len(scope)
    per_row = int(proof.get("bytes_per_row", col.config.dim * 4))
    fast = proof.get("method") == "fast_pass_with_bound"
    return {
        "format": FORMAT,
        "claim": "exact_top_k",
        "canonical": CANONICAL,
        "metric": col.metric.value,
        "dim": col.config.dim,
        "k": int(k),
        "returned": len(dense),
        "snapshot": int(snap) if name is None else name,
        **({} if name is None else {"numbering": "scope"}),
        "filter": certificate_filter(flt),
        "query_sha256": hashlib.sha256(
            np.ascontiguousarray(query, dtype=np.float32).tobytes()
        ).hexdigest(),
        "scope": {
            "rows": rows,
            "digest": scope.scope(),
            "vectors_sha256": scope.vectors(),
            **({} if name is None else {"order_sha256": scope.insertion_order()}),
        },
        "method": proof.get("method", "every_row_canonical"),
        "work": {
            "fast_pass_bytes": rows * per_row if fast else 0,
            "canonical_rows": int(proof.get("candidates", rows)),
            "skipped_by_bound": rows - int(proof.get("candidates", rows)),
            "full_scan_bytes": rows * per_row,
        },
        "bound": {
            "g": proof.get("g"),
            "a": proof.get("a"),
            "threshold": proof.get("threshold"),
        },
        "hits": [
            {"id": versions[int(key)].doc_id, "distance": float(dist).hex()} for key, dist in dense
        ],
        "kernel": {
            k_: v for k_, v in kernel.info().items() if k_ in ("backend", "isa", "native_version")
        },
    }


def _canonical_py(x: np.ndarray, q: np.ndarray, metric: Metric) -> float:
    """The canonical distance by its definition, in plain Python floats: a sequential float64 chain."""
    s = 0.0
    if metric is Metric.L2:
        for a, b in zip(x.tolist(), q.tolist(), strict=True):
            t = float(a) - float(b)
            s += t * t
        return s
    for a, b in zip(x.tolist(), q.tolist(), strict=True):
        s += float(a) * float(b)
    return -s if metric is Metric.DOT else 1.0 - s


def verify_certificate(
    col: Collection,
    cert: dict[str, Any],
    vector,
    confine: dict | None = None,
    trusted_keys: list[str] | None = None,
) -> dict[str, Any]:
    """Check ``cert`` for ``vector`` against the rows of ``col``, without the search path. Returns a report;
    ``report["ok"]`` is true only if every check passed. A certificate is untrusted input: whatever is wrong with
    it (missing fields, wrong types) gives ``ok`` false and a reason, never an exception."""
    checks: list[tuple[str, bool, str]] = []
    try:
        report = _dispatch(col, cert, vector, checks, confine)
        return _with_signature(report, cert, trusted_keys)
    except (
        KeyError,
        TypeError,
        AttributeError,
        ValueError,
        IndexError,
        ArithmeticError,  # includes ZeroDivisionError and OverflowError
        RecursionError,
        AnnexError,  # a hostile filter in the certificate: the engine's own refusal is a failed check
    ) as exc:
        checks.append(("well-formed", False, f"{type(exc).__name__}: {exc}"))
        return {"ok": False, "checks": checks}


def _dispatch(col, cert, vector, checks, confine) -> dict[str, Any]:
    if cert.get("claim") == "exact_hybrid":
        from .certify_hybrid import verify_hybrid

        return verify_hybrid(col, cert, vector, checks, confine)
    if vector is None:
        checks.append(("query", False, "a query vector is needed"))
        return {"ok": False, "checks": checks}
    return _verify(col, cert, vector, checks, confine)


def _with_signature(
    report: dict[str, Any], cert: dict[str, Any], trusted_keys: list[str] | None
) -> dict[str, Any]:
    """Add the signature to the report. A signature that does not verify fails the certificate; with ``trusted_keys`` a
    certificate that is unsigned, or signed by another key, fails too (origin, not only integrity)."""
    from .signing import check_signature

    sig = check_signature(cert, trusted_keys)
    report["signature"] = sig
    if sig["present"] or trusted_keys is not None:
        ok = sig["valid"] if sig["present"] else False
        if trusted_keys is not None:
            ok = ok and bool(sig["trusted"])
        detail = (
            "not signed"
            if not sig["present"]
            else f"key {sig['key_id']}, {'trusted' if sig['trusted'] else 'origin not checked' if sig['trusted'] is None else 'NOT a trusted key'}"
        )
        report["checks"].append(("signature", ok, detail))
        report["ok"] = bool(report["ok"]) and ok
    return report


def _verify(
    col: Collection,
    cert: dict[str, Any],
    vector,
    checks: list[tuple[str, bool, str]],
    confine: dict | None = None,
) -> dict[str, Any]:

    def check(name: str, ok: bool, detail: str = "") -> bool:
        checks.append((name, bool(ok), detail))
        return bool(ok)

    report: dict[str, Any] = {"ok": False, "checks": checks}
    if not check(
        "format",
        cert.get("format") in FORMATS and cert.get("claim") == "exact_top_k",
        str(cert.get("format")),
    ):
        return report
    if not check(
        "canonical definition", cert.get("canonical") == CANONICAL, str(cert.get("canonical"))
    ):
        return report
    metric = Metric(cert["metric"])
    dim = count_field(cert["dim"], "dim", least=1)
    k = count_field(cert["k"], "k", least=1)
    snap, number = read_snapshot(col, cert)
    certified_rows = count_field(cert["scope"]["rows"], "scope.rows")
    if not check("same collection shape", metric is col.metric and dim == col.config.dim):
        return report
    q = col._prepare(vector)
    check(
        "query matches",
        hashlib.sha256(np.ascontiguousarray(q, dtype=np.float32).tobytes()).hexdigest()
        == cert["query_sha256"],
    )
    if not check(
        "snapshot is not in the future",
        0 <= snap <= col.current_seq,
        f"{snap} against {col.current_seq}" if cert.get("numbering") is None else "",
    ):
        return report
    filt = compile_filter(cert["filter"])  # null when there was none, never absent
    # a confined verifier (a tenant's) only ever sees the rows it may read, whatever filter the certificate names
    fence = compile_filter(confine) if confine else None

    # the scope, from the version table alone: (id, number) of every row and the stored vectors, one row each, both in
    # insertion order (by row key: keys only grow, and a rebuild renumbers them in the same order)
    def scope(items: list[tuple[int, Any]]) -> tuple[list[tuple[str, int]], np.ndarray]:
        found = sorted(
            (
                (key, ver)
                for key, ver in items
                if filt.predicate(ver.metadata) and (fence is None or fence.predicate(ver.metadata))
            ),
            key=itemgetter(0),
        )
        return (
            [(ver.doc_id, number(ver)) for _, ver in found],
            stored_rows(col, [int(key) for key, _ in found]),
        )

    rows, vectors = read_scope(col, snap, scope)
    check(
        "scope size",
        len(rows) == certified_rows,
        f"{len(rows)} rows now, {certified_rows} certified",
    )
    order = sorted(range(len(rows)), key=rows.__getitem__)
    check(
        "scope digest",
        _sorted_digest([rows[i] for i in order], cert["format"]) == cert["scope"]["digest"],
    )
    check(
        "the scope's vectors are the certified ones",
        vectors_digest(vectors, np.array(order, dtype=np.int64)) == cert["scope"]["vectors_sha256"],
    )

    if (
        cert.get("numbering") is None
    ):  # (a claim that signs an order is numbered by versions, and says so)
        check("numbering is stated", "order_sha256" not in cert["scope"])
    else:
        check(
            "insertion order is the certified one",
            framed_digest([doc_id for doc_id, _ in rows]) == cert["scope"]["order_sha256"],
        )

    hits = cert["hits"]
    check(
        "count",
        len(hits) == min(k, len(rows)) == count_field(cert["returned"], "returned"),
        f"{len(hits)} hits for k={k} over {len(rows)} rows",
    )
    by_id = {doc_id: i for i, (doc_id, _) in enumerate(rows)}
    if not check("hits are distinct", len({h["id"] for h in hits}) == len(hits)):
        return report
    if not check("hits are in scope", all(h["id"] in by_id for h in hits)) or not rows:
        report["ok"] = all(ok for _, ok, _ in checks)
        return report

    # returned distances: from their definition, bit for bit
    returned: list[float] = []
    exact_all = True
    for h in hits:
        d = _canonical_py(vectors[by_id[h["id"]]], q, metric)
        returned.append(d)
        exact_all &= d.hex() == h["distance"]
    check("returned distances are the canonical values", exact_all)
    # equal distances keep insertion order, which is the order of `rows`
    ranked = [(returned[i], by_id[h["id"]]) for i, h in enumerate(hits)]
    check("order", all(ranked[i] < ranked[i + 1] for i in range(len(ranked) - 1)))

    # completeness. Every other row, a second way (float64, NumPy's own summation order), with a bound on how far
    # rounding can move that value from the canonical one. A row the bound puts clearly beyond the k-th hit is settled;
    # a row the bound puts clearly before it is a wrong answer. Every row in between is settled by the canonical
    # definition itself, as the returned rows were: nearer by any amount is a wrong answer, equal is a tie and must come
    # after the k-th hit by the tie rule. Rounding never excuses a nearer row.
    if hits:
        kth, kth_at = ranked[-1]
        got = {h["id"] for h in hits}
        X = vectors.astype(np.float64)
        q64 = q.astype(np.float64)
        if metric is Metric.L2:
            d_all = ((X - q64) ** 2).sum(axis=1)
            scale = d_all
        else:
            p = X @ q64
            d_all = -p if metric is Metric.DOT else 1.0 - p
            scale = np.linalg.norm(X, axis=1) * float(np.linalg.norm(q64))
        tol = 4.0 * _gamma64(dim + 3) * np.abs(scale) + dim * 2.0**-100 + 4.0 * _U64 * np.abs(d_all)
        nearer = 0
        ties = 0
        recomputed = 0
        worst = None
        # (a NaN compares false, so it is not settled here: recomputed below)
        for i in np.flatnonzero(~(d_all > kth + tol)).tolist():
            doc_id = rows[i][0]
            if doc_id in got:
                continue
            if d_all[i] < kth - tol[i]:
                wrong = True
            else:
                recomputed += 1
                d = _canonical_py(vectors[i], q, metric)
                wrong = d < kth or (d == kth and i < kth_at)
                ties += int(d == kth and not wrong)
            if wrong:
                nearer += 1
                worst = doc_id if worst is None else worst
        check(
            "no row outside the answer is nearer than the k-th hit",
            nearer == 0,
            f"{nearer} nearer (or as near and first by the tie rule), first: {worst}"
            if nearer
            else "",
        )
        report["ties_within_rounding"] = ties
        report["rows_recomputed_canonically"] = recomputed
        report["rows_checked"] = len(rows)
    report["ok"] = all(ok for _, ok, _ in checks)
    return report


def bundle_vector(vec: np.ndarray, compact: bool) -> list[float] | str:
    """A stored float32 vector in a bundle: a list of JSON numbers or, compact, its little-endian bytes in base64."""
    if compact:
        return base64.b64encode(np.ascontiguousarray(vec, dtype="<f4").tobytes()).decode("ascii")
    return np.asarray(vec, dtype=np.float32).tolist()


def export_proof_bundle(
    col: Collection,
    cert: dict[str, Any],
    vector,
    confine: dict | None = None,
    *,
    compact: bool = False,
) -> dict[str, Any]:
    """Everything ``tools/verify_certificate.py`` needs, as plain JSON: the certificate, the query as stored, and every row of
    the certified scope (id, birth sequence, the stored float32 vector). The standalone verifier imports nothing from ANNEX.

    ``compact`` writes each vector as base64 of its float32 bytes instead of a list of numbers: about a quarter of the size.
    A copy of the standalone verifier from before this option reports such a bundle as malformed; it never accepts it."""
    if cert.get("claim") == "exact_hybrid":
        from .certify_hybrid import export_hybrid_bundle

        return export_hybrid_bundle(col, cert, vector, confine, compact=compact)
    q = col._prepare(vector)
    snap, number = read_snapshot(col, cert)
    if snap < 0:
        raise QueryError("the certificate names a snapshot this collection never issued")
    filt = compile_filter(cert.get("filter"))
    fence = compile_filter(confine) if confine else None

    def scope(items: list[tuple[int, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "id": ver.doc_id,
                "born": number(ver),
                "vector": bundle_vector(col._index.space.get(key), compact),
            }
            # in insertion order, which is the tie rule
            for key, ver in sorted(items, key=itemgetter(0))
            if filt.predicate(ver.metadata) and (fence is None or fence.predicate(ver.metadata))
        ]

    rows = read_scope(col, snap, scope)
    return {"certificate": cert, "query": bundle_vector(q, compact), "rows": rows}


def require_certifiable(col: Collection, vector, text) -> None:
    """``certify=True`` applies to a dense query over exact vectors, a text query, or both (hybrid)."""
    from .index.space import ExactSpace

    if vector is None and not text:
        raise QueryError("certify=True needs a vector query, a text query, or both")
    if text and col._bm25 is None:
        raise QueryError("certify=True with text needs the text index, which this collection lacks")
    if vector is not None and not isinstance(col._index.space, ExactSpace):
        raise QueryError(
            "certify=True needs exact (float32) vectors; this collection stores product-quantised codes"
        )
