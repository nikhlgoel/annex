"""Exception hierarchy for Annex.

Every failure mode the engine can surface is a subclass of :class:`AnnexError`,
so embedding applications can guard the whole engine with a single ``except``.
"""

from __future__ import annotations


class AnnexError(Exception):
    """Base class for every Annex failure."""


class AuthorizationError(AnnexError):
    """The caller's principal has no authority for the scope, collection or operation."""


class RateLimited(AnnexError):
    """The principal used up its per-minute allowance; it heals with time (``retry_after``)."""

    def __init__(self, message: str, retry_after: float) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class QuotaExceeded(AnnexError):
    """The principal's record quota is full; unlike a rate limit it does not heal with time."""


class ConfigError(AnnexError):
    """Invalid engine / collection configuration."""


class SchemaError(AnnexError):
    """A record violates the collection schema (dimension, dtype, id type)."""


class NotFoundError(AnnexError):
    """A collection, record or snapshot does not exist."""


class ConflictError(AnnexError):
    """Write-write conflict detected by the MVCC layer."""


class TransactionError(AnnexError):
    """Illegal transaction lifecycle operation (e.g. use after commit)."""


class DatabaseLockedError(ConflictError):
    """The database directory is already open: another process or another :class:`Database` object
    holds its lock. Two objects on one directory would each keep their own state and write the same
    files, so the second open is refused; it is not retried or broken."""


class CorruptionError(AnnexError):
    """On-disk state failed an integrity check (CRC, magic, version)."""


class IndexError_(AnnexError):
    """Index build / query failure."""


class QueryError(AnnexError):
    """Malformed query: bad filter DSL, unknown field, bad k."""


class ClusterError(AnnexError):
    """Replication / consensus failure."""
