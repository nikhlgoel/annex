"""Incremental BM25 over an inverted index.

Scoring (Robertson/Sparck-Jones with the Lucene-style IDF floor)::

    idf(q)   = ln(1 + (N - df + 0.5) / (df + 0.5))
    score(d) = sum_q idf(q) * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * |d| / avgdl))

Unlike a static BM25 build, this index supports deletes and updates: postings
carry the document key, ``df`` is maintained incrementally, and removal rewrites
only the affected postings lists.

**Statistics follow the live documents, not the write history.** A document that has been superseded or deleted
stays in the postings (an older snapshot may still read it) but, once :meth:`uncount` has been called for it, no
longer contributes to ``N``, ``avgdl`` or ``df``. A live document therefore scores the same whether the index was
built fresh, grew through many updates, or was reopened (R44). A reader at an older snapshot passes ``universe``, the
keys visible there, and gets the statistics of exactly that set.

**Readers take no lock.** A writer (which holds its collection's lock) may add or drop postings while a search runs,
so no read path iterates a dictionary a writer resizes: a postings list is copied (one C-level copy) before it is
walked. The running counters (``N``, the lengths, ``df``) change together under a lock of the index's own, held for one
document's bookkeeping, so :meth:`idf` and :meth:`statistics` never mix the counters of two states. That makes them the
statistics of *some* moment, not of the caller's: a write of many documents passes through many moments. The collection
therefore reads them under its own lock (:meth:`statistics`) and passes them to :meth:`search`, or passes ``universe``.
"""

from __future__ import annotations

import math
import threading
from collections import Counter, defaultdict
from collections.abc import Callable, Collection

from .tokenizer import Tokenizer


class BM25Index:
    """Inverted index with incremental add/remove and top-k retrieval."""

    def __init__(
        self,
        tokenizer: Tokenizer | None = None,
        *,
        k1: float = 1.2,
        b: float = 0.75,
    ) -> None:
        self.tokenizer = tokenizer or Tokenizer()
        self.k1 = k1
        self.b = b
        #: guards the counters below against a reader in the middle of one document's bookkeeping. No caller's code runs
        #: under it, and it is never held while another lock is taken
        self._counters = threading.RLock()
        self._postings: dict[str, dict[int, int]] = defaultdict(dict)
        self._doc_len: dict[int, int] = {}
        self._doc_terms: dict[int, tuple[str, ...]] = {}
        # statistics are over the *counted* documents: every indexed one except those passed to uncount()
        self._uncounted: set[int] = set()
        self._n = 0
        self._total_len = 0
        self._df: Counter[str] = Counter()
        # per-group statistics: a caller confined to some groups is scored as if the index
        # held only those groups, so collection-wide df/N must not leak into its scores
        self._doc_group: dict[int, str | None] = {}
        self._group_docs: dict[str | None, int] = {}
        self._group_len: dict[str | None, int] = {}
        self._group_df: dict[str | None, Counter[str]] = {}

    # ------------------------------------------------------------------
    @property
    def num_docs(self) -> int:
        """Counted documents: the ones the statistics are over."""
        return self._n

    @property
    def avg_doc_len(self) -> float:
        with self._counters:
            return self._total_len / self._n if self._n else 0.0

    def __contains__(self, key: object) -> bool:
        return key in self._doc_len

    def add(self, key: int, text: str, group: str | None = None) -> None:
        """Index (or re-index) the document stored under internal ``key``, counted in the statistics.

        ``group`` is the document's confinement group (its scope); it only feeds the per-group
        statistics used by ``search(groups=...)``.
        """
        if key in self._doc_len:
            self.remove(key)
        tokens = self.tokenizer.tokenize(text)
        tf: dict[str, int] = defaultdict(int)
        for tok in tokens:
            tf[tok] += 1
        # searchable before it is counted, as an uncounted document is
        for term, count in tf.items():
            self._postings[term][key] = count
        self._doc_group[key] = group
        self._doc_terms[key] = tuple(tf)
        with self._counters:
            self._doc_len[key] = len(tokens)
            self._n += 1
            self._total_len += len(tokens)
            self._group_docs[group] = self._group_docs.get(group, 0) + 1
            self._group_len[group] = self._group_len.get(group, 0) + len(tokens)
            if tf:
                self._df.update(tf.keys())
                self._group_df.setdefault(group, Counter()).update(tf.keys())

    def _discount(self, key: int) -> None:
        """Take a counted document out of every statistic (its postings stay). Callers hold ``_counters``."""
        length = self._doc_len[key]
        group = self._doc_group.get(key)
        self._n -= 1
        self._total_len -= length
        self._group_len[group] -= length
        self._group_docs[group] -= 1
        dfs = self._group_df.get(group)
        for term in self._doc_terms.get(key, ()):
            self._df[term] -= 1
            if self._df[term] <= 0:
                del self._df[term]
            if dfs is not None:
                dfs[term] -= 1
                if dfs[term] <= 0:
                    del dfs[term]
        if dfs is not None and not dfs:
            del self._group_df[group]
        if self._group_docs[group] <= 0:
            del self._group_docs[group], self._group_len[group]

    def uncount(self, key: int) -> None:
        """``key`` is no longer a live document: keep it searchable (an older snapshot may read it) but stop counting it
        in ``N``, ``avgdl`` and ``df``. A no-op for an unknown or already uncounted key."""
        if key in self._doc_len and key not in self._uncounted:
            with self._counters:
                self._discount(key)
                self._uncounted.add(key)

    def remove(self, key: int) -> None:
        if key not in self._doc_len:
            return
        with self._counters:
            if key in self._uncounted:
                self._uncounted.discard(key)
            else:
                self._discount(key)
            del self._doc_len[key]
        self._doc_group.pop(key, None)
        for term in self._doc_terms.pop(key, ()):
            postings = self._postings.get(term)
            if postings is not None:
                postings.pop(key, None)
                if not postings:
                    del self._postings[term]

    # ------------------------------------------------------------------
    def _stats(
        self,
        terms: list[str],
        groups: Callable[[str], bool] | None,
        universe: Collection[int] | None,
    ) -> tuple[int, float, dict[str, int]]:
        """``(N, avgdl, df per term)`` over the documents the query is scored against: the counted ones, only those
        in accepted groups when ``groups`` is given, or (``universe``) exactly the keys of ``universe``."""
        accepted: dict[str | None, bool] = {}

        def ok(key: int) -> bool:
            if groups is None:
                return True
            g = self._doc_group.get(key)
            r = accepted.get(g)
            if r is None:
                r = accepted[g] = g is not None and bool(groups(g))
            return r

        if universe is not None:
            # keys of ``universe`` are versions a snapshot sees: a writer never changes their length or postings
            doc_len = self._doc_len
            members = [k for k in universe if k in doc_len and ok(k)]
            n = len(members)
            total = sum(map(doc_len.__getitem__, members))
            member_set = set(members)
            # (intersection walks the postings in C, in one step: a writer cannot resize them mid-walk)
            dfs = {t: len(member_set.intersection(self._postings.get(t, ()))) for t in set(terms)}
        elif groups is None:
            with self._counters:
                n, total = self._n, self._total_len
                dfs = {t: self._df.get(t, 0) for t in set(terms)}
        else:
            n, total, dfs = self._scoped_counters(set(terms), groups)
        avgdl = ((total / n) or 1.0) if n else 1.0
        return n, avgdl, dfs

    def statistics(
        self,
        terms: list[str],
        groups: Callable[[str], bool] | None = None,
        universe: Collection[int] | None = None,
    ) -> tuple[int, float, dict[str, int]]:
        """``(N, avgdl, df per term)`` that :meth:`search` would score ``terms`` with (see ``_stats``). Without
        ``universe`` these are the running counters: the caller makes sure no write is half applied while they are read."""
        return self._stats(terms, groups, universe)

    def idf(self, term: str, groups: Callable[[str], bool] | None = None) -> float:
        """IDF of ``term``; with ``groups`` over only the groups that predicate accepts. Safe beside a writer: ``N`` and
        ``df`` are of one state of the index."""
        n, _, dfs = self._stats([term], groups, None)
        df = dfs[term]
        if df == 0:
            return 0.0
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def _scoped_counters(
        self, terms: set[str], groups: Callable[[str], bool]
    ) -> tuple[int, int, dict[str, int]]:
        """``(N, total length, df per term)`` over the groups ``groups`` accepts."""
        # one state of the counters, copied: the caller's predicate runs outside the lock
        with self._counters:
            sizes = [
                (g, n, self._group_len.get(g, 0))
                for g, n in self._group_docs.items()
                if g is not None
            ]
            per_term = {
                t: [(g, dfs[t]) for g, dfs in self._group_df.items() if g is not None and t in dfs]
                for t in terms
            }
        accepted = {g for g, _, _ in sizes if groups(g)}
        return (
            sum(n for g, n, _ in sizes if g in accepted),
            sum(length for g, _, length in sizes if g in accepted),
            {t: sum(df for g, df in found if g in accepted) for t, found in per_term.items()},
        )

    def search(
        self,
        query: str,
        k: int = 10,
        *,
        allow=None,
        groups: Callable[[str], bool] | None = None,
        universe: Collection[int] | None = None,
        terms: list[str] | None = None,
        stats: tuple[int, float, dict[str, int]] | None = None,
    ) -> list[tuple[int, float]]:
        """Return the top-``k`` ``(key, score)`` pairs, highest score first.

        ``groups=None`` scores with collection-wide statistics.  A predicate over group names
        scores with the statistics of the accepted groups only (as if the index held nothing
        else) and never scores a document outside them, ungrouped ones included.

        Statistics are over the counted (live) documents. A reader at an older snapshot passes ``universe``, the keys
        visible at that snapshot, and the statistics are those of exactly that set, whatever has happened since.

        ``terms`` is ``query`` already tokenized; ``stats`` is :meth:`statistics` for those terms, taken by the caller at
        the right moment (it then decides the statistics, and ``universe`` only which keys are scored).
        """
        if terms is None:
            terms = self.tokenizer.tokenize(query)
        if not terms:
            return []
        n, avgdl, dfs = self._stats(terms, groups, universe) if stats is None else stats
        if n == 0:
            return []
        member = None if universe is None else set(universe)
        accepted: dict[str | None, bool] = {}
        scores: dict[int, float] = defaultdict(float)
        doc_len = self._doc_len
        for term in terms:
            postings = self._postings.get(term)
            df = dfs[term]
            if not postings or df == 0:
                continue
            idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
            # a copy (one C call): a writer may add to this list while it is walked
            for key, tf in postings.copy().items():
                if member is not None and key not in member:
                    continue
                if groups is not None:
                    g = self._doc_group.get(key)
                    ok = accepted.get(g)
                    if ok is None:
                        ok = accepted[g] = g is not None and bool(groups(g))
                    if not ok:
                        continue
                if allow is not None and not allow(key):
                    continue
                dl = doc_len.get(key, 0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / avgdl)
                scores[key] += idf * (tf * (self.k1 + 1.0)) / denom
        return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k]

    def stats(self) -> dict:
        return {
            "docs": self.num_docs,
            "indexed": len(self._doc_len),
            "terms": len(self._postings),
            "postings": sum(len(p) for p in self._postings.values()),
            "avg_doc_len": round(self.avg_doc_len, 2),
        }
