"""A small, dependency-free analyzer, ``annex-tok-v2``.

Its definition does not depend on the runtime: the word characters and the lower-casing are tables frozen from Unicode
16.0.0 (``tables_v2.py``, ``spec/tokenizer-v2.json``), so it gives the same tokens on every machine and in every
language that implements the few lines of ``spec/TOKENIZER.md``. Certificates name this definition.

Deliberately simple and *deterministic*: lowercase, unicode-aware word split,
optional stopword removal and a light suffix stemmer.  Determinism matters more
than linguistic sophistication here - the same analyzer must run at index time
and at query time, forever, or scores stop matching.
"""

from __future__ import annotations

import re

from .tables_v2 import LOWER, UNICODE_VERSION, WORD_RANGES

DEFINITION = "annex-tok-v2"


def _word_class(ranges) -> str:
    """A regex character class made of explicit code point ranges, plus ``_`` and ``'``: no ``\\w``, so no dependence on the
    Unicode data of the Python that runs it."""
    parts = []
    for lo, hi in ranges:
        parts.append(f"\\U{lo:08x}" if lo == hi else f"\\U{lo:08x}-\\U{hi:08x}")
    return "[" + "".join(parts) + "_']+"


_WORD = re.compile(_word_class(WORD_RANGES))
# ASCII text: the same definition, spelled out. Lower-casing ASCII and the ASCII word characters are the same in every
# Unicode version and every runtime, so for ``str.isascii()`` text this is exactly ``annex-tok-v2``, three times as fast as
# going through the tables (tests/test_tokenizer_v2.py checks the two agree on every ASCII string tried).
_ASCII_WORD = re.compile(r"[0-9A-Za-z_']+")
# Text with non-ASCII characters: the precise class above has 770 ranges and is slow to scan a whole document with. A broad class
# (ASCII word characters and *every* non-ASCII character) finds candidate runs; a run that is pure ASCII is a token run as it is, and
# only a run that contains non-ASCII characters is split by the precise class. The broad class contains the precise one and ends
# only at ASCII characters that are not word characters in either, so the result is exactly the precise class's, found faster.
_BROAD = re.compile("[0-9A-Za-z_'\\u0080-\\U0010ffff]+")

DEFAULT_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "for",
        "from",
        "has",
        "have",
        "he",
        "her",
        "his",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "she",
        "that",
        "the",
        "their",
        "them",
        "there",
        "these",
        "they",
        "this",
        "to",
        "was",
        "were",
        "will",
        "with",
        "you",
        "your",
    ]
)

_SUFFIXES = (
    "ational",
    "iveness",
    "fulness",
    "ousness",
    "ization",
    "ation",
    "ingly",
    "edly",
    "ing",
    "ies",
    "ied",
    "ess",
    "ers",
    "er",
    "ly",
    "es",
    "s",
)


def stem(token: str) -> str:
    """Very light suffix stripper (a pragmatic subset of Porter step 1)."""
    if len(token) <= 3:
        return token
    for suf in _SUFFIXES:
        if token.endswith(suf) and len(token) - len(suf) >= 3:
            base = token[: -len(suf)]
            if suf in ("ies", "ied"):
                return base + "y"
            return base
    return token


UNICODE = UNICODE_VERSION


class Tokenizer:
    """Configurable analyzer used by :class:`~annex.text.bm25.BM25Index`."""

    __slots__ = ("lowercase", "stopwords", "use_stemmer", "min_length")

    def __init__(
        self,
        *,
        lowercase: bool = True,
        stopwords: frozenset[str] | None = DEFAULT_STOPWORDS,
        use_stemmer: bool = True,
        min_length: int = 1,
    ) -> None:
        self.lowercase = lowercase
        self.stopwords = stopwords or frozenset()
        self.use_stemmer = use_stemmer
        self.min_length = min_length

    def __call__(self, text: str) -> list[str]:
        return self.tokenize(text)

    def tokenize(self, text: str) -> list[str]:
        if not text:
            return []
        if text.isascii():
            raw = _ASCII_WORD.findall(text.lower() if self.lowercase else text)
        else:
            raw = []
            for run in _BROAD.findall(text.translate(LOWER) if self.lowercase else text):
                if run.isascii():
                    raw.append(run)
                else:
                    raw.extend(_WORD.findall(run))
        out: list[str] = []
        for tok in raw:
            if len(tok) < self.min_length or tok in self.stopwords:
                continue
            out.append(stem(tok) if self.use_stemmer else tok)
        return out
