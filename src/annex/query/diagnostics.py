"""Filter diagnostics: say why a filter matched nothing, instead of returning an empty answer.

An agent that writes ``{"yr": 2020}``, ``{"year": "2020"}`` or ``{"venue": "neurips"}`` gets zero hits
from a correct engine, and nothing tells it the filter, not the data, was wrong. :class:`FieldStats`
keeps, per metadata field, how many stored versions hold each kind of value and, for small string
vocabularies, the values themselves; :meth:`FieldStats.diagnose` checks every condition of a filter
against them. In strict mode the search raises instead of answering.
"""

from __future__ import annotations

import difflib
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from typing import Any

import numpy as np

from ..types import Metadata

#: string values tracked per field for case diagnostics; larger vocabularies are not tracked
MAX_TRACKED_VALUES = 2_000


def _kind(v: Any) -> str:
    if isinstance(v, (bool, np.bool_)):
        return "boolean"
    if isinstance(v, (int, float, np.integer, np.floating)):
        return "number"
    if isinstance(v, str):
        return "string"
    if v is None:
        return "null"
    if isinstance(v, (list, tuple)):
        return "list"
    if isinstance(v, dict):
        return "object"
    return type(v).__name__


def _dotted(meta: Metadata, prefix: str = "") -> Iterator[str]:
    for k, v in meta.items():
        if "." in k:
            yield f"{prefix}{k}"
        elif isinstance(v, dict):
            yield from _dotted(v, f"{prefix}{k}.")


def _paths(meta: Metadata, prefix: str = "") -> Iterator[tuple[str, Any]]:
    for k, v in meta.items():
        if "." in k:
            continue  # a filter reads a dot as nesting, so it can never address this key
        path = f"{prefix}{k}"
        yield path, v
        if isinstance(v, dict):
            yield from _paths(v, path + ".")


class FieldStats:
    """Per-field value kinds and (bounded) string vocabularies over stored versions."""

    def __init__(self) -> None:
        self._kinds: dict[str, Counter] = defaultdict(Counter)
        self._strings: dict[str, Counter] = defaultdict(Counter)
        self._untracked: set[str] = set()
        self._unreachable: Counter = Counter()  # keys with a dot in them

    @classmethod
    def build(cls, metadatas: Iterable[Metadata]) -> FieldStats:
        out = cls()
        for m in metadatas:
            out.add(m)
        return out

    @classmethod
    def merged(cls, parts: Iterable[FieldStats]) -> FieldStats:
        """The statistics of several disjoint groups of documents, as one."""
        out = cls()
        for part in parts:
            for path, kinds in part._kinds.items():  # noqa: SLF001 - same class
                out._kinds[path].update(kinds)  # noqa: SLF001
            out._untracked |= part._untracked  # noqa: SLF001
            out._unreachable.update(part._unreachable)  # noqa: SLF001
            for path, vocab in part._strings.items():  # noqa: SLF001
                if path not in out._untracked:  # noqa: SLF001
                    out._strings[path].update(vocab)  # noqa: SLF001
        for path in list(out._strings):  # noqa: SLF001
            if path in out._untracked or len(out._strings[path]) > MAX_TRACKED_VALUES:  # noqa: SLF001
                out._untracked.add(path)  # noqa: SLF001
                del out._strings[path]  # noqa: SLF001
        return out

    def add(self, meta: Metadata) -> None:
        self._unreachable.update(_dotted(meta))
        for path, v in _paths(meta):
            self._kinds[path][_kind(v)] += 1
            values = v if isinstance(v, list) else [v]
            for s in values:
                if isinstance(s, str) and path not in self._untracked:
                    vocab = self._strings[path]
                    vocab[s] += 1
                    if len(vocab) > MAX_TRACKED_VALUES:
                        self._untracked.add(path)
                        del self._strings[path]

    def remove(self, meta: Metadata) -> None:
        self._unreachable.subtract(_dotted(meta))
        self._unreachable = +self._unreachable
        for path, v in _paths(meta):
            kinds = self._kinds.get(path)
            if kinds is None:
                continue
            kinds[_kind(v)] -= 1
            if kinds[_kind(v)] <= 0:
                del kinds[_kind(v)]
            if not kinds:
                del self._kinds[path]
            vocab = self._strings.get(path)
            if vocab is not None:
                for s in v if isinstance(v, list) else [v]:
                    if isinstance(s, str) and s in vocab:
                        vocab[s] -= 1
                        if vocab[s] <= 0:
                            del vocab[s]

    @property
    def fields(self) -> list[str]:
        return sorted(self._kinds)

    # ------------------------------------------------------------------
    def diagnose(self, spec: dict | None) -> list[str]:
        """Problems with ``spec`` that make it match nothing (or less than the caller meant)."""
        if not spec or not (self._kinds or self._unreachable):
            return []
        out: list[str] = []
        for field, op, rhs in _conditions(spec):
            kinds = self._kinds.get(field)
            if not kinds:
                if field in self._unreachable:
                    out.append(
                        f"field {field!r} cannot be filtered on: a dot in a filter means nesting, and the stored "
                        "key has the dot in its name"
                    )
                    continue
                if op == "$exists":
                    continue
                near = difflib.get_close_matches(field, self.fields, n=1, cutoff=0.6)
                hint = f"; did you mean {near[0]!r}?" if near else ""
                out.append(f"unknown field {field!r}: no stored document has it{hint}")
                continue
            for lit in _literals(op, rhs):
                lk = _kind(lit)
                if lk in ("null", "list", "object") or lk in kinds:
                    continue
                # True == 1 and False == 0 to the predicate, so these match
                if lk == "boolean" and "number" in kinds:
                    continue
                if (
                    lk == "number"
                    and "boolean" in kinds
                    and (op not in ("$eq", "$in", "$ne", "$nin") or lit in (0, 1))
                ):
                    continue
                held = " and ".join(sorted(kinds))
                out.append(
                    f"type mismatch on {field!r}: it holds {held} values, the filter compares the "
                    f"{lk} {lit!r}"
                )
            if op in ("$eq", "$in", "$ne", "$nin"):
                vocab = self._strings.get(field)
                for lit in _literals(op, rhs):
                    if isinstance(lit, str) and vocab is not None and lit not in vocab:
                        same = [s for s in vocab if s.casefold() == lit.casefold()]
                        if same:
                            out.append(
                                f"{lit!r} is not a value of {field!r}; {same[0]!r} differs only in case"
                            )
        return list(dict.fromkeys(out))


def _conditions(node: Any) -> Iterator[tuple[str, str, Any]]:
    if not isinstance(node, dict):
        return
    for key, value in node.items():
        if key in ("$and", "$or"):
            for sub in value if isinstance(value, list) else []:
                yield from _conditions(sub)
        elif key == "$not":
            yield from _conditions(value)
        elif key.startswith("$"):
            continue
        elif isinstance(value, dict) and any(k.startswith("$") for k in value):
            for op, rhs in value.items():
                yield key, op, rhs
        else:
            yield key, "$eq", value


def _literals(op: str, rhs: Any) -> list[Any]:
    if op in ("$in", "$nin", "$between") and isinstance(rhs, (list, tuple, set)):
        return list(rhs)
    if op in ("$exists", "$regex", "$contains"):
        return []
    return [rhs]
