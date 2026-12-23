"""Linear-time regular expressions for the ``$regex`` filter.

Python's ``re`` backtracks, so a pattern such as ``^(a+)+$`` against ``"a" * 40 + "!"``
takes hours: one search request could pin a server thread indefinitely. This module accepts
the subset of Python's syntax that has regular semantics and decides ``re.search`` on it in
time linear in the text, by simulating a Thompson NFA as a lazily built DFA (the idea behind
RE2).

Supported: literals and escapes (``\\.``, ``\\n``, ``\\t``, ``\\xHH``...), ``.``, classes ``[...]``
with ranges and negation, ``\\d \\D \\w \\W \\s \\S``, groups ``(...)``, ``(?:...)``,
``(?P<name>...)``, alternation, ``* + ?`` (greedy or lazy) and ``{m}``, ``{m,}``, ``{,n}``,
``{m,n}``, and the anchors ``^`` (start of text) and ``$`` (end of text, or before a final
newline), exactly as ``re.search`` without flags treats them.

Refused (``QueryError``): backreferences, lookarounds, ``\\b``/``\\B``/``\\A``/``\\Z``, inline
flags, atomic groups, possessive quantifiers, and patterns whose automaton would exceed
``MAX_STATES`` after expanding counted repeats.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from ..errors import QueryError

MAX_PATTERN = 1000
MAX_STATES = 5000
MAX_DEPTH = 64
_CACHE_LIMIT = 4096  # DFA states kept per pattern; the automaton is rebuilt when exceeded
#: automaton states visited while building DFA states, per query over every document it scans
#: (cached steps are as cheap as any filter and are not counted). Linear time can still be slow:
#: "a.{2000}c" over random text builds a new ~1,000-state set at every character. Past this budget
#: (about 2 s) the query is refused rather than run. One budget is shared by every pattern of a
#: filter (see :class:`WorkBudget`): with one per pattern, a filter of many patterns ran many budgets.
WORK_BUDGET = 5_000_000


class WorkBudget:
    """The automaton work one query has spent, shared by every :class:`SafeRegex` compiled for it."""

    __slots__ = ("spent",)

    def __init__(self) -> None:
        self.spent = 0


_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "f": "\f", "v": "\v", "a": "\a", "0": "\0"}
_CLASSES = {
    "d": lambda c: c.isdecimal(),
    "w": lambda c: c.isalnum() or c == "_",
    "s": lambda c: c.isspace(),
}


@dataclass(frozen=True, slots=True)
class _Set:
    """A character predicate: ranges, named classes, negation."""

    ranges: tuple[tuple[str, str], ...] = ()
    named: tuple[str, ...] = ()  # "d", "D", "w", ...
    negated: bool = False
    dot: bool = False  # any character except newline

    def __call__(self, c: str) -> bool:
        if self.dot:
            return c != "\n"
        hit = any(lo <= c <= hi for lo, hi in self.ranges) or any(
            _CLASSES[n.lower()](c) != n.isupper() for n in self.named
        )
        return hit != self.negated


# AST: ("set", _Set) | ("cat", [..]) | ("alt", [..]) | ("rep", node, lo, hi|None) | ("bol",) | ("eol",)
_EMPTY: tuple[str, list[Any]] = ("cat", [])


def _ascii_digits(s: str) -> bool:
    return s != "" and all("0" <= c <= "9" for c in s)


class _Parser:
    def __init__(self, pattern: str) -> None:
        self.p, self.i, self.depth = pattern, 0, 0

    def fail(self, why: str) -> QueryError:
        return QueryError(f"$regex {self.p!r}: {why} (supported: regular syntax, no lookarounds)")

    def peek(self) -> str | None:
        return self.p[self.i] if self.i < len(self.p) else None

    def take(self) -> str:
        c = self.p[self.i]
        self.i += 1
        return c

    def parse(self):
        node = self.alt()
        if self.i != len(self.p):
            raise self.fail(f"unexpected {self.p[self.i]!r}")
        return node

    def alt(self):
        branches = [self.cat()]
        while self.peek() == "|":
            self.take()
            branches.append(self.cat())
        return branches[0] if len(branches) == 1 else ("alt", branches)

    def cat(self):
        items = []
        while self.peek() is not None and self.peek() not in "|)":
            items.append(self.repeat(self.atom()))
        return ("cat", items)

    def atom(self):
        c = self.take()
        if c == "(":
            self.depth += 1
            if self.depth > MAX_DEPTH:
                raise self.fail("groups nested too deep")
            if self.peek() == "?":
                self.take()
                kind = self.take() if self.peek() is not None else ""
                if kind == ":":
                    pass
                elif kind == "P" and self.peek() == "<":
                    end = self.p.find(">", self.i)
                    if end < 0:
                        raise self.fail("unterminated group name")
                    self.i = end + 1
                else:
                    raise self.fail(f"group construct '(?{kind}' is not supported")
            node = self.alt()
            if self.peek() != ")":
                raise self.fail("missing )")
            self.take()
            self.depth -= 1
            return node
        if c == "[":
            return ("set", self.char_class())
        if c == ".":
            return ("set", _Set(dot=True))
        if c == "^":
            return ("bol",)
        if c == "$":
            return ("eol",)
        if c == "\\":
            return ("set", self.escape(in_class=False))
        if c in "*+?":
            raise self.fail("nothing to repeat")
        return ("set", _Set(ranges=((c, c),)))

    def escape(self, *, in_class: bool) -> _Set:
        if self.peek() is None:
            raise self.fail("trailing backslash")
        c = self.take()
        if c.lower() in _CLASSES:
            return _Set(named=(c,))
        if c in _ESCAPES:
            following = self.peek()
            if c == "0" and following is not None and following in "01234567":
                raise self.fail("octal escapes are not supported")
            ch = _ESCAPES[c]
            return _Set(ranges=((ch, ch),))
        if c == "x":
            digits = self.p[self.i : self.i + 2]
            if len(digits) != 2 or any(d not in "0123456789abcdefABCDEF" for d in digits):
                raise self.fail("bad \\x escape")
            self.i += 2
            ch = chr(int(digits, 16))
            return _Set(ranges=((ch, ch),))
        if c == "b" and in_class:
            return _Set(ranges=(("\b", "\b"),))
        if c.isalnum() or c == "_":
            raise self.fail(f"escape \\{c} is not supported")
        return _Set(ranges=((c, c),))

    def char_class(self) -> _Set:
        negated = self.peek() == "^"
        if negated:
            self.take()
        ranges: list[tuple[str, str]] = []
        named: list[str] = []
        first = True
        while True:
            if self.peek() is None:
                raise self.fail("unterminated character set")
            c = self.take()
            if c == "]" and not first:
                break
            first = False
            if c == "\\":
                s = self.escape(in_class=True)
                if s.named:
                    if (
                        self.peek() == "-"
                        and self.i + 1 < len(self.p)
                        and self.p[self.i + 1] != "]"
                    ):
                        raise self.fail("bad character range")
                    named.extend(s.named)
                    continue
                lo = s.ranges[0][0]
            elif c == "[" and self.peek() in (":", "=", "."):
                raise self.fail("POSIX classes are not supported")
            else:
                lo = c
            hi = lo
            if self.peek() == "-" and self.i + 1 < len(self.p) and self.p[self.i + 1] != "]":
                self.take()
                h = self.take()
                if h == "\\":
                    s = self.escape(in_class=True)
                    if s.named:
                        raise self.fail("bad character range")
                    h = s.ranges[0][0]
                if h < lo:
                    raise self.fail("bad character range")
                hi = h
            ranges.append((lo, hi))
        return _Set(ranges=tuple(ranges), named=tuple(named), negated=negated)

    def repeat(self, node):
        while True:
            c = self.peek()
            if c in ("*", "+", "?"):
                self.take()
                lo, hi = {"*": (0, None), "+": (1, None), "?": (0, 1)}[c]
            elif c == "{":
                bounds = self.counted()
                if bounds is None:
                    return node
                lo, hi = bounds
            else:
                return node
            if node[0] in ("bol", "eol") or node[0] == "rep":
                raise self.fail("nothing to repeat" if node[0] != "rep" else "multiple repeat")
            if self.peek() == "?":
                self.take()  # lazy: the same language
            elif self.peek() == "+":
                raise self.fail("possessive quantifiers are not supported")
            node = ("rep", node, lo, hi)

    def counted(self):
        """Parse {m}, {m,}, {,n}, {m,n}; None if this '{' is a literal, as in re."""
        end = self.p.find("}", self.i)
        if end < 0:
            return None
        body = self.p[self.i + 1 : end]
        lo_s, sep, hi_s = body.partition(",")
        # re reads only ASCII digits here; str.isdigit() also accepts "٣" and "²" (which int()
        # then parses or rejects), so a{٣} must stay a literal, as it is for re
        if not (_ascii_digits(lo_s) or lo_s == "") or not (_ascii_digits(hi_s) or hi_s == ""):
            return None
        if not sep and not lo_s:
            return None
        lo = int(lo_s) if lo_s else 0
        hi = (int(hi_s) if hi_s else None) if sep else lo
        if hi is not None and hi < lo:
            raise self.fail("min repeat greater than max repeat")
        self.i = end + 1
        return lo, hi


# NFA states: ("char", _Set, next) | ("split", a, b) | ("bol", next) | ("eol", next) | ("match",)
@dataclass(slots=True)
class _NFA:
    states: list = field(default_factory=list)

    def add(self, state) -> int:
        if len(self.states) >= MAX_STATES:
            raise QueryError(f"$regex is too large (over {MAX_STATES} automaton states)")
        self.states.append(state)
        return len(self.states) - 1


def _compile(node, nfa: _NFA, nxt: int) -> int:
    """Return the entry state of ``node``, whose exit leads to ``nxt``."""
    kind = node[0]
    if kind == "set":
        return nfa.add(["char", node[1], nxt])
    if kind in ("bol", "eol"):
        return nfa.add([kind, nxt])
    if kind == "cat":
        for item in reversed(node[1]):
            nxt = _compile(item, nfa, nxt)
        return nxt
    if kind == "alt":
        entries = [_compile(b, nfa, nxt) for b in node[1]]
        entry = entries[-1]
        for e in reversed(entries[:-1]):
            entry = nfa.add(["split", e, entry])
        return entry
    _, body, lo, hi = node
    if hi is None:  # body{lo,}: lo copies then a loop
        loop = nfa.add(["split", -1, nxt])
        nfa.states[loop][1] = _compile(body, nfa, loop)
        entry = loop
    else:
        entry = nxt
        for _ in range(hi - lo):
            entry = nfa.add(["split", _compile(body, nfa, entry), nxt])
    for _ in range(lo):
        entry = _compile(body, nfa, entry)
    return entry


class SafeRegex:
    """A compiled pattern; ``search(text)`` matches ``re.search(pattern, text) is not None``."""

    def __init__(self, pattern: str, budget: WorkBudget | None = None) -> None:
        if len(pattern) > MAX_PATTERN:
            raise QueryError(f"$regex longer than {MAX_PATTERN} characters")
        self.pattern = pattern
        # whatever re rejects (bad or duplicate group names, ...) is refused here too, so the
        # subset accepted is never larger than re's language; compiling does not backtrack
        try:
            re.compile(pattern)
        except (re.error, RecursionError, OverflowError) as exc:
            raise QueryError(f"invalid $regex: {exc}") from exc
        ast = _Parser(pattern).parse()
        self._nfa = _NFA()
        match = self._nfa.add(["match"])
        self._start = _compile(ast, self._nfa, match)
        self._match = match
        self._ids: dict[frozenset[int], int] = {}
        self._sets: list[frozenset[int]] = []
        #: (state, char) -> state for an inner step; (state, char, True) for a step that ends the text; ("start", eol)
        #: for the start state. A cached step costs nothing from the budget.
        self._cache: dict[tuple, int] = {}
        self._budget = budget if budget is not None else WorkBudget()

    @property
    def _work(self) -> int:
        """The work charged so far (to this pattern's budget, which a filter shares between its patterns)."""
        return self._budget.spent

    def _closure(self, seeds, bol: bool, eol: bool) -> frozenset[int]:
        """States reachable without consuming input, keeping char and match states."""
        states, out, stack = self._nfa.states, set(), list(seeds)
        seen = set()
        budget = self._budget
        budget.spent += len(stack)
        if budget.spent > WORK_BUDGET:
            raise QueryError(
                f"$regex {self.pattern!r} needs too much work on this data "
                f"(over {WORK_BUDGET:,} automaton steps); simplify the pattern"
            )
        while stack:
            s = stack.pop()
            if s in seen:
                continue
            seen.add(s)
            st = states[s]
            kind = st[0]
            if kind == "split":
                stack.append(st[1])
                stack.append(st[2])
                budget.spent += 2
            elif kind == "bol":
                if bol:
                    stack.append(st[1])
            elif kind == "eol":
                if eol:
                    stack.append(st[1])
            else:
                out.add(s)
        return frozenset(out)

    def _intern(self, s: frozenset[int]) -> int:
        sid = self._ids.get(s)
        if sid is None:
            sid = self._ids[s] = len(self._sets)
            self._sets.append(s)
        return sid

    def _step(self, sid: int, c: str, eol: bool) -> int:
        states = self._nfa.states
        moved = [
            states[s][2] for s in self._sets[sid] if states[s][0] == "char" and states[s][1](c)
        ]
        moved.append(self._start)  # unanchored search: a match may start at any position
        return self._intern(self._closure(moved, False, eol))

    def search(self, text: str) -> bool:
        n = len(text)
        tail_nl = n > 0 and text[-1] == "\n"

        def at_eol(i: int) -> bool:
            return i == n or (tail_nl and i == n - 1)

        start_key = ("start", at_eol(0))
        sid = self._cache.get(start_key)
        if sid is None:
            sid = self._cache[start_key] = self._intern(
                self._closure([self._start], True, at_eol(0))
            )
        match, sets, cache = self._match, self._sets, self._cache
        for i, c in enumerate(text):
            if match in sets[sid]:
                return True
            if len(sets) > _CACHE_LIMIT:  # bound memory: forget the automaton built so far
                current = sets[sid]
                self._ids, self._sets, self._cache = {}, [], {}
                sets, cache = self._sets, self._cache
                sid = self._intern(current)
            if at_eol(i + 1):  # assertions differ at the end: cached apart from inner steps
                end = cache.get((sid, c, True))
                if end is None:
                    end = cache[(sid, c, True)] = self._step(sid, c, True)
                sid = end
                continue
            nxt = cache.get((sid, c))
            if nxt is None:
                nxt = cache[(sid, c)] = self._step(sid, c, False)
            sid = nxt
        return match in sets[sid]
