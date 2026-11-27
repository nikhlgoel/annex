"""The linear-time $regex matcher must answer exactly as re.search on every pattern it accepts."""

from __future__ import annotations

import random
import re
import time

import pytest

from annex.errors import QueryError
from annex.query.safe_regex import SafeRegex

ATOMS = ["a", "b", "c", ".", "\\d", "\\w", "\\s", "\\D", "[ab]", "[^a]", "[a-c]", "\\.", "\\n", "x"]
QUANTS = ["", "", "", "*", "+", "?", "*?", "+?", "{2}", "{1,3}", "{,2}", "{2,}", "{0}"]


def random_pattern(rng: random.Random, depth: int = 0) -> str:
    out = []
    if rng.random() < 0.15:
        out.append("^")
    for _ in range(rng.randint(1, 4)):
        r = rng.random()
        if r < 0.2 and depth < 3:
            inner = random_pattern(rng, depth + 1)
            if rng.random() < 0.4:
                inner += "|" + random_pattern(rng, depth + 1)
            atom = rng.choice(["(", "(?:"]) + inner + ")"
        else:
            atom = rng.choice(ATOMS)
        out.append(atom + rng.choice(QUANTS))
    if rng.random() < 0.3:
        out.append("|" + rng.choice(ATOMS))
    if rng.random() < 0.15:
        out.append("$")
    return "".join(out)


def random_text(rng: random.Random) -> str:
    alphabet = "aabbc1 \n.x_é٣"
    return "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 12)))


def test_agrees_with_re_on_random_patterns_and_texts():
    rng = random.Random(20261028)
    checked = 0
    for _ in range(3000):
        pattern = random_pattern(rng)
        try:
            compiled = re.compile(pattern)
        except re.error:
            continue
        safe = SafeRegex(pattern)
        for _ in range(8):
            text = random_text(rng)
            assert safe.search(text) == (compiled.search(text) is not None), (pattern, text)
            checked += 1
    assert checked > 15000


@pytest.mark.parametrize(
    ("pattern", "text", "expected"),
    [
        ("a$", "a\n", True),  # $ before a final newline, as in re
        ("a$", "a\n\n", False),
        ("^b", "ab", False),
        ("", "", True),
        ("[]a]", "]", True),
        ("[^]a]", "]", False),
        ("a{,2}b", "aab", True),
        ("x{", "x{", True),  # a '{' that is not a repeat is a literal
        ("[\\d-]", "-", True),
        ("(?P<n>ab)+c", "ababc", True),
        ("\\x41", "A", True),
    ],
)
def test_edge_cases(pattern, text, expected):
    assert (re.search(pattern, text) is not None) is expected
    assert SafeRegex(pattern).search(text) is expected


@pytest.mark.parametrize(
    "pattern",
    [
        "(a)\\1",
        "(?=a)",
        "(?!a)",
        "(?<=a)b",
        "\\bword",
        "(?i)a",
        "a*+",
        "(?>a)",
        "\\Aa",
        "a\\Z",
        "\\0123",
        "[\\d-z]",
    ],
)
def test_constructs_outside_regular_semantics_are_refused(pattern):
    with pytest.raises(QueryError):
        SafeRegex(pattern)


def test_catastrophic_patterns_run_in_linear_time():
    text = "a" * 20000 + "!"
    for pattern in ("^(a+)+$", "^(a|a)*$", "^(a|aa)*$", "(a*)*b", "^(\\w+\\s?)*$", "(.*a){12}"):
        start = time.perf_counter()
        assert SafeRegex(pattern).search(text) == (pattern == "(.*a){12}")
        assert time.perf_counter() - start < 2.0, pattern


def test_automaton_size_is_bounded():
    with pytest.raises(QueryError):
        SafeRegex("(a{1000}){1000}")
    with pytest.raises(QueryError):
        SafeRegex("a" * 1001)


def test_work_per_query_is_bounded():
    """Linear is not cheap enough: 'a.{2000}c' over random text builds a new large state set at
    every character. The query is refused within the work budget, not run for minutes."""
    rng = random.Random(2)
    text = "".join(rng.choice("ab") for _ in range(1 << 20))
    start = time.perf_counter()
    with pytest.raises(QueryError, match="too much work"):
        SafeRegex("a.{2000}c").search(text)
    assert time.perf_counter() - start < 15


def test_a_cheap_pattern_scans_much_text():
    """Cached steps cost nothing against the budget: a long scan of a simple pattern runs."""
    safe = SafeRegex("needle[0-9]+")
    assert not any(safe.search("hay " * 250) for _ in range(20_000))  # 20 MB of text
    assert safe.search("hay needle42 hay")


# found by benchmarks/experiments/security/regex_campaign.py and a review of its parser
@pytest.mark.parametrize(
    ("pattern", "text"),
    [("a{٣}", "aaa"), ("a{٣}", "a{٣}"), ("a{²}", "a{²}"), ("a{1,٣}", "a{1,٣}"), ("a{3}", "aaa")],
)
def test_counted_repeats_read_ascii_digits_only(pattern, text):
    assert SafeRegex(pattern).search(text) == (re.search(pattern, text) is not None)


@pytest.mark.parametrize(
    "pattern", ["(?P<1a>b)", "(?P<n>a)(?P<n>b)", "(?P<>a)", "a{2,1}", "(?P<a-b>x)"]
)
def test_whatever_re_rejects_is_refused(pattern):
    with pytest.raises(re.error):
        re.compile(pattern)
    with pytest.raises(QueryError):
        SafeRegex(pattern)


def test_a_superscript_count_is_not_a_crash_through_the_filter():
    from annex.query.filter import compile_filter

    pred = compile_filter({"x": {"$regex": "a{²}"}}).predicate
    assert pred({"x": "a{²}"}) is True
    assert pred({"x": "aa"}) is False
