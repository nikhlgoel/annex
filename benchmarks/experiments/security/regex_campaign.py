"""Differential fuzzing of the linear-time $regex matcher against Python's re.

Random patterns over the subset that SafeRegex claims to support are built as syntax trees and
rendered. For each one, re must agree with SafeRegex on every text, or SafeRegex must refuse:

  - where re rejects the pattern, SafeRegex must refuse too (both_refused);
  - where re accepts it, SafeRegex may refuse only for a state, work or length limit;
  - where SafeRegex accepts it, its answer must equal re.search(...) is not None on every text.

A tenth of the patterns instead contain a construct outside the subset (backreference,
lookahead, \\b, inline flag, \\A, \\Z), which SafeRegex must refuse with QueryError.

Each pattern runs in a worker process, because re can backtrack for minutes: if re does not
answer within RE_TIMEOUT the comparison is skipped (re_timeouts) and the worker is replaced.

    python regex_campaign.py <seed> <trials> [--out results.json]

Exit status is 1 if any failure was found.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import random
import re
import time
from pathlib import Path

from annex.errors import QueryError
from annex.query.safe_regex import SafeRegex

MAX_DEPTH = 6
MAX_COUNT = 12
TEXTS = 8
TEXT_LEN = 60
PARTIAL_TEXT = 0.6  # share of texts drawn from the pattern's own literals
UNSUPPORTED_PROB = 0.1
RE_TIMEOUT = 2.0  # seconds for re on one pattern
SAFE_TIMEOUT = 30.0  # SafeRegex is bounded by its work budget; this only catches a hang
FAILURE_CAP = 50
LIMIT_MARKERS = ("automaton states", "too much work", "longer than", "nested too deep")
EXTRA_CHARS = ".\né漢0_-"
UNSUPPORTED = ["(a)\\1", "(?=a)", "\\bword", "(?i)a", "\\A", "\\Z"]
CLASSES = [("[abc]", "abc"), ("[^ab]", "c"), ("[a-c]", "abc"), ("[\\d_]", "_0")]
NAMED = [("\\d", "0"), ("\\D", "x"), ("\\w", "ab"), ("\\W", "-"), ("\\s", " \n"), ("\\S", "a")]
ESCAPES = [("\\.", "."), ("\\n", "\n"), ("\\t", "\t"), ("\\x41", "A")]


def escape_literal(ch: str) -> str:
    return {".": "\\.", "\n": "\\n"}.get(ch, ch)


class PatternGen:
    """Builds a random syntax tree. Nodes: ("text", s), ("seq", [..]), ("alt", [..]),
    ("rep", atom, quantifier), ("group", opening, alt). Records the literal characters used."""

    def __init__(self, rng: random.Random, extra: str) -> None:
        self.rng, self.extra = rng, extra
        self.chars: set[str] = set()
        self.groups = 0

    def alt(self, depth: int):
        count = 1 + (self.rng.random() < 0.25) + (self.rng.random() < 0.05)
        return ("alt", [self.seq(depth) for _ in range(count)])

    def seq(self, depth: int):
        items = []
        for _ in range(self.rng.randint(1, 4)):
            if self.rng.random() < 0.08:
                items.append(("text", self.rng.choice("^$")))
            else:
                items.append(self.quantified(depth))
        return ("seq", items)

    def quantified(self, depth: int):
        atom = self.atom(depth)
        if self.rng.random() < 0.45:
            return ("rep", atom, self.quant())
        return atom

    def quant(self) -> str:
        rng = self.rng
        if rng.random() < 0.6:
            return rng.choice(["*", "+", "?", "*?", "+?", "??"])
        m = rng.randint(0, MAX_COUNT)
        n = rng.randint(m, MAX_COUNT) if rng.random() < 0.95 else rng.randint(0, MAX_COUNT)
        return rng.choice([f"{{{m}}}", f"{{{m},}}", f"{{,{n}}}", f"{{{m},{n}}}"])

    def atom(self, depth: int):
        rng = self.rng
        r = rng.random()
        if depth < MAX_DEPTH and r < 0.18:
            kind = rng.choice(["plain", "noncap", "named"])
            if kind == "named":
                opening = f"(?P<g{self.groups}>"
                self.groups += 1
            else:
                opening = "(" if kind == "plain" else "(?:"
            return ("group", opening, self.alt(depth + 1))
        if r < 0.3:
            text, chars = rng.choice(CLASSES)
        elif r < 0.38:
            text, chars = rng.choice(NAMED)
        elif r < 0.46:
            text, chars = rng.choice(ESCAPES)
        elif r < 0.5:
            return ("text", ".")
        else:
            ch = rng.choice("abc") if rng.random() < 0.85 else self.extra
            text, chars = escape_literal(ch), ch
        self.chars.update(chars)
        return ("text", text)


def render(node) -> str:
    kind = node[0]
    if kind == "text":
        return node[1]
    if kind == "seq":
        return "".join(render(x) for x in node[1])
    if kind == "alt":
        return "|".join(render(x) for x in node[1])
    if kind == "rep":
        return render(node[1]) + node[2]
    if kind == "group":
        return node[1] + render(node[2]) + ")"
    raise ValueError(kind)


def make_texts(rng: random.Random, gen: PatternGen, extra: str) -> list[str]:
    base = "abc\n" + extra
    literals = sorted(gen.chars | set("abc"))
    texts = []
    for _ in range(TEXTS):
        pool = literals if rng.random() < PARTIAL_TEXT else base
        texts.append("".join(rng.choice(pool) for _ in range(rng.randint(0, TEXT_LEN))))
    return texts


def safe_step(pattern: str, texts: list[str]) -> dict:
    """Refusal, crash, or the SafeRegex answers with the slowest single search time."""
    try:
        safe = SafeRegex(pattern)
    except QueryError as exc:
        return {"refused": str(exc)}
    except Exception as exc:  # noqa: BLE001 - any non-QueryError is a finding
        return {"crash": repr(exc)}
    results, slowest = [], 0.0
    for text in texts:
        start = time.perf_counter()
        try:
            results.append(safe.search(text))
        except QueryError as exc:  # the work budget is spent during a search
            return {"refused": str(exc)}
        except Exception as exc:  # noqa: BLE001
            return {"crash": repr(exc)}
        slowest = max(slowest, time.perf_counter() - start)
    return {"results": results, "slowest_ms": slowest * 1000}


def worker_main(conn) -> None:
    """Serve jobs: (pattern, texts, mode). Replies 'safe', then (mode 'diff') 'compile' and,
    when SafeRegex accepted and re compiled, 're' with re's answers on every text."""
    while True:
        try:
            job = conn.recv()
        except EOFError:
            return
        if job is None:
            return
        pattern, texts, mode = job
        safe = safe_step(pattern, texts)
        conn.send(("safe", safe))
        if mode == "safe":
            continue
        try:
            compiled = re.compile(pattern)
        except Exception as exc:  # noqa: BLE001 - re rejecting the pattern is the signal
            conn.send(("compile", repr(exc)))
            continue
        conn.send(("compile", None))
        if "results" in safe:
            try:
                answers = [compiled.search(t) is not None for t in texts]
            except Exception as exc:  # noqa: BLE001
                answers = {"error": repr(exc)}
            conn.send(("re", answers))


class Worker:
    def __init__(self, ctx) -> None:
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=worker_main, args=(child,), daemon=True)
        self.proc.start()
        child.close()

    def recv(self, timeout: float):
        """The next (tag, payload), or ('timeout', None) / ('dead', None)."""
        try:
            if not self.conn.poll(timeout):
                return ("timeout", None)
            return self.conn.recv()
        except (EOFError, OSError):
            return ("dead", None)

    def close(self) -> None:
        if self.proc.is_alive():
            self.proc.kill()
        self.proc.join()
        self.conn.close()


class Campaign:
    def __init__(self, seed: int) -> None:
        self.seed = seed
        self.rng = random.Random(seed)
        self.ctx = mp.get_context("fork")
        self.worker = Worker(self.ctx)
        self.compared = 0
        self.counts = {
            "both_refused": 0,
            "unsupported_refused_ok": 0,
            "unsupported_accepted": 0,
            "limit_refusals": 0,
            "re_timeouts": 0,
            "re_errors": 0,
            "supported_trials": 0,
            "unsupported_trials": 0,
        }
        self.failure_count = 0
        self.failures: list[dict] = []
        self.slowest_ms = 0.0
        self.slowest_pattern = ""

    def _restart(self) -> None:
        self.worker.close()
        self.worker = Worker(self.ctx)

    def _fail(self, kind: str, pattern: str, **detail) -> None:
        self.failure_count += 1
        if len(self.failures) < FAILURE_CAP:
            self.failures.append({"kind": kind, "pattern": pattern, **detail})

    def _next(self, timeout: float):
        """Receive one message; a timeout or dead worker replaces the worker."""
        tag, payload = self.worker.recv(timeout)
        if tag in ("timeout", "dead"):
            self._restart()
        return tag, payload

    def trial(self, pattern: str, texts: list[str], unsupported: bool) -> None:
        try:
            self.worker.conn.send((pattern, texts, "safe" if unsupported else "diff"))
        except OSError:
            self._restart()
            self._fail("worker_died", pattern)
            return
        tag, safe = self._next(SAFE_TIMEOUT)
        if tag != "safe":
            self._fail("safe_hang" if tag == "timeout" else "worker_died", pattern)
            return

        if unsupported:
            if "refused" in safe:
                self.counts["unsupported_refused_ok"] += 1
            elif "crash" in safe:
                self._fail("safe_crash", pattern, message=safe["crash"])
            else:
                self.counts["unsupported_accepted"] += 1
                self._fail("unsupported_accepted", pattern)
            return

        start = time.monotonic()
        tag, compile_error = self._next(RE_TIMEOUT)
        if tag == "timeout":
            self.counts["re_timeouts"] += 1
            return
        if tag != "compile":
            self._fail("worker_died", pattern)
            return
        if compile_error is not None:
            if "refused" in safe:
                self.counts["both_refused"] += 1
            elif "crash" in safe:
                self._fail("safe_crash", pattern, message=safe["crash"])
            else:
                self._fail("accepted_but_re_rejects", pattern, message=compile_error)
            return
        if "refused" in safe:
            if any(marker in safe["refused"] for marker in LIMIT_MARKERS):
                self.counts["limit_refusals"] += 1
            else:
                self._fail("unexpected_refusal", pattern, message=safe["refused"])
            return
        if "crash" in safe:
            self._fail("safe_crash", pattern, message=safe["crash"])
            return

        if safe["slowest_ms"] > self.slowest_ms:
            self.slowest_ms, self.slowest_pattern = safe["slowest_ms"], pattern

        left = max(0.0, RE_TIMEOUT - (time.monotonic() - start))
        tag, answers = self._next(left)
        if tag == "timeout":
            self.counts["re_timeouts"] += 1
            return
        if tag != "re":
            self._fail("worker_died", pattern)
            return
        if isinstance(answers, dict):
            self.counts["re_errors"] += 1
            return
        self.compared += len(texts)
        for text, expected, got in zip(texts, answers, safe["results"], strict=True):
            if expected != got:
                self._fail("mismatch", pattern, text=text, re=expected, safe=got)

    def run(self, trials: int) -> dict:
        started = time.perf_counter()
        for _ in range(trials):
            extra = self.rng.choice(EXTRA_CHARS)
            gen = PatternGen(self.rng, extra)
            pattern = render(gen.alt(0))
            unsupported = self.rng.random() < UNSUPPORTED_PROB
            if unsupported:
                construct = self.rng.choice(UNSUPPORTED)
                pattern = pattern + construct if self.rng.random() < 0.5 else construct + pattern
                self.counts["unsupported_trials"] += 1
            else:
                self.counts["supported_trials"] += 1
            texts = make_texts(self.rng, gen, extra)
            self.trial(pattern, texts, unsupported)
        self.worker.close()
        return {
            "seed": self.seed,
            "trials": trials,
            "compared": self.compared,
            "failure_count": self.failure_count,
            "failures": self.failures,
            **self.counts,
            "slowest_ms": round(self.slowest_ms, 3),
            "slowest_pattern": self.slowest_pattern,
            "wall_s": round(time.perf_counter() - started, 2),
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("seed", type=int)
    parser.add_argument("trials", type=int)
    parser.add_argument("--out", type=Path, help="write the full result as JSON")
    args = parser.parse_args(argv)

    result = Campaign(args.seed).run(args.trials)
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        f"seed={result['seed']} trials={result['trials']} compared={result['compared']} "
        f"failures={result['failure_count']} both_refused={result['both_refused']} "
        f"unsupported_refused_ok={result['unsupported_refused_ok']} "
        f"unsupported_accepted={result['unsupported_accepted']} "
        f"limit_refusals={result['limit_refusals']} re_timeouts={result['re_timeouts']} "
        f"slowest={result['slowest_ms']}ms wall={result['wall_s']}s"
    )
    return 1 if result["failure_count"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
