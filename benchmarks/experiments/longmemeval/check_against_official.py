"""Differential check of lme.py's metrics against LongMemEval's own ``eval_utils.py`` (T043).

    python check_against_official.py --official PATH/eval_utils.py [--data longmemeval_s_cleaned.json]

Download the official file yourself (src/retrieval/eval_utils.py in github.com/xiaowu0162/LongMemEval,
MIT licence) and read it first; it is not copied into this repository. It is executed here with one
change: ``np.asfarray`` (removed in NumPy 2) becomes the equivalent ``np.asarray(..., dtype=float)``.
It runs random rankings through both implementations at every k the harness reports and exits with 1 on
any mismatch. With ``--data`` it also reports the questions whose ``answer_session_ids`` name a session
that has no ``has_answer`` turn (the two gold definitions then differ).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
KS = (1, 3, 5, 10, 30, 50)


def load_lme():
    spec = importlib.util.spec_from_file_location("lme", HERE / "lme.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_official(path: Path) -> dict:
    src = path.read_text()
    needle = "np.asfarray(relevances)"
    if src.count(needle) != 1:
        raise SystemExit(
            f"{path}: expected exactly one {needle!r}; the file has changed, read it again"
        )
    ns: dict = {"np": np}
    exec(
        compile(
            src.replace(needle, "np.asarray(relevances, dtype=float)"), "eval_utils_patched", "exec"
        ),
        ns,
    )
    print(
        "official file sha256:",
        hashlib.sha256(src.encode()).hexdigest(),
        "| bytes:",
        len(src.encode()),
    )
    return ns


def close(a, b) -> bool:
    return all(abs(x - y) < 1e-12 for x, y in zip(a, b, strict=True))


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--official", required=True)
    p.add_argument("--data")
    p.add_argument("--cases", type=int, default=8000)
    a = p.parse_args(argv)
    lme, off = load_lme(), load_official(Path(a.official))
    rng = random.Random(0)
    bad = []

    n1 = 0  # turn level: ids against index rankings
    for case in range(a.cases):
        n = rng.randint(1, 120)
        corpus = [f"sess{rng.randint(0, 25)}_{i}" for i in range(n)]
        order = list(range(n))
        rng.shuffle(order)
        gold = rng.sample(corpus, rng.randint(0, min(6, n)))
        for k in KS:
            n1 += 1
            if not close(
                off["evaluate_retrieval"](order, gold, corpus, k),
                lme.score_ranking([corpus[i] for i in order], gold, corpus, k),
            ):
                bad.append(("turn", case, k))
    n2 = 0  # session level: the official turn-to-session rule, session ids with underscores
    for case in range(a.cases):
        corpus = []
        for s in range(rng.randint(1, 30)):
            corpus += [f"s_{s}_{t}" for t in range(rng.randint(1, 12))]
        order = list(range(len(corpus)))
        rng.shuffle(order)
        gold_turns = rng.sample(corpus, rng.randint(0, min(6, len(corpus))))
        gold_sessions = sorted({lme.session_of(g) for g in gold_turns})
        for k in KS:
            n2 += 1
            if not close(
                off["evaluate_retrieval_turn2session"](order, gold_turns, corpus, k),
                lme.score_sessions([corpus[i] for i in order], gold_sessions, corpus, k),
            ):
                bad.append(("session", case, k))
    print(f"turn level: {n1} comparisons; session level: {n2} comparisons; mismatches: {len(bad)}")

    if a.data:
        diff = []
        for inst in lme.load_instances(a.data):
            if lme.is_abstention(inst):
                continue
            from_turns = {u["session"] for u in lme.units(inst) if u["evidence"]}
            if from_turns != set(inst["answer_session_ids"]):
                diff.append(inst["question_type"])
        print(
            f"questions whose answer_session_ids differ from the sessions of their has_answer turns: {len(diff)}",
            dict(Counter(diff)),
        )
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
