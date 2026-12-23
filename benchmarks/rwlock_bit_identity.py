"""Are the graphs and the search results of two kernel builds the same bits? (L30)

    PYTHONPATH=src <venv>/bin/python benchmarks/rwlock_bit_identity.py dump <out.json>
    python benchmarks/rwlock_bit_identity.py compare <old.json> <new.json>

``dump`` builds three graphs with the installed ``annex_kernel`` straight through ``HnswGraph`` (5,000 x 64 l2 one key at a
time; 20,000 x 128 cosine with the bulk build; 20,000 x 128 l2 one key at a time), each from a fixed seed, and records
every level and neighbour list, the entry point, the distance count, and 500 searches in each of five modes (no filter,
a mask, an ``allow`` callable, ACORN with the callable, ACORN with the mask), before and after removing 200 keys and
purging 50. Scores are written with ``float.hex``, so equal means equal bits. It also runs the same searches on 8 threads
at once and records whether every one of them equals its sequential result, and, on a kernel that has it, the batch
search (``search_batch``: no filter, the mask, ACORN with the mask; on 1, 4 and every thread) against the same single
searches, with its distance count. ``compare`` says whether two dumps agree. The distance counts compared are those of
each phase's single searches, so a dump that also ran batches compares with one that could not.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import threading

import annex_kernel
import numpy as np

from annex import kernel

K, EF, NQ, THREADS = 10, 64, 500, 8
CASES = [
    ("5000x64-l2-add", 5_000, 64, "l2", False),
    ("20000x128-cosine-bulk", 20_000, 128, "cosine", True),
    ("20000x128-l2-add", 20_000, 128, "l2", False),
]


def levels_for(n: int, m: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ml = 1.0 / math.log(m)
    u = np.maximum(rng.random(n), 1e-12)
    return np.floor(-np.log(u) * ml).astype(np.uint64)


def graph_digest(g, n: int) -> str:
    h = hashlib.sha256()
    h.update(repr((g.entry_point, g.max_level, g.size, g.nodes, g.deleted)).encode())
    for key in range(n):
        if not g.contains(key):
            h.update(b"-")
            continue
        top = g.level_of(key)
        h.update(repr((key, top)).encode())
        for lv in range(top + 1):
            h.update(np.asarray(g.neighbors(key, lv), dtype=np.uint32).tobytes())
    return h.hexdigest()


def as_bits(found) -> list:
    return [[int(k), float(d).hex()] for k, d in found]


def run_searches(g, data, queries, mask, allowed) -> dict:
    start = int(g.distance_calls)
    allow = lambda key: bool(allowed[key]) if key < len(allowed) else False  # noqa: E731
    modes = {
        "all": lambda q: g.search(data, q, K, EF),
        "mask": lambda q: g.search(data, q, K, EF, None, mask),
        "callable": lambda q: g.search(data, q, K, EF, allow),
        "acorn_callable": lambda q: g.search(data, q, K, EF, allow, None, True),
        "acorn_mask": lambda q: g.search(data, q, K, EF, None, mask, True),
    }
    out = {name: [as_bits(fn(q)) for q in queries] for name, fn in modes.items()}
    out["distance_calls_after"] = int(g.distance_calls)
    out["search_distance_calls"] = out["distance_calls_after"] - start
    # the same searches on several threads at once, each from a different starting query
    agree = dict.fromkeys(modes, True)
    failures = []

    def work(t: int) -> None:
        try:
            for j in range(len(queries)):
                i = (j + 61 * t) % len(queries)
                for name, fn in modes.items():
                    if as_bits(fn(queries[i])) != out[name][i]:
                        agree[name] = False
        except Exception as exc:  # pragma: no cover - reported in the dump
            failures.append(repr(exc))

    pool = [threading.Thread(target=work, args=(t,)) for t in range(THREADS)]
    calls = int(g.distance_calls)
    for th in pool:
        th.start()
    for th in pool:
        th.join()
    out["threads_agree"] = agree
    out["thread_failures"] = failures
    out["threaded_calls_equal_8x"] = int(g.distance_calls) - calls == THREADS * (
        out["distance_calls_after"] - start
    )
    if hasattr(g, "search_batch"):
        batch = {"all": (None, False), "mask": (mask, False), "acorn_mask": (mask, True)}
        out["batch_agrees"] = {}
        out["batch_calls_agree"] = {}
        for name, (m, acorn) in batch.items():
            before = int(g.distance_calls)
            for q in queries:
                modes[name](q)
            single_calls = int(g.distance_calls) - before
            for threads in (1, 4, 0):
                before = int(g.distance_calls)
                got = [as_bits(r) for r in g.search_batch(data, queries, K, EF, m, acorn, threads)]
                key = f"{name} threads={threads}"
                out["batch_agrees"][key] = got == out[name]
                out["batch_calls_agree"][key] = int(g.distance_calls) - before == single_calls
    return out


def dump(path: str) -> None:
    result = {"kernel": annex_kernel.__file__, "cases": {}}
    for name, n, dim, metric, bulk in CASES:
        rng = np.random.default_rng(11)
        data = rng.normal(size=(n, dim)).astype(np.float32)
        queries = rng.normal(size=(NQ, dim)).astype(np.float32)
        allowed = rng.random(n) < 0.3
        mask = np.ascontiguousarray(allowed)
        m = 16
        levels = levels_for(n, m, 3)
        g = annex_kernel.HnswGraph(dim, kernel.metric_tag(metric), m, 2 * m, 100)
        if bulk:
            g.add_batch(data, np.arange(n, dtype=np.uint32), levels, 0)
        else:
            for key in range(n):
                g.add(data, key, int(levels[key]))
        case = {"build_digest": graph_digest(g, n), "build_distance_calls": int(g.distance_calls)}
        case["before_removal"] = run_searches(g, data, queries, mask, allowed)
        for key in rng.choice(n, size=200, replace=False):
            g.remove(int(key))
        for key in rng.choice(n, size=50, replace=False):
            if g.contains(int(key)):
                g.purge(data, int(key))
        case["after_removal_digest"] = graph_digest(g, n)
        case["after_removal"] = run_searches(g, data, queries, mask, allowed)
        result["cases"][name] = case
        print(name, case["build_digest"][:16], case["after_removal_digest"][:16], flush=True)
    with open(path, "w") as f:
        json.dump(result, f)


def compare(a_path: str, b_path: str) -> int:
    with open(a_path) as fa, open(b_path) as fb:
        a, b = json.load(fa), json.load(fb)
    print(f"# A {a['kernel']}\n# B {b['kernel']}")
    bad = 0
    for name in a["cases"]:
        ca, cb = a["cases"][name], b["cases"][name]
        for key in ("build_digest", "build_distance_calls", "after_removal_digest"):
            same = ca[key] == cb[key]
            bad += not same
            print(f"{name} {key}: {'same' if same else 'DIFFERENT'} ({ca[key]} / {cb[key]})")
        for phase in ("before_removal", "after_removal"):
            pa, pb = ca[phase], cb[phase]
            for mode in ("all", "mask", "callable", "acorn_callable", "acorn_mask"):
                same = pa[mode] == pb[mode]
                bad += not same
                results = sum(len(r) for r in pa[mode])
                print(
                    f"{name} {phase} {mode}: {len(pa[mode])} searches, {results} results: "
                    f"{'same keys, order and score bits' if same else 'DIFFERENT'}"
                )
            same = pa["search_distance_calls"] == pb["search_distance_calls"]
            bad += not same
            print(
                f"{name} {phase} distance_calls of the single searches: {pa['search_distance_calls']} / "
                f"{pb['search_distance_calls']} {'same' if same else 'DIFFERENT'}"
            )
            for label, side in (("A", pa), ("B", pb)):
                if "batch_agrees" not in side:
                    print(f"{name} {phase} {label}: no search_batch in this kernel")
                    continue
                for key, ok in side["batch_agrees"].items():
                    calls_ok = side["batch_calls_agree"][key]
                    bad += not ok or not calls_ok
                    print(
                        f"{name} {phase} {label}: search_batch {key}: {len(pa['all'])} rows "
                        f"{'equal the single searches bit for bit' if ok else 'DIFFER from the single searches'}; "
                        f"distance count {'= the single searches' if calls_ok else 'DIFFERS'}"
                    )
            for label, side in (("A", pa), ("B", pb)):
                ok = all(side["threads_agree"].values()) and not side["thread_failures"]
                print(
                    f"{name} {phase} {label}: {THREADS} threads at once equal the sequential results in every mode: {ok}; "
                    f"thread distance count = {THREADS} x sequential: {side['threaded_calls_equal_8x']}"
                )
                bad += not ok or not side["threaded_calls_equal_8x"]
    print("ALL SAME" if bad == 0 else f"{bad} DIFFERENCES")
    return 1 if bad else 0


if __name__ == "__main__":
    if sys.argv[1] == "dump":
        dump(sys.argv[2])
    else:
        raise SystemExit(compare(sys.argv[2], sys.argv[3]))
