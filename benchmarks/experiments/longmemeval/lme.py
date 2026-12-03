"""LongMemEval retrieval harness (T043).

Measures how well ANNEX finds the evidence for a LongMemEval question, with no language model in
the loop: for each question the haystack sessions are written into a fresh ANNEX collection, the
question is searched, and the ranked units are scored against the dataset's own evidence labels
(``answer_session_ids`` for sessions, ``has_answer`` for turns).

What this measures and what it does not (also in RESULTS and MEMORY.md):

* It measures retrieval, the part ANNEX controls (R8). It does not measure answer accuracy, which
  needs a reader model and a judge.
* Metrics are recall_any@k, recall_all@k and ndcg@k with the definitions of the benchmark's own
  ``eval_utils.py``, reimplemented here (that file calls ``np.asfarray``, removed in NumPy 2). Turn
  to session conversion follows its rule: k is in units, and grows until k distinct sessions are
  covered. ``check_against_official.py`` runs both implementations on random rankings (0 mismatches
  in 96,000 comparisons, RESULTS R19). What still differs from a paper's setup is not the metric but
  the unit indexed, the embedder and the text, so compare with published numbers with care.
* The 30 abstention questions (``question_id`` ends in ``_abs``) have no evidence and are skipped,
  as the benchmark's retrieval evaluation does.
* The units indexed (one turn per record, text ``content``) are this harness's choice; the benchmark
  README does not say what text its own baselines index per unit.
* Of the memory rules, a retrieval benchmark without use logs or supersede links can exercise only
  R24 (event time) and, once built, R26 (neighbours). R25 needs a use history; R23 needs the
  correction chains, which the dataset does not label. This harness does not pretend otherwise.

    python lme.py --data longmemeval_s_cleaned.json --embedder bge-small --out result.json
    python lme.py --data fixture.json --embedder hash --limit 20
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from annex import Database
from annex.authority import Principal, ScopedCollection

KS = (1, 3, 5, 10, 30, 50)
VARIANTS = ("dense", "bm25", "hybrid", "hybrid+until-question-day")
WRITER = Principal("lme", write=("mem",), read=("mem",), sources=("told", "observed", "inferred"))

_REQUIRED = (
    "question_id",
    "question_type",
    "question",
    "question_date",
    "haystack_session_ids",
    "haystack_dates",
    "haystack_sessions",
    "answer_session_ids",
)


# --------------------------------------------------------------------------- data
def load_instances(path: str | Path) -> list[dict[str, Any]]:
    """Read a LongMemEval file and refuse one that does not have the documented fields."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError(f"{path}: expected a non-empty JSON list of instances")
    for i, inst in enumerate(data):
        missing = [k for k in _REQUIRED if k not in inst]
        if missing:
            raise ValueError(f"{path}: instance {i} lacks {missing}")
        n = len(inst["haystack_sessions"])
        if not (len(inst["haystack_session_ids"]) == len(inst["haystack_dates"]) == n):
            raise ValueError(f"{path}: instance {i}: sessions, ids and dates differ in length")
    return data


_DATE = re.compile(
    r"\s*(\d{4})[/-](\d{2})[/-](\d{2})(?:\s*\([A-Za-z]{3}\))?(?:[ T]+(\d{1,2}):(\d{2})(?::(\d{2}))?)?\s*"
)


def parse_date(value: str) -> str:
    """A LongMemEval date as RFC 3339 UTC. The dataset's dates carry no zone; UTC is assumed, which
    shifts every instant equally and so never changes an ordering. An unknown shape is an error:
    a silently misread date would make a time filter wrong without any sign of it."""
    m = _DATE.fullmatch(value) if isinstance(value, str) else None
    if m is None:
        raise ValueError(f"unrecognised date {value!r}")
    y, mo, d = (int(m.group(i)) for i in (1, 2, 3))
    h, mi, s = (int(m.group(i) or 0) for i in (4, 5, 6))
    return f"{y:04d}-{mo:02d}-{d:02d}T{h:02d}:{mi:02d}:{s:02d}Z"


def end_of_day(value: str) -> str:
    """The last second of the day a LongMemEval date falls on, as RFC 3339 UTC.

    Why a day and not the question's own time: in the cleaned S and oracle files 41 of 470
    answerable questions (almost all temporal-reasoning) have an evidence session dated up to 23.4
    hours after the question's timestamp, but none on a later calendar day (0 of 890 evidence
    sessions; ``tests`` pins the helper, RESULTS records the count). A cut-off at the question's
    own time throws away evidence; a cut-off at the end of its day does not. The search's time
    range is half-open, so the bound is the first second of the next day."""
    day = parse_date(value)[:10]
    y, m, d = (int(x) for x in day.split("-"))
    nxt = date(y, m, d) + timedelta(days=1)
    return f"{nxt.year:04d}-{nxt.month:02d}-{nxt.day:02d}T00:00:00Z"


def is_abstention(inst: dict[str, Any]) -> bool:
    return str(inst["question_id"]).endswith("_abs")


def units(inst: dict[str, Any]) -> list[dict[str, Any]]:
    """One unit per turn: id ``<session id>_<turn index>`` (the benchmark's convention), the turn's
    text, its session and the session's date. ``evidence`` is the dataset's ``has_answer`` label."""
    out = []
    for sid, raw_date, session in zip(
        inst["haystack_session_ids"], inst["haystack_dates"], inst["haystack_sessions"], strict=True
    ):
        when = parse_date(raw_date)
        for t, turn in enumerate(session):
            out.append(
                {
                    "id": f"{sid}_{t}",
                    "session": sid,
                    "turn": t,
                    "role": turn["role"],
                    "text": turn["content"],
                    "time": when,
                    "evidence": bool(turn.get("has_answer", False)),
                }
            )
    return out


# --------------------------------------------------------------------------- metrics
def _dcg(rels: Sequence[float], k: int) -> float:
    rels = list(rels)[:k]
    if not rels:
        return 0.0
    return rels[0] + sum(r / math.log2(i + 2) for i, r in enumerate(rels[1:], start=0))


def score_ranking(
    ranked_ids: Sequence[str], correct: Sequence[str], universe: Sequence[str], k: int
):
    """(recall_any, recall_all, ndcg) at k over ids, as the benchmark defines them: recall_any is 1
    if any correct id is in the top k, recall_all if all are, ndcg is binary-relevance NDCG against
    the ideal ordering of the whole universe. An empty ``correct`` gives recall_all 1.0 (as there)."""
    correct_set = set(correct)
    top = list(ranked_ids)[:k]
    got = set(top)
    recall_any = float(any(c in got for c in correct_set))
    recall_all = float(all(c in got for c in correct_set))
    ideal_n = sum(1 for u in universe if u in correct_set)
    ideal = _dcg([1] * ideal_n, k)
    if ideal == 0:
        return recall_any, recall_all, 0.0
    return recall_any, recall_all, _dcg([1 if r in correct_set else 0 for r in top], k) / ideal


def session_of(unit_id: str) -> str:
    return "_".join(unit_id.split("_")[:-1])


def score_sessions(
    ranked_units: Sequence[str],
    correct_sessions: Sequence[str],
    universe_units: Sequence[str],
    k: int,
):
    """Turn rankings scored at session level by the benchmark's rule: strip the turn index, and
    widen the cut-off from k units until the top covers k distinct sessions (or the ranking ends)."""
    sess = [session_of(u) for u in ranked_units]
    uni = [session_of(u) for u in universe_units]
    eff = k
    while eff < len(sess) and len(set(sess[:eff])) < k:
        eff += 1
    # ndcg runs over the unit list in the benchmark; keep that, with the widened cut-off
    return score_ranking(sess, correct_sessions, uni, eff)


# --------------------------------------------------------------------------- embedders
class HashEmbedder:
    """Deterministic bag-of-words hashing into ``dim`` buckets. No model, no download: for tests and
    for checking the harness. It is lexical, so it says nothing about dense retrieval quality."""

    name = "hash-256"

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def embed(self, texts: Sequence[str], *, query: bool = False) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                h = int.from_bytes(hashlib.blake2b(w.encode(), digest_size=8).digest(), "little")
                out[i, h % self.dim] += 1.0 if (h >> 32) & 1 else -1.0
            n = float(np.linalg.norm(out[i]))
            if n:
                out[i] /= n
        return out


class SentenceTransformerEmbedder:
    """A sentence-transformers model, with a content-hash cache: haystacks share sessions across
    questions, so most texts are embedded once."""

    def __init__(
        self,
        model: str = "BAAI/bge-small-en-v1.5",
        query_prefix: str = "",
        cache_path: str | Path | None = None,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self.name = model
        self.model = SentenceTransformer(model)
        self.model.max_seq_length = 256
        self.query_prefix = query_prefix
        self.cache: dict[str, np.ndarray] = {}
        self.cache_path = Path(cache_path) if cache_path else None
        if self.cache_path and self.cache_path.exists():  # keys are hashes of the exact text
            with np.load(self.cache_path) as z:
                self.cache = dict(zip(z["keys"].tolist(), z["vecs"], strict=True))

    def save(self) -> None:
        if self.cache_path and self.cache:
            keys = np.array(list(self.cache))
            np.savez(self.cache_path, keys=keys, vecs=np.stack(list(self.cache.values())))

    def embed(self, texts: Sequence[str], *, query: bool = False) -> np.ndarray:
        texts = [(self.query_prefix + t) if query else t for t in texts]
        keys = [hashlib.sha1(t.encode()).hexdigest() for t in texts]
        todo = [
            (k, t) for k, t in dict(zip(keys, texts, strict=True)).items() if k not in self.cache
        ]
        if todo:
            vecs = self.model.encode(
                [t for _, t in todo],
                batch_size=64,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            for (k, _), v in zip(todo, vecs, strict=True):
                self.cache[k] = v.astype(np.float32)
        return np.stack([self.cache[k] for k in keys])


EMBEDDERS: dict[str, Callable[..., Any]] = {
    "hash": lambda cache=None: HashEmbedder(),
    "bge-small": lambda cache=None: SentenceTransformerEmbedder(
        "BAAI/bge-small-en-v1.5", "Represent this sentence for searching relevant passages: ", cache
    ),
}


# --------------------------------------------------------------------------- one question
def rank_question(
    inst: dict[str, Any], embedder, variant: str, depth: int | None, workdir: Path
) -> list[str]:
    """Ranked unit ids for one question under one variant."""
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    us = units(inst)
    vecs = embedder.embed([u["text"] for u in us])
    db = Database(workdir)
    try:
        db.create_collection("m", dim=vecs.shape[1], index="flat", metric="cosine", scoped=True)
        w = ScopedCollection(db.open_collection("m"), WRITER)
        w.upsert_many(
            {
                "id": u["id"],
                "vector": vecs[i],
                "text": u["text"],
                "time": u["time"],
                "scope": "mem",
                "source": "told" if u["role"] == "user" else "observed",
            }
            for i, u in enumerate(us)
        )
        q = embedder.embed([inst["question"]], query=True)[0]
        # the benchmark ranks the whole haystack, and its session metric widens the cut-off until k
        # distinct sessions are covered, so the default is to rank every unit
        kw: dict[str, Any] = {"k": len(us) if depth is None else min(depth, len(us))}
        if variant == "dense":
            res = w.search(q, **kw)
        elif variant == "bm25":
            res = w.search(text=inst["question"], **kw)
        elif variant == "hybrid":
            res = w.search(q, text=inst["question"], **kw)
        else:  # hybrid+until-question-day: only memories dated no later than the question's day
            res = w.search(
                q, text=inst["question"], time_to=end_of_day(inst["question_date"]), **kw
            )
        return [h.id for h in res.hits]
    finally:
        db.close()


def evaluate(
    instances: list[dict[str, Any]],
    embedder,
    variants: Sequence[str] = VARIANTS,
    depth: int | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run every variant over the non-abstention questions; metrics by question type and overall,
    plus a digest of every ranking so a run can be compared bit for bit with another."""
    todo = [i for i in instances if not is_abstention(i)]
    if limit is not None:
        todo = todo[:limit]
    out: dict[str, Any] = {
        "embedder": embedder.name,
        "questions": len(todo),
        "skipped_abstention": len(instances) - len([i for i in instances if not is_abstention(i)]),
        "ks": list(KS),
        "depth": depth,
        "variants": {},
    }
    for variant in variants:
        acc: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        digest = hashlib.sha256()
        t0 = time.perf_counter()
        for inst in todo:
            with tempfile.TemporaryDirectory() as tmp:
                ranked = rank_question(inst, embedder, variant, depth, Path(tmp) / "db")
            digest.update(json.dumps([inst["question_id"], ranked]).encode())
            universe = [u["id"] for u in units(inst)]
            gold_turns = [u["id"] for u in units(inst) if u["evidence"]]
            for k in KS:
                if gold_turns:  # turn level exists only where the dataset labels turns
                    a, r, n = score_ranking(ranked, gold_turns, universe, k)
                    for key, v in (
                        ("turn_recall_any", a),
                        ("turn_recall_all", r),
                        ("turn_ndcg", n),
                    ):
                        acc[inst["question_type"]][f"{key}@{k}"].append(v)
                        acc["ALL"][f"{key}@{k}"].append(v)
                a, r, n = score_sessions(ranked, inst["answer_session_ids"], universe, k)
                for key, v in (
                    ("session_recall_any", a),
                    ("session_recall_all", r),
                    ("session_ndcg", n),
                ):
                    acc[inst["question_type"]][f"{key}@{k}"].append(v)
                    acc["ALL"][f"{key}@{k}"].append(v)
        if hasattr(embedder, "save"):
            embedder.save()  # a long run can resume without embedding again
        out["variants"][variant] = {
            "seconds": round(time.perf_counter() - t0, 2),
            "ranking_digest": digest.hexdigest(),
            "by_type": {
                t: {m: round(float(np.mean(v)), 4) for m, v in sorted(ms.items())}
                | {"n": len(next(iter(ms.values())))}
                for t, ms in sorted(acc.items())
            },
        }
    return out


# --------------------------------------------------------------------------- R26: neighbours
def expand_ranking(
    ranked: Sequence[str],
    order: dict[str, list[str]],
    position: dict[str, tuple[str, int]],
    forward: int,
    backward: int,
    budget: int,
) -> list[str]:
    """Groups of neighbours at a fixed budget of returned turns.

    Walk the ranking; each unit not yet returned opens a group: the unit with the ``backward``
    turns before it and the ``forward`` turns after it in the same session, in session order.
    Units already returned are not repeated. The list is cut at ``budget`` units, so every shape is
    compared at the same number of turns and the same context cost, which is the cost that matters
    to a reader with a finite window. ``forward = backward = 0`` is the flat top-``budget``."""
    out: list[str] = []
    seen: set[str] = set()
    for uid in ranked:
        if len(out) >= budget:
            break
        if uid in seen:
            continue
        session, turn = position[uid]
        ids = order[session]
        for j in range(max(0, turn - backward), min(len(ids), turn + forward + 1)):
            if ids[j] not in seen:
                seen.add(ids[j])
                out.append(ids[j])
    return out[:budget]


def evaluate_expansion(
    instances: list[dict[str, Any]],
    embedder,
    base_variant: str = "hybrid",
    budgets: Sequence[int] = (5, 10, 20, 40),
    shapes: Sequence[tuple[int, int]] = ((0, 0), (1, 0), (2, 0), (1, 1), (3, 1)),
    limit: int | None = None,
) -> dict[str, Any]:
    """Does returning a hit's neighbours help, at an equal number of returned turns?

    Ranks each question once with ``base_variant``, then expands that ranking in every shape
    (forward, backward) and scores the first ``budget`` returned turns against the dataset's
    evidence turns. Recall is only defined where turns are labelled (every answerable question
    here). ``words`` is the mean size of what was returned, a stand-in for tokens."""
    todo = [i for i in instances if not is_abstention(i)]
    if limit is not None:
        todo = todo[:limit]
    acc: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for inst in todo:
        us = units(inst)
        order: dict[str, list[str]] = defaultdict(list)
        position, text = {}, {}
        for u in us:
            order[u["session"]].append(u["id"])
            position[u["id"]] = (u["session"], u["turn"])
            text[u["id"]] = u["text"]
        universe = [u["id"] for u in us]
        gold = [u["id"] for u in us if u["evidence"]]
        if not gold:
            continue
        with tempfile.TemporaryDirectory() as tmp:
            ranked = rank_question(inst, embedder, base_variant, None, Path(tmp) / "db")
        for f, b in shapes:
            for n in budgets:
                got = expand_ranking(ranked, order, position, f, b, n)
                a, r, nd = score_ranking(got, gold, universe, len(got) or 1)
                key = (f, b, n)
                for name, v in (("recall_any", a), ("recall_all", r), ("ndcg", nd)):
                    acc[key][name].append(v)
                acc[key]["session_recall_any"].append(
                    float(any(session_of(g) in {session_of(x) for x in got} for g in gold))
                )
                acc[key]["words"].append(float(sum(len(text[x].split()) for x in got)))
                by = acc[("type", inst["question_type"], f, b, n)]
                by["recall_all"].append(r)
    out = {
        "embedder": embedder.name,
        "base_variant": base_variant,
        "questions": len(todo),
        "shapes": [list(s) for s in shapes],
        "budgets": list(budgets),
        "results": [],
        "by_type_recall_all": [],
    }
    for key, ms in sorted(acc.items(), key=lambda kv: tuple(map(str, kv[0]))):
        if key[0] == "type":
            _, qtype, f, b, n = key
            out["by_type_recall_all"].append(
                {
                    "type": qtype,
                    "forward": f,
                    "backward": b,
                    "budget": n,
                    "recall_all": round(float(np.mean(ms["recall_all"])), 4),
                }
            )
        else:
            f, b, n = key
            out["results"].append(
                {
                    "forward": f,
                    "backward": b,
                    "budget": n,
                    **{m: round(float(np.mean(v)), 4) for m, v in sorted(ms.items())},
                }
            )
    return out


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", required=True)
    p.add_argument("--embedder", choices=sorted(EMBEDDERS), default="hash")
    p.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    p.add_argument(
        "--depth", type=int, default=None, help="ranked units per question (default: all)"
    )
    p.add_argument("--limit", type=int)
    p.add_argument("--out")
    p.add_argument("--cache", help="file for the embedding cache (reused between runs)")
    p.add_argument(
        "--expansion",
        action="store_true",
        help="R26: compare neighbour groups with flat top-N at equal returned turns",
    )
    a = p.parse_args(argv)
    data = load_instances(a.data)
    embedder = EMBEDDERS[a.embedder](a.cache)
    if a.expansion:
        result = evaluate_expansion(data, embedder, limit=a.limit)
    else:
        result = evaluate(data, embedder, a.variants, a.depth, a.limit)
    result["dataset_sha256"] = hashlib.sha256(Path(a.data).read_bytes()).hexdigest()
    text = json.dumps(result, indent=1, sort_keys=True)
    if a.out:
        Path(a.out).write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
