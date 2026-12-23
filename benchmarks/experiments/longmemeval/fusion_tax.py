"""How often does reciprocal-rank fusion rank the evidence below a single retriever? (L12, research plan step 6)

A 2026 paper on a "fusion tax" reports that fusing a lexical and a dense ranking can rank relevant documents below the
better single retriever on a sizeable share of queries. ANNEX's hybrid search is reciprocal-rank fusion, so the question
is asked of ANNEX's own labels: for each non-abstention LongMemEval-S question, rank the haystack with dense, BM25 and
hybrid (the harness of ``lme.py``, flat index, bge-small embeddings read from the harness's own cache, no model is
loaded), score each ranking per question, and count where hybrid is below, equal to or above each single retriever.

    python fusion_tax.py --data longmemeval_s_cleaned.json --cache emb-bge-small.npz --out fusion-tax-bge-small.json

What it states: counts of questions, per metric, on this dataset and this embedder. It does not say why, does not tune
the fusion, and a count of "below" is not a loss in answer quality (a tie at the metric's resolution is common at
recall_any, which is 0 or 1 per question).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lme  # noqa: E402

PREFIX = "Represent this sentence for searching relevant passages: "


class CachedEmbedder:
    """Embeddings read from the harness's cache (keys are sha1 of the exact text); a miss is an error, so a result can
    never silently come from a different embedding than the one that was cached."""

    name = "BAAI/bge-small-en-v1.5 (cache)"

    def __init__(self, path: str) -> None:
        with np.load(path) as z:
            self.cache = dict(zip(z["keys"].tolist(), z["vecs"], strict=True))

    def embed(self, texts, *, query: bool = False) -> np.ndarray:
        out = []
        for t in texts:
            key = hashlib.sha1(((PREFIX + t) if query else t).encode()).hexdigest()
            if key not in self.cache:
                raise KeyError("text not in the embedding cache; run lme.py with this cache first")
            out.append(self.cache[key])
        return np.stack(out)


METRICS = (
    ("session_recall_any", 5),
    ("session_recall_any", 10),
    ("session_ndcg", 10),
    ("turn_ndcg", 10),
)


def per_question(inst, ranked):
    universe = [u["id"] for u in lme.units(inst)]
    gold_turns = [u["id"] for u in lme.units(inst) if u["evidence"]]
    row = {}
    for k in sorted({k for _, k in METRICS}):
        a, _, n = lme.score_sessions(ranked, inst["answer_session_ids"], universe, k)
        row[f"session_recall_any@{k}"] = a
        row[f"session_ndcg@{k}"] = n
        if gold_turns:
            _, _, tn = lme.score_ranking(ranked, gold_turns, universe, k)
            row[f"turn_ndcg@{k}"] = tn
    return row


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--out", required=True)
    p.add_argument(
        "--weights",
        nargs=2,
        type=float,
        default=None,
        metavar=("DENSE", "LEXICAL"),
        help="weights of the two stages in the fusion (default 1 1, the engine's default)",
    )
    a = p.parse_args(argv)
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} exists; name a file that does not")
    data = [i for i in lme.load_instances(a.data) if not lme.is_abstention(i)]
    if a.limit:
        data = data[: a.limit]
    emb = CachedEmbedder(a.cache)
    if a.weights is not None:
        from annex.db import Collection

        real = Collection.search

        def weighted(self, vector=None, **kw):
            if vector is not None and kw.get("text") is not None:  # the hybrid variant: both stages
                kw["weights"] = tuple(a.weights)
            return real(self, vector, **kw)

        Collection.search = weighted  # type: ignore[method-assign]
    rows = []
    for n, inst in enumerate(data):
        row = {"question_id": inst["question_id"], "type": inst["question_type"]}
        for variant in ("dense", "bm25", "hybrid"):
            with tempfile.TemporaryDirectory() as tmp:
                ranked = lme.rank_question(inst, emb, variant, None, Path(tmp) / "db")
            row[variant] = per_question(inst, ranked)
        rows.append(row)
        if n % 50 == 49:
            print(f"{n + 1}/{len(data)}", file=sys.stderr, flush=True)

    summary: dict[str, dict] = {}
    for kind, k in METRICS:
        name = f"{kind}@{k}"
        tallies = defaultdict(lambda: defaultdict(int))
        for scope in ("ALL", *sorted({r["type"] for r in rows})):
            sel = [r for r in rows if scope == "ALL" or r["type"] == scope]
            sel = [r for r in sel if name in r["hybrid"]]
            t = tallies[scope]
            t["n"] = len(sel)
            for r in sel:
                d, b, h = r["dense"][name], r["bm25"][name], r["hybrid"][name]
                best = max(d, b)
                t["hybrid_below_better_single"] += h < best
                t["hybrid_equal_better_single"] += h == best
                t["hybrid_above_better_single"] += h > best
                t["hybrid_below_dense"] += h < d
                t["hybrid_above_dense"] += h > d
                t["hybrid_below_bm25"] += h < b
                t["hybrid_above_bm25"] += h > b
            t["mean_dense"] = float(np.mean([r["dense"][name] for r in sel])) if sel else None
            t["mean_bm25"] = float(np.mean([r["bm25"][name] for r in sel])) if sel else None
            t["mean_hybrid"] = float(np.mean([r["hybrid"][name] for r in sel])) if sel else None
        summary[name] = {s: dict(t) for s, t in tallies.items()}
    out = {
        "dataset_sha256": hashlib.sha256(Path(a.data).read_bytes()).hexdigest(),
        "embedder": emb.name,
        "weights": a.weights if a.weights is not None else [1.0, 1.0],
        "questions": len(rows),
        "summary": summary,
        "rows": rows,
    }
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    for name, by in summary.items():
        t = by["ALL"]
        n = t["n"]
        print(
            f"{name:26s} n={n}  hybrid below the better single: {t['hybrid_below_better_single']} "
            f"({t['hybrid_below_better_single'] / n:.1%}), equal {t['hybrid_equal_better_single']}, above "
            f"{t['hybrid_above_better_single']}; below dense {t['hybrid_below_dense']}, below bm25 "
            f"{t['hybrid_below_bm25']}; means dense/bm25/hybrid {t['mean_dense']:.4f}/{t['mean_bm25']:.4f}/{t['mean_hybrid']:.4f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
