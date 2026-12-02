"""R25 evaluation: does activation, as a prior, rank the record the agent actually uses higher?

Synthetic agent workload, deterministic (seed 0). 2,000 records in 200 topics of 10 near-duplicates:
a record is its topic's centre plus small noise, and a query is the centre plus larger noise, so
similarity alone cannot tell which of the 10 the agent needs. Each topic has one "current" record,
the one the agent really uses; it is re-chosen at random with probability 0.1 per topic per session.
In each of 300 sessions the agent queries 5 topics (a noisy topic vector), then marks each topic's
current record used. A session is one hour after the previous one on the simulated clock.

Held out: a session's queries are scored before that session's uses are recorded, so a ranking only
ever sees uses from earlier sessions. Per query, over the top 10 of the search: reciprocal rank of
the current record (MRR@10) and whether it is first (recall@1), for prior_weight w in 0, 0.25, 0.5,
1.0, and for popularity baselines over the same pool of 50 and the same weights: normalised (the
record's share n_i / sum n_j of the raw, global, undecayed use counts over the pool, the same
normalisation as the activation prior) and unnormalised (the older n / (1 + n)). The activation
prior is the record's share of need among the pool, exp(B_i - Bmax) / sum exp(B_j - Bmax) over the
pool's used records, so it does not depend on the time unit. For reference the run also reports
the previous logistic prior 1 / (1 + exp(-B)) ("activation-logistic (old)"), recomputed here. w = 0
is also compared with a search that does not pass the parameter, bit for bit.

A fifth workload isolates recency ("recency_topics_1h"): 12 topics, topic popularity not skewed,
every topic revisited every 2 or 3 sessions, and its current record replaced every 5 sessions
(staggered by topic), so the latest use is the best guide to the current record.

Cross-check (privacy and usefulness of per-principal activation): two agents read the same records
and the same topics but have different "current" records. Per-principal: each is ranked by its own
uses. Shared: both agents' uses are pooled under one id and both are ranked by the pool.

    python activation_eval.py [--out FILE] [--sessions N] [--topics N]
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import tempfile
import time
from pathlib import Path

import numpy as np

from annex import Database
from annex import activation as act
from annex.authority import Principal, ScopedCollection

T0 = 1_800_000_000_000_000
SEC = 1_000_000
DIM = 32
WEIGHTS = (0.0, 0.25, 0.5, 1.0)
CURATOR = Principal("curator", write=("shared",), read=("shared",))
READ = ("shared",)


class Clock:
    def __init__(self) -> None:
        self.now = T0

    def __call__(self) -> int:
        return self.now


class Workload:
    def __init__(self, n_topics, per_topic, seed, skew, tmp, mode="random") -> None:
        self.mode = mode  # "random": random topics and changes; "recency": fixed revisit schedule
        self.rng = np.random.default_rng(seed)
        self.n_topics, self.per_topic = n_topics, per_topic
        centres = self.rng.normal(size=(n_topics, DIM))
        self.centres = centres / np.linalg.norm(centres, axis=1, keepdims=True)
        self.db = Database(Path(tmp) / "db")
        self.db.create_collection("m", dim=DIM, index="flat", metric="cosine", scoped=True)
        writer = ScopedCollection(self.db.open_collection("m"), CURATOR)
        docs = []
        for t in range(n_topics):
            for j in range(per_topic):
                v = self.centres[t] + 0.15 * self.rng.normal(size=DIM) / np.sqrt(DIM)
                docs.append({"id": f"t{t}-{j}", "vector": v.astype(np.float32), "scope": "shared"})
        writer.upsert_many(docs)
        if skew:  # topic popularity ~ rank ** -skew
            w = 1.0 / np.arange(1, n_topics + 1) ** skew
            self.topic_p = w / w.sum()
        else:
            self.topic_p = None

    def view(self, principal_id):
        p = Principal(principal_id, read=READ)
        return ScopedCollection(self.db.open_collection("m"), p)

    def pick_topics(self, n, session=0):
        if self.mode == "recency":  # topic t is revisited every 2 (even t) or 3 (odd t) sessions
            return [t for t in range(self.n_topics) if (session + t) % (2 + t % 2) == 0]
        return self.rng.choice(self.n_topics, size=n, replace=False, p=self.topic_p)

    def query(self, topic):
        v = self.centres[topic] + 0.30 * self.rng.normal(size=DIM) / np.sqrt(DIM)
        return v.astype(np.float32)

    def new_current(self, current, session=0):
        if self.mode == "recency":  # every topic's current record changes every 5 sessions
            changed = [t for t in range(self.n_topics) if (session + t) % 5 == 0]
        else:
            changed = np.flatnonzero(self.rng.random(self.n_topics) < 0.1)
        for t in changed:
            others = [j for j in range(self.per_topic) if j != current[t]]
            current[t] = int(self.rng.choice(others))


class Meter:
    def __init__(self) -> None:
        self.rr: dict[str, list[float]] = {}
        self.first: dict[str, list[float]] = {}

    def add(self, name: str, ids: list[str], target: str) -> None:
        r = ids.index(target) + 1 if target in ids[:10] else 0
        self.rr.setdefault(name, []).append(1.0 / r if r else 0.0)
        self.first.setdefault(name, []).append(1.0 if r == 1 else 0.0)

    def table(self) -> dict:
        return {
            n: {
                "mrr@10": round(float(np.mean(v)), 4),
                "recall@1": round(float(np.mean(self.first[n])), 4),
                "queries": len(v),
            }
            for n, v in self.rr.items()
        }


def _bits(hits):
    return [(h.id, struct.pack("<d", float(h.score))) for h in hits]


def _logistic(b: float) -> float:
    return 1.0 / (1.0 + math.exp(-b)) if b >= 0 else math.exp(b) / (1.0 + math.exp(b))


def single(
    sessions=300, n_topics=200, per_topic=10, seed=0, spacing_s=3600, skew=None, mode="random"
) -> dict:
    """One agent, one principal."""
    clock = Clock()
    act._now_us = clock  # the simulated clock
    with tempfile.TemporaryDirectory() as tmp:
        w = Workload(n_topics, per_topic, seed, skew, tmp, mode)
        agent = w.view("agent")
        current = [int(x) for x in w.rng.integers(0, per_topic, size=n_topics)]
        counts: dict[str, int] = {}
        meter = Meter()
        w0_mismatch = 0
        for s in range(sessions):
            base = T0 + s * spacing_s * SEC
            topics = w.pick_topics(5, s)
            queries = [(int(t), w.query(int(t))) for t in topics]
            if s > 0:
                for i, (t, q) in enumerate(queries):
                    clock.now = base + i * 10 * SEC
                    target = f"t{t}-{current[t]}"
                    plain = agent.search(q, k=10, scopes=["shared"])
                    for wt in WEIGHTS:
                        res = agent.search(q, k=10, scopes=["shared"], prior_weight=wt)
                        meter.add(f"w={wt}", [h.id for h in res.hits], target)
                        if wt == 0.0 and (_bits(res.hits) != _bits(plain.hits)):
                            w0_mismatch += 1
                    pool = agent.search(q, k=50, scopes=["shared"]).hits
                    n = {h.id: counts.get(h.id, 0) for h in pool}
                    total = sum(n.values())
                    found = act.log_for(agent.collection).priors(
                        "agent", [f"shared\x1f{h.id}" for h in pool], clock.now
                    )
                    old = {
                        h.id: (_logistic(f[0]) if (f := found[f"shared\x1f{h.id}"]) else 0.0)
                        for h in pool
                    }
                    kinds = {
                        "popularity-normalised": {
                            i: c / total if total else 0.0 for i, c in n.items()
                        },
                        "popularity-unnormalised": {i: c / (1 + c) for i, c in n.items()},
                        "activation-logistic (old)": old,
                    }
                    for name, prior in kinds.items():
                        for wt in WEIGHTS:
                            ranked = sorted(pool, key=lambda h: -(h.score + wt * prior[h.id]))
                            meter.add(f"{name} w={wt}", [h.id for h in ranked], target)
            for i, (t, _q) in enumerate(queries):  # the agent confirms what it used
                clock.now = base + 60 * SEC + i
                rid = f"t{t}-{current[t]}"
                agent.mark_used([rid], session=f"s{s}", scope="shared")
                counts[rid] = counts.get(rid, 0) + 1
            w.new_current(current, s)
        out = meter.table()
        out["_w0_equals_plain_search"] = w0_mismatch == 0
        return out


def two_agents(
    sessions=300, n_topics=200, per_topic=10, seed=0, spacing_s=3600, skew=None, mode="random"
) -> dict:
    """Two agents with different current records for the same topics."""
    clock = Clock()
    act._now_us = clock
    with tempfile.TemporaryDirectory() as tmp:
        w = Workload(n_topics, per_topic, seed, skew, tmp, mode)
        own = {a: w.view(a) for a in ("a1", "a2")}
        pooled = w.view("pooled")
        cur = {a: [int(x) for x in w.rng.integers(0, per_topic, size=n_topics)] for a in own}
        meter = Meter()
        for s in range(sessions):
            base = T0 + s * spacing_s * SEC
            topics = [int(t) for t in w.pick_topics(5, s)]
            queries = {a: [(t, w.query(t)) for t in topics] for a in own}
            if s > 0:
                for a in own:
                    for i, (t, q) in enumerate(queries[a]):
                        clock.now = base + i * 10 * SEC
                        target = f"t{t}-{cur[a][t]}"
                        for wt in WEIGHTS[1:]:  # w = 0 is "similarity only" below
                            r1 = own[a].search(q, k=10, scopes=["shared"], prior_weight=wt)
                            meter.add(f"per-principal w={wt}", [h.id for h in r1.hits], target)
                            r2 = pooled.search(q, k=10, scopes=["shared"], prior_weight=wt)
                            meter.add(f"shared w={wt}", [h.id for h in r2.hits], target)
                        r0 = own[a].search(q, k=10, scopes=["shared"])
                        meter.add("similarity only", [h.id for h in r0.hits], target)
            for a in own:
                for i, (t, _q) in enumerate(queries[a]):
                    clock.now = base + 60 * SEC + i
                    rid = f"t{t}-{cur[a][t]}"
                    own[a].mark_used([rid], session=f"s{s}", scope="shared")
                    pooled.mark_used([rid], session=f"s{s}-{a}", scope="shared")
            for a in own:
                w.new_current(cur[a], s)
        return meter.table()


def run(
    sessions=300, n_topics=200, per_topic=10, seed=0, spacing_s=3600, skew=None, mode="random"
) -> dict:
    t = time.perf_counter()
    out = {
        "config": {
            "records": n_topics * per_topic,
            "topics": n_topics,
            "per_topic": per_topic,
            "sessions": sessions,
            "queries_per_session": 5 if mode == "random" else "2-3 topics every 2-3 sessions",
            "change": "p=0.1 per topic per session" if mode == "random" else "every 5 sessions",
            "spacing_seconds": spacing_s,
            "topic_skew": skew,
            "seed": seed,
            "dim": DIM,
            "k": 10,
            "pool": 50,
        },
        "single_agent": single(sessions, n_topics, per_topic, seed, spacing_s, skew, mode),
        "two_agents": two_agents(sessions, n_topics, per_topic, seed, spacing_s, skew, mode),
    }
    out["seconds"] = round(time.perf_counter() - t, 1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(Path(__file__).with_name("activation_eval.json")))
    ap.add_argument("--sessions", type=int, default=300)
    ap.add_argument("--topics", type=int, default=200)
    args = ap.parse_args()
    out_path = Path(args.out)
    previous = json.loads(out_path.read_text()) if out_path.exists() else {}
    original = act._now_us
    try:
        result = {
            "uniform_topics_1h": run(args.sessions, args.topics),
            "zipf_topics_1h": run(args.sessions, args.topics, skew=1.0),
            "uniform_topics_1min": run(args.sessions, args.topics, spacing_s=60),
            "uniform_topics_1day": run(args.sessions, args.topics, spacing_s=86400),
            "recency_topics_1h": run(args.sessions, 12, mode="recency"),
        }
    finally:
        act._now_us = original
    for name, r in result.items():  # the numbers of the logistic prior's first run, kept as given
        old = previous.get(name, {})
        if "previous_activation" in old:
            r["previous_activation"] = old["previous_activation"]
        elif "single_agent" in old:
            r["previous_activation"] = {
                part: {k: v for k, v in old[part].items() if k.startswith(("w=", "per-", "shared"))}
                for part in ("single_agent", "two_agents")
            }
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    for name, r in result.items():
        print(name, f"({r['seconds']} s)")
        for part in ("single_agent", "two_agents"):
            for k, v in r[part].items():
                if isinstance(v, dict):
                    print(
                        f"  {part:13s} {k:26s} mrr@10 {v['mrr@10']:.4f}  recall@1 {v['recall@1']:.4f}"
                    )


if __name__ == "__main__":
    main()
