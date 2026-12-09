# ruff: noqa
"""BM25 differential: the incremental index (adds, removes, re-adds, groups) against a naive recomputation from the texts."""
import math, random, sys
from collections import Counter
from annex.text import BM25Index, Tokenizer

seed0 = int(sys.argv[1]) if len(sys.argv) > 1 else 1
runs = int(sys.argv[2]) if len(sys.argv) > 2 else 200
WORDS = ["the", "a", "vector", "search", "Index", "Ünïcode", "naïve", "data", "base", "x", "y", "42", "e-mail", "don't", "graph", "graphs", "running", "run", "", "ß", "İstanbul", "日本語", "foo_bar", "a1", "A1"]
tok = Tokenizer()
bad = []
for run in range(runs):
    rng = random.Random(seed0 * 10000 + run)
    idx = BM25Index(k1=rng.choice([1.2, 0.5, 2.0]), b=rng.choice([0.75, 0.0, 1.0]))
    docs, grp = {}, {}
    for step in range(rng.randint(5, 120)):
        op = rng.random()
        key = rng.randrange(25)
        if op < .6:
            text = " ".join(rng.choice(WORDS) for _ in range(rng.randint(0, 12)))
            g = rng.choice([None, "a", "b", "c"])
            idx.add(key, text, g); docs[key] = text; grp[key] = g
        else:
            idx.remove(key); docs.pop(key, None); grp.pop(key, None)
    def naive(query, groups=None, allow=None):
        terms = tok.tokenize(query)
        members = [k for k in docs if groups is None or (grp[k] is not None and groups(grp[k]))]
        if not terms or not members: return {}
        toks = {k: tok.tokenize(docs[k]) for k in members}
        n = len(members); avgdl = (sum(len(t) for t in toks.values()) / n) or 1.0
        df = Counter(); [df.update(set(t)) for t in toks.values()]
        out = {}
        for term in terms:
            if df[term] == 0: continue
            idf = math.log(1.0 + (n - df[term] + 0.5) / (df[term] + 0.5))
            for k, t in toks.items():
                if allow is not None and not allow(k): continue
                tf = t.count(term)
                if tf == 0: continue
                out[k] = out.get(k, 0.0) + idf * (tf * (idx.k1 + 1.0)) / (tf + idx.k1 * (1.0 - idx.b + idx.b * len(t) / avgdl))
        return out
    for _ in range(6):
        q = " ".join(rng.choice(WORDS) for _ in range(rng.randint(1, 4)))
        grp_pred = rng.choice([None, lambda g: g in ("a", "b"), lambda g: g == "c", lambda g: False])
        allow = rng.choice([None, lambda k: k % 2 == 0])
        want = naive(q, grp_pred, allow)
        got = dict(idx.search(q, 1000, groups=grp_pred, allow=allow))
        if set(got) != set(want) or any(abs(got[k] - want[k]) > 1e-9 * (1 + abs(want[k])) for k in got):
            bad.append((seed0, run, q, "scores differ", sorted(set(got) ^ set(want))[:3]))
        # a document's own text must find it when it is a rare term (rank sanity), via its stored token list
    # internal consistency of the incremental statistics
    if idx.num_docs != len(docs): bad.append((seed0, run, "num_docs", idx.num_docs, len(docs)))
    if abs(idx._total_len - sum(len(tok.tokenize(t)) for t in docs.values())) > 0: bad.append((seed0, run, "total_len drift"))
    for g in (None, "a", "b", "c"):
        want_n = sum(1 for k in docs if grp[k] == g)
        if idx._group_docs.get(g, 0) != want_n: bad.append((seed0, run, "group count drift", g, idx._group_docs.get(g, 0), want_n))
        want_len = sum(len(tok.tokenize(docs[k])) for k in docs if grp[k] == g)
        if idx._group_len.get(g, 0) != want_len: bad.append((seed0, run, "group length drift", g))
    stale = [t for t, p in idx._postings.items() if not p]
    if stale: bad.append((seed0, run, "empty postings kept", stale[:2]))
print(f"seed {seed0}: {runs} random indexes, problems {len(bad)}")
for b in bad[:8]: print(" ", b)
