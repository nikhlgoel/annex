"""Using a record must never change what the engine knows about where it came from.

Human memory fails this way. Reading a list of associates (bed, rest, awake, tired...) makes people "remember" a word that
was never on it (Roediger & McDermott 1995: the critical lure was recalled 40% of the time, 55% for the expanded set,
against 14% for other words); a reminder before new learning makes items of the new list slip into the old one
(Hupbach et al. 2007); and warnings against misinformation work only under limited circumstances (Loftus 2005). In each,
the retrieval or the reminder changed the record or its attribution. In ANNEX a use (``mark_used``) and a ranking by
the caller's own history (``prior_weight``) are the nearest things to a retrieval that leaves a trace, so this test pins
the property the research note rests on: they write to the activation log, and nowhere into the record, its source class
(observed, told, inferred, summarised), its version or the collection's sequence; and no amount of use turns an
inferred record into one a search for observed records returns.

The test fails on a build in which a use rewrites a record (checked by hand against such a build; see
``docs/research/human-memory.md``).
"""

from __future__ import annotations

import numpy as np
import pytest

from annex import Database
from annex import activation as act
from annex.authority import Principal, ScopedCollection

DIM = 8
T0 = 1_800_000_000_000_000
SEC = 1_000_000
ALICE = Principal(
    "alice", write=("user:alice",), read=("user:alice",), sources=("observed", "inferred")
)


@pytest.fixture
def clock(monkeypatch):
    now = {"t": T0}
    monkeypatch.setattr(act, "_now_us", lambda: now["t"])
    return now


def unit(seed, jitter=0.0):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=DIM) + (rng.normal(size=DIM) * jitter if jitter else 0.0)
    return (v / np.linalg.norm(v)).astype(np.float32)


def capture(db):
    """Everything stored about every record: text, vector bits, metadata (source, author, times, links), version, and
    the sequence the collection has reached."""
    col = db.open_collection("m")
    rows = {}
    for key, ver in col._versions.items():
        rows[ver.doc_id] = (
            ver.born,
            ver.dead,
            ver.text,
            repr(sorted(ver.metadata.items())),
            np.array(col._index.space.get(key)).tobytes(),
        )
    return col.current_seq, len(col), rows


def test_use_and_use_ranking_never_rewrite_a_record_or_its_source_class(tmp_path, clock):
    db = Database(tmp_path / "db")
    db.create_collection("m", dim=DIM, index="flat", metric="cosine", scoped=True)
    v = ScopedCollection(db.open_collection("m"), ALICE)
    docs = [
        {
            "id": f"seen{i}",
            "vector": unit(0, 0.1 * (i + 1)),
            "scope": "user:alice",
            "text": f"seen {i}",
            "source": "observed",
        }
        for i in range(5)
    ] + [
        {
            "id": f"guess{i}",
            "vector": unit(0, 0.12 * (i + 1)),
            "scope": "user:alice",
            "text": f"guess {i}",
            "source": "inferred",
        }
        for i in range(25)
    ]
    v.upsert_many(docs)
    before = capture(db)

    # a heavy history of use, all on inferred records, across many sessions and months
    for n in range(60):
        clock["t"] = T0 + n * 86_400 * SEC
        v.mark_used(["guess0", "guess1", f"guess{2 + n % 20}"], session=f"s{n}", scope="user:alice")
        v.search(unit(0), k=5, scopes=["user:alice"], prior_weight=1.0)
    clock["t"] += SEC

    assert capture(db) == before, "a use or a ranking by use changed what is stored"

    # the use does move the ranking (so the test is not vacuous) ...
    plain = [h.id for h in v.search(unit(0), k=30, scopes=["user:alice"]).hits]
    ranked = [h.id for h in v.search(unit(0), k=30, scopes=["user:alice"], prior_weight=1.0).hits]
    assert plain != ranked

    # ... but never the label: an inferred record is inferred however often it was used,
    for h in v.search(unit(0), k=30, scopes=["user:alice"], prior_weight=1.0).hits:
        assert h.provenance["source"] == ("observed" if h.id.startswith("seen") else "inferred")
    # and a search for observed records never returns one, however used
    only_observed = v.search(unit(0), k=30, scopes=["user:alice"], sources=["observed"])
    assert {h.id for h in only_observed.hits} == {f"seen{i}" for i in range(5)}
    only_observed_ranked = v.search(
        unit(0), k=30, scopes=["user:alice"], sources=["observed"], prior_weight=1.0
    )
    assert {h.id for h in only_observed_ranked.hits} == {f"seen{i}" for i in range(5)}

    # nothing is created either: a record never stored cannot be retrieved because its neighbours were used
    assert v.get("guess25", scope="user:alice") is None
    assert len(db.open_collection("m")) == 30

    # and it holds across a reopen, where the log is read back from disk
    db.close()
    db2 = Database(tmp_path / "db")
    assert capture(db2)[1:] == before[1:]
    v2 = ScopedCollection(db2.open_collection("m"), ALICE)
    assert [h.id for h in v2.search(unit(0), k=30, scopes=["user:alice"], prior_weight=1.0).hits]
    db2.close()
