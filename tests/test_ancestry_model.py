"""What a record goes with is what its writer named, whatever anyone else does.

Two things must hold for every principal, whatever the others write, copy, delete or erase, and across restarts:

* a derived record goes when any record it was made from is erased, however far back (no one can cut a source off it);
* it goes for no other reason (no one can tie it to a record of their own).

The engine keeps a set of ids with each record. The model here keeps none: a version is an object that points at the very
versions it was made from, and an erasure takes everything from which an erased record can be reached. The two must agree
after every step on which records are left, what they say, and which writes were refused.
"""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass

import pytest

from annex import Database
from annex.authority import NEW, Principal, compose_id, open_scoped
from annex.db import ancestors_of
from annex.errors import ConflictError, NotFoundError, SchemaError

DIM = 2
Q = [1.0, 0.0]
TEAM, ORG = "team:t", "team:t2"  # one name begins with the other: they are still two scopes
ALL = ("observed", "told", "inferred", "summarised")
At = tuple[str, str]  # scope, id


def home(name):
    return f"user:{name}"


def member(name, promote=()):
    scopes = (home(name), TEAM)
    return Principal(name, write=scopes, read=(*scopes, ORG), promote=promote, sources=ALL)


ALICE, BOB, MALLORY = member("alice", promote=(TEAM,)), member("bob"), member("mallory")
CURATOR = Principal("curator", read=("*",), promote=("*",), sources=ALL)
ROOT = Principal("root", admin=True, write=("*",), sources=ALL)


def create(path):
    db = Database(path)
    db.create_collection("m", dim=DIM, index="flat", metric="l2", scoped=True)
    return db


def doc(at, text, sources=()):
    out = {"id": at[1], "scope": at[0], "vector": Q, "text": text, "source": "observed"}
    if sources:
        named = [{"id": i, "scope": s, "version": number} for (s, i), number in sources]
        out |= {"source": "summarised", "derived_from": named}
    return out


# -- every short history of one shared note ----------------------------------------------------------

X, Z, Y, BAIT = (
    (home("alice"), "x"),
    (home("alice"), "z"),
    (home("bob"), "y"),
    (home("mallory"), "b"),
)
#: what a step leaves the note made from; None: no note. "copy" does nothing to a note that exists
STEPS = {
    "alice, from her x": {X},
    "alice, from nothing": set(),
    "mallory, from her bait": {BAIT},
    "mallory, from nothing": set(),
    "mallory deletes": None,
    "mallory erases": None,
    "curator copies bob's, made from y": {Y},
}


@pytest.mark.parametrize("between", ["nothing", "reopen", "vacuum"])
def test_every_short_history_of_a_shared_note(tmp_path, between):
    """All 343 histories of three steps, side by side on notes of their own. Alice reads the note after every step.
    A summary of what she read is stored only if that is still the note, and then goes with exactly what that version
    was made from. A summary of the note her own request writes goes with exactly what that request says."""
    db = create(tmp_path / "db")

    def view(principal):
        return open_scoped(db, "m", principal)

    def number(at):
        return view(ROOT).get(at[1], scope=at[0]).version

    histories = list(itertools.product(STEPS, repeat=3))
    note = [(TEAM, f"n{k}") for k in range(len(histories))]
    for principal, own in ((ALICE, [X, Z]), (BOB, [Y]), (MALLORY, [BAIT])):
        view(principal).upsert_many([doc(at, "source") for at in own])
    from_y = [((home("bob"), i), "bob's", [(Y, number(Y))]) for _, i in note]
    view(BOB).upsert_many([doc(*d) for d in from_y])
    now: list[set[At] | None] = [None] * len(histories)  # what each note is made from
    read: list[list[tuple[int, set[At]]]] = [[] for _ in histories]
    for step in range(3):
        for name, sources in STEPS.items():
            lanes = [k for k, history in enumerate(histories) if history[step] == name]
            who = ALICE if name.startswith("alice") else MALLORY
            if name == "mallory deletes":
                for k in lanes:
                    view(who).delete(note[k][1], scope=TEAM)
            elif name == "mallory erases":
                view(who).erase([note[k][1] for k in lanes], scope=TEAM)
            elif name.startswith("curator"):
                lanes = [k for k in lanes if now[k] is None]
                for k in lanes:
                    view(CURATOR).promote(note[k][1], from_scope=home("bob"), to_scope=TEAM)
            else:
                named = [(at, number(at)) for at in sources]
                view(who).upsert_many([doc(note[k], name, named) for k in lanes])
            for k in lanes:
                now[k] = None if sources is None else set(sources)
                if name.startswith("curator"):
                    now[k].add((home("bob"), note[k][1]))
        for k, sources in enumerate(now):
            if sources is not None:
                read[k].append((view(ALICE).get(note[k][1], scope=TEAM).version, sources))
        if between == "reopen":
            db.close()
            db = Database(tmp_path / "db")
        elif between == "vacuum":
            db.open_collection("m").vacuum()

    summary: dict[At, set[At]] = {}  # what each stored summary goes with
    refused = 0
    for k in range(len(histories)):
        current = number(note[k]) if now[k] is not None else None
        for version, sources in dict(read[k]).items():
            at = (home("alice"), f"s{k}-{version}")
            try:
                view(ALICE).upsert_many([doc(at, "summary", [(note[k], version)])])
            except (ConflictError, NotFoundError):
                assert version != current, histories[k]
                refused += 1
            else:
                assert version == current, histories[k]
                summary[at] = {note[k], *sources}
        for sources in ([], [(Z, number(Z))]):
            at = (home("alice"), f"new{k}-{len(sources)}")
            both = [doc(at, "summary", [(note[k], NEW)]), doc(note[k], "rewritten", sources)]
            view(ALICE).upsert_many(both)
            summary[at] = {note[k], *(at for at, _ in sources)}
    assert refused > 300 and len(summary) > 900

    gone: set[At] = set()
    for who, at in ((MALLORY, BAIT), (BOB, Y), (ALICE, X), (ALICE, Z)):
        view(who).erase([at[1]], scope=at[0])
        gone.add(at)
        for s, sources in summary.items():
            assert (view(ALICE).get(s[1], scope=s[0]) is None) == bool(sources & gone), (s, at)
    view(ALICE).erase([i for _, i in note], scope=TEAM)
    assert not any(view(ALICE).get(i, scope=s) for s, i in summary)
    db.close()


# -- random histories of several principals ----------------------------------------------------------


@dataclass(eq=False)
class Version:
    """One version of a record, and the very versions it was made or copied from."""

    at: At
    by: str
    text: str
    sources: tuple[Version, ...] = ()
    copied_from: str | None = None  # a scope
    superseded: bool = False
    number: int | None = None  # what the engine calls it

    def behind(self) -> set[Version]:
        seen: set[Version] = set()
        todo = list(self.sources)
        while todo:
            if (v := todo.pop()) not in seen:
                seen.add(v)
                todo += v.sources
        return seen

    def named(self) -> set[At]:
        """The direct sources its provenance gives: a copy says what its original says."""
        if self.copied_from is not None:
            return self.sources[0].named()
        return {s.at for s in self.sources} - {self.at}


class Refused(Exception):
    """The model says that a write must be refused."""


class World:
    WRITERS = (ALICE, BOB, MALLORY, ROOT)
    SCOPES = (home("alice"), home("bob"), home("mallory"), TEAM, ORG)
    PLACES = tuple(itertools.product(SCOPES, "abc"))

    def __init__(self, path, seed):
        self.path, self.rng = path, random.Random(seed)
        self.db = create(path)
        self.now: dict[At, Version] = {}
        #: the versions each principal has read, new and old
        self.read: dict[str, list[Version]] = {p.id: [] for p in (*self.WRITERS, CURATOR)}
        self.given: set[tuple[str, int]] = set()  # version numbers, each with its scope
        self.count = {"accepted": 0, "refused": 0, "went": 0, "spared": 0}
        self.texts = itertools.count()

    def view(self, principal):
        return open_scoped(self.db, "m", principal)

    # -- what is asked for ------------------------------------------------------------------------
    def look(self):
        """A principal reads what is there. It may act on it much later."""
        who = self.rng.choice((*self.WRITERS, CURATOR))
        for at in self.rng.sample(self.PLACES, 5):
            if who.can_read(at[0]) and at in self.now:
                assert self.view(who).get(at[1], scope=at[0]).version == self.now[at].number
                self.read[who.id].append(self.now[at])

    def pick_sources(self, who, targets, n):
        """Up to three sources: mostly records read just now or written by the same request before its ``n``-th; now and
        then one read long ago, or one that the request does not write or writes from the ``n``-th."""
        out: dict[At, Version | str] = {}
        for _ in range(self.rng.choice((0, 1, 1, 2, 3))):
            seen, roll = self.read[who.id], self.rng.random()
            if roll < 0.2 and n > 0:
                out[self.rng.choice(targets[:n])] = NEW
            elif roll < 0.25:
                out[self.rng.choice([*targets, self.rng.choice(self.PLACES)])] = NEW
            elif roll < 0.35 and seen:
                old = self.rng.choice(seen)
                out[old.at] = old
            elif here := [v for v in self.now.values() if who.can_read(v.at[0])]:
                v = self.rng.choice(here)
                out[v.at] = v
        return {at: v for at, v in out.items() if who.can_read(at[0])}

    def make(self, who, wanted):
        """The versions a request makes, or :class:`Refused`. ``wanted``: (place, sources) pairs."""
        made = [Version(at, who.id, f"text {next(self.texts)}") for at, _ in wanted]
        for v, (_, sources) in zip(made, wanted, strict=True):
            for at, source in sources.items():
                if source == NEW:
                    same = [m for m in made if m.at == at]
                    if len(same) != 1:
                        raise Refused("not written here, or twice")
                    source = same[0]
                elif self.now.get(at) is not source:  # not equal: the very version that was read
                    raise Refused("no longer what was read")
                v.sources += (source,)
        if any(v in v.behind() for v in made):
            raise Refused("a circle")
        return made

    def asked(self, version, sources):
        named = [(at, NEW if v == NEW else v.number) for at, v in sources.items()]
        return doc(version[0], version[1], named)

    def attempt(self, call, wanted=()):
        """Run ``call``; it must be refused exactly when the model says so."""
        try:
            call()
        except (SchemaError, ConflictError, NotFoundError) as exc:
            assert isinstance(wanted, Refused), f"refused, but nothing is wrong with it: {exc}"
            self.count["refused"] += 1
            return False
        assert not isinstance(wanted, Refused), f"accepted, although: {wanted}"
        self.count["accepted"] += 1
        return True

    def stored(self, version):
        """The engine took ``version``: it is what its place holds, under a number never given there before."""
        scope, i = version.at
        version.number = self.view(ROOT).get(i, scope=scope).version
        assert (scope, version.number) not in self.given
        self.given.add((scope, version.number))
        self.now[version.at] = version

    # -- steps ------------------------------------------------------------------------------------
    def write(self):
        who = self.rng.choice(self.WRITERS)
        places = [at for at in self.PLACES if who.can_write(at[0])]
        targets = self.rng.sample(places, self.rng.choice((1, 1, 2, 3, 4)))
        if self.rng.random() < 0.05:
            targets.append(targets[0])
        wanted = [(at, self.pick_sources(who, targets, n)) for n, at in enumerate(targets)]
        try:
            made = self.make(who, wanted)
        except Refused as why:
            made = why
        texts = (
            [f"refused {next(self.texts)}" for _ in wanted] if isinstance(made, Refused) else None
        )
        docs = [
            self.asked((at, texts[n] if texts else made[n].text), sources)
            for n, (at, sources) in enumerate(wanted)
        ]
        if self.attempt(lambda: self.view(who).upsert_many(docs), made):
            for v in {v.at: v for v in made}.values():  # the last one, of a place written twice
                self.stored(v)

    def supersede(self):
        who = self.rng.choice(self.WRITERS)
        olds = [v for v in self.read[who.id][-8:] if who.can_write(v.at[0])]
        if not olds:
            return
        old = self.now.get(self.rng.choice(olds).at)
        if old is None:
            return
        at = (old.at[0], self.rng.choice("abcd"))
        sources = self.pick_sources(who, [at], 0)
        try:
            if old.superseded or at in self.now:
                raise Refused("superseded already, or the id is taken")
            (made,) = self.make(who, [(at, sources)])
        except Refused as why:
            made = why
        text = "refused" if isinstance(made, Refused) else made.text
        fix = self.asked((at, text), sources)
        done = self.attempt(
            lambda: self.view(who).supersede(old.at[1], fix, old_scope=old.at[0]), made
        )
        if done:
            self.stored(made)
            marked = Version(old.at, old.by, old.text, old.sources, old.copied_from, True)
            self.stored(marked)

    def promote(self):
        who = self.rng.choice((ALICE, CURATOR))
        scope, i = self.rng.choice(self.PLACES)
        to = TEAM if who is ALICE else self.rng.choice((TEAM, ORG))
        source = self.now.get((scope, i))
        if not who.can_read(scope):
            return
        ok = source is not None and not source.superseded and (to, i) not in self.now
        done = self.attempt(
            lambda: self.view(who).promote(i, from_scope=scope, to_scope=to),
            () if ok else Refused("nothing to copy, or something in the way"),
        )
        if done:
            self.stored(Version((to, i), source.by, source.text, (source,), scope))

    def delete(self):
        who = self.rng.choice(self.WRITERS)
        at = self.rng.choice([at for at in self.PLACES if who.can_write(at[0])])
        assert self.view(who).delete(at[1], scope=at[0]) == (self.now.pop(at, None) is not None)

    def erase(self):
        """Erased records take everything made from them, and nothing else, whoever wrote it."""
        who = self.rng.choice(self.WRITERS)
        scope = self.rng.choice([s for s in self.SCOPES if who.can_write(s)])
        asked = {(scope, i) for i in self.rng.sample("abcd", self.rng.choice((1, 1, 2)))}
        receipt = self.view(who).erase([i for _, i in asked], scope=scope)
        gone = {
            at: v
            for at, v in self.now.items()
            if at in asked or any(source.at in asked for source in v.behind())
        }
        linked = [v for at, v in gone.items() if at not in asked]
        copies = sum(v.copied_from is not None for v in linked)
        assert receipt["promoted_copies_erased"] == copies
        assert receipt["derived_records_erased"] == len(linked) - copies
        for at in gone:
            del self.now[at]
        self.count["went"] += len(linked)
        self.count["spared"] += sum(bool(v.sources) for v in self.now.values())

    def maintain(self):
        coll = self.db.open_collection("m")
        what = self.rng.choice(("reopen", "reopen", "vacuum", "rebuild", "compact", "flush"))
        if what == "reopen":
            self.db.close()
            self.db = Database(self.path)
        elif what == "vacuum":
            coll.vacuum()
        elif what == "rebuild":
            coll.rebuild_index()
        elif what == "compact":
            coll._store.drop_shadowed()  # noqa: SLF001
        else:
            coll.flush()

    # -- after every step -------------------------------------------------------------------------
    def check(self):
        coll = self.db.open_collection("m")
        assert len(coll) == len(self.now)
        reader = self.rng.choice((*self.WRITERS, CURATOR))
        for at, v in self.now.items():
            hit = coll.get(compose_id(*at))
            assert hit is not None, f"{at} is gone, although nothing it was made from was erased"
            assert (hit.text, hit.version) == (v.text, v.number)
            behind = {source.at for source in v.behind()} - {at}
            kept = ancestors_of(hit.metadata) - {compose_id(*at)}
            assert kept == {compose_id(*a) for a in behind}
            if not reader.can_read(at[0]):
                continue
            told = self.view(reader).get(at[1], scope=at[0]).provenance
            shown = {a for a in v.named() if reader.can_read(a[0])}
            assert {(s["scope"], s["id"]) for s in told["derived_from"]} == shown
            scopes = {at[0], v.copied_from, *(scope for scope, _ in shown)}
            assert told["hidden_sources"] == any(scope not in scopes for scope, _ in behind)

    def run(self, steps):
        kinds = {
            self.look: 5,
            self.write: 8,
            self.supersede: 1,
            self.promote: 2,
            self.delete: 1,
            self.erase: 1,
            self.maintain: 1,
        }
        for step in self.rng.choices(list(kinds), weights=list(kinds.values()), k=steps):
            step()
            self.check()


@pytest.mark.parametrize("seed", range(10))
def test_several_principals_against_the_model(tmp_path, seed):
    world = World(tmp_path / "db", seed)
    world.run(800)
    world.db.close()
    # the run was worth something: writes of both kinds, and erasures that took and that spared derived records
    assert all(n >= 40 for n in world.count.values()), world.count
