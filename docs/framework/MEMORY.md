# PROVE-M: what agent memory should take from human memory, and what it must not

- **Status**: round 14. R22 and R24 are **implemented and tested** (`src/annex/authority.py`, `tests/test_memory_rules.py`,
  170 tests; RESULTS R14). R23 is implemented and tested (`tests/test_supersede.py`); R25 is implemented and tested (T035). R26 was measured on LongMemEval-S and is not adopted as a default (T036, RESULTS R19); R27 is a design only. Each rule names the test that decides it.
- **Evidence**: [`docs/research/human-memory.md`](../research/human-memory.md), 47 sources opened, with
  the claims that failed verification or replication listed at its end.

## The one principle

Human memory is good at deciding **what comes to mind**: recent, frequent, important and
context-matching things surface first, and related episodes arrive together. It is bad at keeping
**what actually happened**: it forgets, it rewrites, and it loses track of where a memory came from
(source monitoring errors, the misinformation effect).

A machine does not have to accept that trade. So:

> **Memory mechanisms may change ranking and derived views. They never change the record.**
> The episodic record stays exact, attributed and erasable (R1-R21). Everything human-like is a
> layer computed from it: recomputable, attributable, switchable off, and named in every answer.

Systems that summarise on write, merge duplicates or decay records away copy the weakness along
with the strength. This is the line PROVE-M draws.

## Rules

| Rule | Statement | From | Test that decides it | Status |
|---|---|---|---|---|
| R22 | **Source class.** Every record is `observed`, `told`, `inferred` or `summarised`. The class is set at write by the writer's authority, travels with every hit, can be filtered on, and is never upgraded. Derived classes carry the ids they were derived from | Source monitoring, misinformation effect (strong) | Seeded misinformation suite: rate at which an injected or inferred claim is returned as `told` or `observed` must be 0 | **Implemented and tested** (commit 6c48a94; `tests/test_memory_rules.py`). Seeded misinformation suite through library, HTTP and MCP: 0 inferred or injected records returned as `told` or `observed`. MCP descriptors at version 2. Back-pointers on derived classes are built (T125, `derived_from`), optional, and checked at write; `tests/test_derived_erasure.py` |
| R23 | **Supersede, never overwrite.** A correction is a new version with its own valid time; the old one stays, marked superseded. "What did we hold on date X" is an exact query. Reads have no effect on content. Erasure (R18-R19) still removes every version | Knowledge-update is a LongMemEval question type; Zep's result on it is mixed (gpt-4o-mini 76.9 to 74.4, gpt-4o 78.2 to 83.3, its Table 4), so it does not by itself support the rule; reconsolidation as "rewrite on read" is contested in humans and is rejected | Knowledge-update set: current answer at top 1; as-of answers exact against a replayed log | **Implemented and tested** (T033: `2853969`, `835cac1`, `06fca21`; `tests/test_supersede.py`). As-of reflects what is still stored: deletes and erasures are not history |
| R24 | **Time is a query dimension.** Event time is indexed; queries may carry a time range; relative phrases are resolved by the client, not guessed by the engine | LongMemEval: time-aware retrieval improved recall by 6.8-11.3% | Temporal-reasoning set, with and without the range | **Implemented and tested** (commit 6c48a94; `tests/test_memory_rules.py`). Event time is RFC 3339 with an explicit offset, stored as integer microseconds, searched as a half-open range; records without a time never match a range. The recall gain cited from LongMemEval has not been measured here |
| R25 | **Activation is a prior, never a deletion.** `B = ln(sum over uses of age^-d)` from a use log, where a use is a retrieval the client confirmed it used, counted once per session. `B` enters ranking with an explicit, bounded weight; the answer reports similarity and prior separately; weight 0 gives today's exact ranking. Activation is computed only from the caller's visible scopes | Anderson & Schooler 1991 (need probability follows recency and frequency as power laws); Ebbinghaus replication | Held-out future queries: ranking gain over similarity alone, against a popularity-bias baseline; a cross-tenant test that one tenant's use never moves another's ranking | **Implemented and tested** (T035: `src/annex/activation.py`, `tests/test_activation.py`, `benchmarks/experiments/memory/activation_eval.py`). The prior is each record's share of need within the candidate pool; weight 0 gives the exact similarity ranking bit for bit |
| R26 | **Neighbours arrive together.** A hit can be expanded to the records next to it in its session, forward first, returned as one group; the number of groups is capped. Scope remains a hard filter | Contiguity effect in free recall (strong); chunk-limited capacity | Questions whose answer sits beside the matching turn; tokens per answered question | **Measured, not adopted as a default** (T036, RESULTS R19). At an equal number of returned turns, neighbour groups lose to flat top-N on LongMemEval-S (470 questions): N = 10 recall_all 0.753 flat against 0.704 for forward 1. They help single-session questions at small budgets (single-session-assistant 0.946 to 1.000) and hurt multi-session, temporal and knowledge-update questions. If built, a per-query option or conditional on the query; not tested |
| R27 | **Consolidation is derived and revocable.** An offline job may write `summarised` records with back-pointers, replaying episodes in a deterministic order of utility (need times gain: need from the R25 use log, gain is zero unless a derived answer would change). Each run interleaves new episodes with a sample of older ones and existing derived records and updates the derived tier in small steps, never rebuilding it from the latest batch alone, so quiet old material is not starved. Erasing or superseding a source invalidates everything derived from it. Exact search always resolves to verbatim records. A derived hit can be expanded to the records it was derived from | Complementary learning systems: connectionist simulation (catastrophic interference without interleaving) plus rodent reactivation; the paper itself reports little direct evidence for cortical reinstatement. Replay order: Mattar and Daw 2018, a normative model that reproduces replay phenomena qualitatively, not a process account | Multi-session synthesis set with and without the job; erasure suite extended to derived records: 0 survivors; old derived answers do not degrade after a run; false-claim set (statements consistent with the sources but never made) asked of the summary alone and of the summary with its sources, reporting how often each is accepted | **Erasure half implemented** (T125, L55): erasing a source erases what declared it as a source. Not built: the offline job, invalidation on supersede, expansion beyond `derived_from` in provenance (L56) |

## Why R25 needs the scope clause

Round 10 found that collection-wide lexical statistics let one tenant read another's document
frequencies out of its own scores. A use log is the same kind of object. If activation were
computed over all tenants, a tenant could learn what others retrieve by watching its own ranking
move. The rule from R20 applies unchanged: statistics a caller can observe are computed only over
what it may read.

## Deliberately not copied

- Deleting by decay. Forgetting is a ranking and tiering policy; removal is only erasure, on request.
- Rewriting a record when it is read.
- Merging near-duplicates. Embeddings of near-identical texts collapse, so the difference is kept in
  structure (version, time, scope), which is what pattern separation suggests.
- Fixed capacity constants (seven, four) and brain-capacity figures (no primary source for 2.5 PB).
- Context matching as a guarantee: the best-known result failed its only replication, and the 2001
  meta-analysis gives a small mean effect (d = .28) that is smallest for meaningful, associatively
  encoded material (d = .13), which agent text is. If a context boost is ever added it is an ablation
  with default weight 0.
- Importance rated by a model as anything more than a ranking input: it is noisy and can be gamed.

## Measuring

LongMemEval (extraction, multi-session reasoning, temporal reasoning, knowledge updates, abstention)
plus seeded suites written here. LoCoMo numbers are not used for comparison: an audit reports 6.4% of
its answer key wrong and a judge that accepts most deliberately wrong answers; both that audit and
the vendor rebuttals are interested parties.

## Order of work

1. R22 and R24: small, and they build on scopes, provenance and the range index that exist. **Done** (round 14).
2. R23: versions and snapshots exist in the engine; valid time and supersede links are the addition.
3. R25, with its cross-tenant test first.
4. R26.
5. R27 last: largest gain, largest risk.
