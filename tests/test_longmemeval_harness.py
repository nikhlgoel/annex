"""The LongMemEval retrieval harness (T043): metric definitions, date handling and an end-to-end run
on a synthetic fixture in the benchmark's format. No dataset and no model are needed."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_PATH = Path(__file__).parent.parent / "benchmarks" / "experiments" / "longmemeval" / "lme.py"
_spec = importlib.util.spec_from_file_location("lme", _PATH)
lme = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lme)

FILLER = [
    "alpha",
    "beta",
    "gamma",
    "delta",
    "epsilon",
    "zeta",
    "eta",
    "theta",
    "iota",
    "kappa",
    "lambda",
    "mu",
]


# ------------------------------------------------------------------ metrics, by hand
def test_ndcg_and_recall_match_hand_computed_values():
    universe = ["a", "b", "c", "d"]
    any2, all2, nd2 = lme.score_ranking(["a", "b", "c", "d"], ["b", "d"], universe, 2)
    assert (any2, all2) == (1.0, 0.0)
    assert nd2 == pytest.approx(1.0 / 2.0)  # dcg 0 + 1/log2(2); ideal 1 + 1
    any4, all4, nd4 = lme.score_ranking(["a", "b", "c", "d"], ["b", "d"], universe, 4)
    assert (any4, all4) == (1.0, 1.0)
    assert nd4 == pytest.approx(1.5 / 2.0)  # dcg 1 + 1/log2(4); ideal 1 + 1


def test_no_correct_id_gives_zero_ndcg_and_the_benchmarks_recall_all_of_one():
    any_, all_, nd = lme.score_ranking(["a", "b"], [], ["a", "b"], 2)
    assert (any_, all_, nd) == (0.0, 1.0, 0.0)  # all([]) is True there as well


def test_session_cutoff_widens_until_k_distinct_sessions_are_covered():
    ranked = ["s1_0", "s1_1", "s1_2", "s2_0", "s3_0"]
    universe = ranked
    # k = 2 turns would see only s1; the rule widens to 4 units, which cover s1 and s2
    any2, _, _ = lme.score_sessions(ranked, ["s2"], universe, 2)
    assert any2 == 1.0
    # and it stops at the end of the ranking if k sessions are never reached
    any9, all9, _ = lme.score_sessions(ranked, ["s2", "s3"], universe, 9)
    assert (any9, all9) == (1.0, 1.0)


def test_session_ids_may_contain_underscores():
    assert lme.session_of("answer_4be1b6b4_2") == "answer_4be1b6b4"


# ------------------------------------------------------------------ dates and data
def test_dates_parse_and_unknown_shapes_are_refused():
    assert lme.parse_date("2023/05/20 (Sat) 02:21") == "2023-05-20T02:21:00Z"
    assert lme.parse_date("2023-05-20") == "2023-05-20T00:00:00Z"
    for bad in ("yesterday", "20/05/2023", "", None, 20230520):
        with pytest.raises(ValueError):
            lme.parse_date(bad)


def test_load_refuses_a_file_without_the_documented_fields(tmp_path):
    p = tmp_path / "d.json"
    p.write_text(json.dumps([{"question_id": "q"}]))
    with pytest.raises(ValueError, match="lacks"):
        lme.load_instances(p)
    p.write_text("[]")
    with pytest.raises(ValueError):
        lme.load_instances(p)


# ------------------------------------------------------------------ end to end
def _instance(i: int, *, decoy: bool = False, abstention: bool = False) -> dict:
    token = f"zebraquartz{i}"
    sessions, ids, dates = [], [], []
    for s in range(6):
        turns = []
        for t in range(3):
            words = [FILLER[(i + s * 3 + t + j) % len(FILLER)] for j in range(8)]
            turns.append(
                {"role": "user" if t % 2 == 0 else "assistant", "content": " ".join(words)}
            )
        sessions.append(turns)
        ids.append(f"s{i}x{s}")
        dates.append(f"2023/05/{10 + s:02d} (Mon) 09:00")
    sessions[2][0] = {
        "role": "user",
        "content": f"my favourite fruit is {token} and nothing else matters",
        "has_answer": True,
    }
    if decoy:
        # a session later the same day as the question (10:00): real evidence sits there in the
        # dataset (41 of 470 questions), so a day-level range must keep it
        sessions.append([{"role": "user", "content": "later that day we planned the trip"}])
        ids.append(f"s{i}sameday")
        dates.append("2023/05/20 (Sat) 18:00")
        # the same sentence as the evidence, in a session dated after the question's day
        sessions.append([{"role": "user", "content": sessions[2][0]["content"]}])
        ids.append(f"s{i}late")
        dates.append("2023/06/30 (Fri) 09:00")
    return {
        "question_id": f"q{i}" + ("_abs" if abstention else ""),
        "question_type": "single-session-user",
        "question": f"what is my favourite fruit {token}",
        "answer": token,
        "question_date": "2023/05/20 (Sat) 10:00",
        "haystack_session_ids": ids,
        "haystack_dates": dates,
        "haystack_sessions": sessions,
        "answer_session_ids": [f"s{i}x2"],
    }


def test_every_variant_finds_the_evidence_and_abstention_is_skipped():
    data = [_instance(i) for i in range(4)] + [_instance(9, abstention=True)]
    out = lme.evaluate(data, lme.HashEmbedder(), variants=lme.VARIANTS)
    assert out["questions"] == 4 and out["skipped_abstention"] == 1
    for variant, res in out["variants"].items():
        m = res["by_type"]["ALL"]
        assert m["turn_recall_any@1"] == 1.0, variant
        assert m["session_recall_any@1"] == 1.0, variant
        assert m["n"] == 4


def test_a_run_is_reproducible_bit_for_bit():
    data = [_instance(i) for i in range(3)]
    a = lme.evaluate(data, lme.HashEmbedder(), variants=("hybrid",))
    b = lme.evaluate(data, lme.HashEmbedder(), variants=("hybrid",))
    assert a["variants"]["hybrid"]["ranking_digest"] == b["variants"]["hybrid"]["ranking_digest"]


def test_the_day_range_excludes_later_days_and_keeps_the_questions_own_day(tmp_path):
    inst = _instance(1, decoy=True)
    emb = lme.HashEmbedder()
    plain = lme.rank_question(inst, emb, "hybrid", None, tmp_path / "a")
    ranged = lme.rank_question(inst, emb, "hybrid+until-question-day", None, tmp_path / "b")
    assert "s1late_0" in plain  # the decoy is a candidate without the range
    assert not any(u.startswith("s1late") for u in ranged)  # and is never one with it
    assert "s1sameday_0" in plain and "s1sameday_0" in ranged  # 18:00 is after 10:00, same day
    assert len(ranged) == len(plain) - 1
    assert "s1x2_0" in ranged[:1]


def _layout():
    # two sessions: a0..a5 and b0..b2
    order = {"a": [f"a_{i}" for i in range(6)], "b": [f"b_{i}" for i in range(3)]}
    position = {u: (s, i) for s, ids in order.items() for i, u in enumerate(ids)}
    return order, position


def test_expansion_returns_neighbours_forward_and_back_in_session_order_at_a_fixed_budget():
    order, position = _layout()
    ranked = ["a_3", "b_1", "a_0"]
    flat = lme.expand_ranking(ranked, order, position, 0, 0, 3)
    assert flat == ["a_3", "b_1", "a_0"]  # (0, 0) is the flat top-budget
    fwd = lme.expand_ranking(ranked, order, position, 2, 0, 5)
    assert fwd == ["a_3", "a_4", "a_5", "b_1", "b_2"]  # clipped at the session's end, then cut
    both = lme.expand_ranking(ranked, order, position, 1, 1, 6)
    assert both == ["a_2", "a_3", "a_4", "b_0", "b_1", "b_2"]
    assert all(
        len(lme.expand_ranking(ranked, order, position, f, b, n)) <= n
        for f in (0, 2)
        for b in (0, 1)
        for n in (1, 2, 7)
    )


def test_expansion_never_repeats_a_unit_and_never_crosses_a_session():
    order, position = _layout()
    got = lme.expand_ranking(["a_2", "a_5", "a_0"], order, position, 2, 1, 20)
    assert len(got) == len(set(got))
    # a_2 opens a_1..a_4; a_5 adds only itself (a_4 is already out); a_0 adds only itself
    assert got == ["a_1", "a_2", "a_3", "a_4", "a_5", "a_0"]
    assert all(u.startswith("a_") for u in got)


def test_expansion_wins_where_the_answer_sits_beside_the_match_and_not_where_it_does_not():
    # evidence is the two turns a_3 (the match) and a_4 (beside it); the ranking is lexical, so
    # a_4 ranks far down. At a budget of 2 the flat list misses a_4; the group does not.
    order, position = _layout()
    ranked = ["a_3", "b_0", "b_1", "b_2", "a_0", "a_1", "a_2", "a_4", "a_5"]
    universe = list(position)
    gold = ["a_3", "a_4"]
    flat = lme.expand_ranking(ranked, order, position, 0, 0, 2)
    grp = lme.expand_ranking(ranked, order, position, 1, 0, 2)
    assert lme.score_ranking(flat, gold, universe, 2)[1] == 0.0  # recall_all
    assert lme.score_ranking(grp, gold, universe, 2)[1] == 1.0
    # the answer is elsewhere: the group spends the same budget on the wrong neighbour
    far = lme.expand_ranking(["a_3", "b_1"], order, position, 1, 0, 2)
    assert far == ["a_3", "a_4"] and "b_1" not in far


def test_the_expansion_evaluation_runs_and_is_reproducible():
    data = [_instance(i) for i in range(3)]
    a = lme.evaluate_expansion(data, lme.HashEmbedder(), budgets=(2, 4), shapes=((0, 0), (1, 0)))
    b = lme.evaluate_expansion(data, lme.HashEmbedder(), budgets=(2, 4), shapes=((0, 0), (1, 0)))
    assert a == b
    assert {(r["forward"], r["backward"], r["budget"]) for r in a["results"]} == {
        (0, 0, 2),
        (0, 0, 4),
        (1, 0, 2),
        (1, 0, 4),
    }
    assert all(r["words"] > 0 for r in a["results"])


def test_end_of_day_is_the_first_second_of_the_next_day():
    assert lme.end_of_day("2023/05/20 (Sat) 10:00") == "2023-05-21T00:00:00Z"
    assert lme.end_of_day("2023/12/31 (Sun) 23:59") == "2024-01-01T00:00:00Z"
    assert lme.end_of_day("2024/02/28 (Wed) 01:00") == "2024-02-29T00:00:00Z"
