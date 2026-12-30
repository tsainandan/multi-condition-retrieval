from types import SimpleNamespace

from mcr.metrics import recall_at_k
from mcr.report import (
    breaks_down,
    depth_to_build,
    facts_win,
    finds_more,
    first_page_stays,
    gain_is_real,
    holds_in_general,
    no_harm,
    query_scores,
    verdict,
)

QUERIES = [
    SimpleNamespace(id="a", type="AND-2"),
    SimpleNamespace(id="b", type="AND-3"),
    SimpleNamespace(id="c", type="OR"),
]
RUN = {"a": [1, 2, 3], "b": [9, 8, 7], "c": [1, 2, 3]}
GOLD = {"a": {1, 5}, "b": {9}, "c": {4}}


def scores(group, gold=GOLD, run=RUN):
    return query_scores(run, QUERIES, gold, group, lambda g, r: recall_at_k(g, r, 3))


def test_the_and_group_covers_two_and_three_conditions():
    assert scores("AND") == {"a": 0.5, "b": 1.0}


def test_a_single_type_can_be_scored_alone():
    assert scores("AND-3") == {"b": 1.0}
    assert scores("OR") == {"c": 0.0}


def test_queries_without_correct_documents_are_skipped():
    # Happens in the second score, when no match was rated as having complete evidence.
    assert scores("AND", gold=GOLD | {"b": set()}) == {"a": 0.5}


def test_queries_the_run_does_not_cover_are_skipped():
    assert scores("AND", run={"b": [9]}) == {"b": 1.0}


def test_all_covers_every_query_type():
    assert scores("ALL") == {"a": 0.5, "b": 1.0, "c": 0.0}


def test_a_gain_is_real_only_with_enough_on_and_queries_and_certainty_on_both():
    enough, small, unsure = (0.05, 0.01, 0.09), (0.02, 0.01, 0.03), (0.05, -0.01, 0.11)
    assert gain_is_real(enough, small, margin=0.03)
    assert not gain_is_real(small, enough, margin=0.03)  # certain, but too little on AND queries
    assert not gain_is_real(unsure, enough, margin=0.03)
    assert not gain_is_real(enough, unsure, margin=0.03)


def test_a_gain_of_exactly_the_margin_is_enough():
    assert gain_is_real((0.03, 0.01, 0.05), (0.03, 0.01, 0.05), margin=0.03)


def test_training_helps_or_hurts_only_when_the_whole_interval_says_so():
    # A gain is (average, low end, high end).
    assert verdict((0.02, 0.01, 0.03)) == "helps"
    assert verdict((-0.02, -0.03, -0.01)) == "hurts"
    assert verdict((0.02, -0.01, 0.05)) == "no difference shown"
    assert verdict((0.02, 0.0, 0.04)) == "no difference shown"


def test_a_search_breaks_down_only_when_it_surely_loses_more_than_the_limit():
    assert breaks_down((-0.30, -0.35, -0.25), 0.10)
    assert not breaks_down((-0.12, -0.16, -0.08), 0.10)  # the loss could be only 8 points
    assert not breaks_down((0.30, 0.25, 0.35), 0.10)


# The rules of PLAN-8.md, section 4. Every gain is (average, low end, high end).


def test_reading_deeper_must_gain_enough_and_for_certain():
    assert finds_more((0.02, 0.001, 0.04), margin=0.02)
    assert not finds_more((0.019, 0.001, 0.04), margin=0.02)  # too small
    assert not finds_more((0.05, 0.0, 0.1), margin=0.02)  # could be chance


def test_reading_deeper_must_hold_in_general():
    unclear, loss = (-0.01, -0.03, 0.01), (-0.02, -0.03, -0.01)
    assert holds_in_general((0.01, 0.001, 0.02), [unclear, unclear])
    assert not holds_in_general((0.01, 0.001, 0.02), [unclear, loss])
    assert not holds_in_general((0.01, -0.001, 0.02), [unclear])


def test_the_first_page_may_not_surely_lose_more_than_the_limit():
    assert first_page_stays([(-0.02, -0.03, -0.01), (0.0, -0.01, 0.01)], limit=0.01)
    assert not first_page_stays([(-0.02, -0.03, -0.011), (0.0, -0.01, 0.01)], limit=0.01)


def test_the_cheaper_depth_is_built_if_it_keeps_most_of_the_gain():
    assert depth_to_build({500: 0.024, 1000: 0.03}, share=0.8) == 500  # exactly 80%
    assert depth_to_build({500: 0.023, 1000: 0.03}, share=0.8) == 1000
    assert depth_to_build({500: 0.031, 1000: 0.03}, share=0.8) == 500


# The rules of PLAN-11.md, section 7.


def test_storing_facts_must_win_on_both_scores_and_in_every_repeat():
    good, small, chance = (0.12, 0.05, 0.2), (0.09, 0.05, 0.2), (0.12, -0.01, 0.2)
    always, once_behind = (
        {"not": [True] * 3, "quiet": [True] * 3},
        {"not": [True] * 3, "quiet": [True, False, True]},
    )
    assert facts_win({"not": good, "quiet": good}, always, 0.10)
    assert not facts_win({"not": good, "quiet": small}, always, 0.10)
    assert not facts_win({"not": chance, "quiet": good}, always, 0.10)
    assert not facts_win({"not": good, "quiet": good}, once_behind, 0.10)


def test_storing_facts_may_lose_three_points_elsewhere():
    assert no_harm({"and": (-0.03, -0.05, 0.0), "or": (0.1, 0.0, 0.2)}, 0.03)
    assert not no_harm({"and": (-0.031, -0.05, 0.0), "or": (0.1, 0.0, 0.2)}, 0.03)
