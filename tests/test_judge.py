"""Letting a language model read the first results of a search (PLAN-18.md)."""

import json

import numpy as np
import pytest

from mcr.judge import Clock, OutOfTime, draw, new_order, whole


def test_the_question_holds_the_search_and_the_document():
    asked = whole("trees of Kenya that are not tall", "Khaya", "A tree.")
    assert "trees of Kenya that are not tall" in asked and "Khaya" in asked and "A tree." in asked


def test_the_new_order_is_the_average_of_both_places():
    # today: 10, 11, 12, 13, then 14 and 15, which aren't read. The model likes 13 best, then 11, 10, 12
    sure = {10: -3.0, 11: -2.0, 12: -4.0, 13: -0.1}
    # places today 0 1 2 3, by the model 2 1 3 0, sums: 10 -> 2, 11 -> 2, 12 -> 5, 13 -> 3
    assert new_order([10, 11, 12, 13, 14, 15], sure) == [10, 11, 13, 12, 14, 15]  # a tie keeps today's order
    assert new_order([10, 11, 12, 13, 14, 15], sure, alone=True) == [13, 11, 10, 12, 14, 15]


def test_only_the_first_results_move_when_fewer_are_read():
    sure = {10: -3.0, 11: -2.0, 12: -4.0, 13: -0.1}
    assert new_order([10, 11, 12, 13], sure, depth=2, alone=True) == [11, 10, 12, 13]


def test_equal_answers_keep_todays_order():
    assert new_order([5, 3, 4], {5: -1.0, 3: -1.0, 4: -1.0}, alone=True) == [5, 3, 4]


def test_every_result_that_should_be_read_needs_an_answer():
    with pytest.raises(KeyError):
        new_order([1, 2, 3], {1: 0.0, 2: 0.0}, depth=3)


def test_searches_are_drawn_from_the_unused_ones_with_the_deciding_type_first():
    types = (
        {f"a{i}": "AND" for i in range(10)}
        | {f"n{i}": "NOT" for i in range(5)}
        | {f"o{i}": "OR" for i in range(5)}
    )
    used = {f"a{i}" for i in range(4)}
    drawn = draw(types, {"AND": 6, "NOT": 2, "OR": 3}, used, np.random.default_rng(0))
    assert set(drawn[:6]) == {f"a{i}" for i in range(4, 10)}
    assert sorted(types[id] for id in drawn[6:]) == ["NOT"] * 2 + ["OR"] * 3
    assert len(set(drawn)) == 11
    with pytest.raises(ValueError):
        draw(types, {"AND": 7}, used, np.random.default_rng(0))


def test_the_clock_adds_up_all_runs_and_stops_before_the_limit(tmp_path):
    now = [0.0]
    path = tmp_path / "seconds.json"
    first = Clock(path, limit=100, now=lambda: now[0])
    now[0] = 30
    first.check(10)
    assert json.loads(path.read_text()) and first.spent() == 30
    first.add("tests", 20)
    second = Clock(path, limit=100, now=lambda: now[0])  # a new run knows what was used before
    assert second.spent() == 50
    now[0] = 65
    second.check(10)
    assert second.spent() == 85
    with pytest.raises(OutOfTime):
        second.check(20)  # 85 + 20 is too much, so the next step doesn't start
    assert Clock(path, limit=100, now=lambda: now[0]).spent() == 85  # what was used stays counted
