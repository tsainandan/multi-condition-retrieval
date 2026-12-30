"""Splitting queries for training, drawing documents and the training score, all worked out by hand."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from mcr.data import Query
from mcr.train import (
    and_searches,
    contrastive_loss,
    draw,
    grouped_order,
    mixed_order,
    or_and_not_searches,
    order_of_queries,
    shares_condition,
    split_by_condition,
    without_conditions,
)


def queries(*conditions):
    return [SimpleNamespace(conditions=c, type="AND-2") for c in conditions]


def test_queries_that_share_a_condition_stay_in_the_same_part():
    # 0-1 share "a", 1-2 share "c": all three are linked. 3 and 4 are alone.
    parts = split_by_condition(queries(("a", "b"), ("a", "c"), ("c", "d"), ("e",), ("f",)), 2, seed=0)
    assert parts[0] == parts[1] == parts[2]
    assert parts[3] == parts[4] != parts[0]


def test_capitals_and_spaces_do_not_hide_a_shared_condition():
    parts = split_by_condition(queries(("Birds of Belgium",), ("birds of belgium ",), ("x",)), 2, seed=0)
    assert parts[0] == parts[1] != parts[2]


def test_queries_with_a_condition_seen_in_training_are_marked():
    learned = queries(("Birds of Belgium", "b"), ("c",))
    scored = queries(("birds of belgium ", "x"), ("x", "y"), ("y", "C"))
    assert shares_condition(scored, learned) == [True, False, True]


def test_parts_are_even_in_size_and_in_and_queries():
    rng = np.random.default_rng(0)
    many = [
        SimpleNamespace(conditions=(str(rng.integers(400)), str(1000 + i)), type=rng.choice(["AND-2", "OR"]))
        for i in range(300)
    ]
    parts = split_by_condition(many, 3, seed=0)
    ands = np.array([q.type == "AND-2" for q in many])
    assert np.bincount(parts).max() - np.bincount(parts).min() <= 6
    assert np.bincount(parts[ands]).max() - np.bincount(parts[ands]).min() <= 6
    assert (parts == split_by_condition(many, 3, seed=0)).all()


def test_wrong_documents_are_never_correct_ones():
    correct, wrong = draw({1, 2, 3}, [1, 5, 2, 6, 7], n_correct=2, n_wrong=3, rng=np.random.default_rng(0))
    assert len(correct) == 2 and set(correct) < {1, 2, 3}
    assert sorted(wrong) == [5, 6, 7]


def test_short_lists_are_used_completely():
    assert draw({4}, [4, 9], 2, 3, np.random.default_rng(0)) == ([4], [9])


def test_every_query_comes_once_before_any_comes_again():
    steps = order_of_queries(5, per_step=2, steps=5, seed=0)
    assert [len(s) for s in steps] == [2] * 5
    order = [q for step in steps for q in step]
    assert sorted(order[:5]) == sorted(order[5:]) == [0, 1, 2, 3, 4]
    assert order[:5] != order[5:]


def test_loss_with_one_correct_document():
    scores = torch.tensor([[2.0, 1.0, 0.0]])
    loss = contrastive_loss(scores, torch.tensor([[True, False, False]]), temperature=1)
    assert loss.item() == pytest.approx(math.log(1 + math.exp(-1) + math.exp(-2)))


def test_correct_documents_do_not_compete_with_each_other():
    scores = torch.tensor([[2.0, 1.0, 0.0]])
    loss = contrastive_loss(scores, torch.tensor([[True, True, False]]), temperature=1)
    # Each correct document is compared with the wrong one only.
    assert loss.item() == pytest.approx((math.log(1 + math.exp(-2)) + math.log(1 + math.exp(-1))) / 2)


def test_every_query_counts_the_same_and_temperature_divides_the_scores():
    scores = torch.tensor([[0.2, 0.1, 0.0], [0.0, 0.0, 0.3]])
    correct = torch.tensor([[True, True, False], [False, False, True]])
    first = (math.log(1 + math.exp(-2)) + math.log(1 + math.exp(-1))) / 2
    second = math.log(1 + 2 * math.exp(-3))
    assert contrastive_loss(scores, correct, temperature=0.1).item() == pytest.approx((first + second) / 2)


def one(id, name, *gold):
    return Query(id, name, name, (name,), "ONE", gold, ())


def test_lists_that_share_enough_documents_become_and_searches():
    a, b, c = one("1", "A", "p", "q", "r"), one("2", "B", "q", "r", "s"), one("3", "C", "r", "q", "z")
    alone = one("4", "D", "p", "z")  # shares only one document with any other list
    made = {q.id: q for q in and_searches([a, b, c, alone], least=2, most=20)}
    assert set(made) == {"1+2", "1+3", "2+3", "1+2+3"}
    assert made["1+2"].text == "A that are also B"
    assert made["1+2"].conditions == ("A", "B") and made["1+2"].type == "AND-2"
    assert made["1+2+3"].text == "A that are also both B and C"
    assert made["1+2+3"].type == "AND-3" and set(made["1+2+3"].gold) == {"q", "r"}


def test_and_searches_with_too_many_correct_documents_are_left_out():
    a, b = one("1", "A", "p", "q", "r"), one("2", "B", "p", "q", "r")
    assert and_searches([a, b], least=2, most=2) == []


def test_searches_with_a_known_condition_are_left_out_despite_capitals():
    extra = [one("1", "Birds of Belgium", "p"), one("2", "Films set in Oslo", "q")]
    assert [q.id for q in without_conditions(extra, {"birds of belgium "})] == ["2"]


def test_and_searches_are_trained_with_the_searches_they_are_made_of():
    """Searches 0 to 9 have one condition. Search 10 joins 1 and 2, search 11 joins 2, 3 and 4."""
    groups = [[1, 2], [2, 3, 4]]
    steps = grouped_order(10, groups, per_step=8, groups_per_step=2, steps=20, seed=0)
    assert len(steps) == 20
    for step in steps:
        assert len(step) == len(set(step)) == 8
        assert {10, 11, 1, 2, 3, 4} <= set(step)  # both groups fit into every step


def test_every_search_gets_its_turn():
    groups = [[i, i + 1] for i in range(20)]
    steps = grouped_order(100, groups, per_step=16, groups_per_step=2, steps=100, seed=1)
    times = np.bincount([i for step in steps for i in step], minlength=120)
    assert (times[100:] == 10).all()  # 200 places for 20 joined searches
    assert times[50:100].min() >= 9 and times[50:100].max() - times[50:100].min() <= 1  # those in no group
    for step in steps:
        for joined in (i for i in step if i >= 100):
            assert set(groups[joined - 100]) <= set(step)


def test_the_order_depends_only_on_the_seed():
    settings = {"per_step": 6, "groups_per_step": 1, "steps": 5}
    first, again, other = (grouped_order(30, [[0, 1], [4, 5]], **settings, seed=seed) for seed in (3, 3, 4))
    assert first == again != other


def test_groups_that_do_not_fit_are_an_error():
    with pytest.raises(ValueError):
        grouped_order(10, [[0, 1, 2]], per_step=3, groups_per_step=1, steps=1, seed=0)


def single(name, *titles):
    return Query(name, name, name, (name,), "ONE", titles, ())


def test_or_searches_join_two_lists_and_not_searches_take_one_from_the_other():
    singles = [single("a", "1", "2", "3", "4"), single("b", "3", "4", "5"), single("c", "8", "9")]
    ors, nots = or_and_not_searches(singles, least=2, most=20)
    # c shares no document with the others, so it isn't joined with them.
    assert [(q.text, q.gold, q.type) for q in ors] == [("a or b", ("1", "2", "3", "4", "5"), "OR")]
    # "b that are not a" would leave only document 5, and 2 are needed.
    assert [(q.text, q.gold, q.type) for q in nots] == [("a that are not b", ("1", "2"), "NOT")]
    assert nots[0].conditions == ("a", "b")


def test_not_searches_need_enough_documents_to_leave_out():
    singles = [single("a", "1", "2", "3", "4"), single("b", "4", "5")]
    assert or_and_not_searches(singles, least=2, most=20)[1] == []  # only document 4 would be left out


def test_or_searches_with_too_many_documents_are_left_out():
    singles = [single("a", "1", "2", "3"), single("b", "3", "4")]
    assert or_and_not_searches(singles, least=1, most=3)[0] == []


def test_a_mixed_step_takes_the_same_number_from_each_kind():
    order = mixed_order([5, 3], [2, 1], steps=4, seed=0)
    # Searches 0 to 4 are of the first kind, 5 to 7 of the second.
    assert all(sum(i < 5 for i in step) == 2 and sum(i >= 5 for i in step) == 1 for step in order)
    assert sorted(i for step in order[:3] for i in step if i >= 5) == [5, 6, 7]  # each once before any again
