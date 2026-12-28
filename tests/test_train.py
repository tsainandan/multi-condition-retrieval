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
