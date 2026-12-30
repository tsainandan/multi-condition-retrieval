"""The ten tiny models of PLAN-11.md."""

import math

import numpy as np
import pytest
import torch

from mcr.tiny import (
    DESIGNS,
    LESSONS,
    Tiny,
    add_up,
    best_matches,
    conditions_fit,
    learn,
    read_scores,
    sample,
    single_facts,
    to_numbers,
    truth_table,
)
from mcr.world import FACTS, HELD_OUT, Books, Search, fact, make_books, make_searches, near_miss, right_books

SIZE = {
    "layers": 1,
    "width": 32,
    "heads": 2,
    "vectors": 16,
    "slots": 12,
    "conditions": 4,
    "dropout": 0.0,
    "reader_layers": 1,
}
TRAINING = {"steps": 60, "searches": 16, "books": 8, "near": 4, "rate": 0.003, "warmup": 5, "lessons": 16}


@pytest.fixture(scope="module")
def world():
    books = make_books(400, 5, {"misleading": 3, "quiet": 0.5, "filler": 1})
    return books, make_searches(books, {"ONE": 20, "AND": 60, "OR": 20, "NOT": 60}, 6, most=0.3)


def test_ten_designs():
    assert len(DESIGNS) == 10
    assert sum(d.stores == "facts" for d in DESIGNS.values()) == 4
    assert sum(d.stores == "words" for d in DESIGNS.values()) == 4


def test_add_up_by_hand():
    query = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [9.0, 9.0]]])  # the third word is padding
    stored = torch.tensor([[[1.0, 0.0], [0.6, 0.8], [5.0, 5.0]], [[0.0, 1.0], [0.0, 0.5], [0.0, 0.0]]])
    real = torch.tensor([[True, True, False], [True, True, True]])
    score = add_up(query, torch.tensor([[True, True, False]]), stored, real)
    # Book 1: best matches 1.0 and 0.8. Book 2: 0.0 and 1.0. Divided by the two real words.
    assert score.tolist() == [[pytest.approx(0.9), pytest.approx(0.5)]]


def test_best_matches_are_the_highest():
    torch.manual_seed(3)
    query, stored = torch.randn(2, 3, 8), torch.randn(5, 7, 8)
    real = torch.arange(7) < torch.tensor([7, 3, 5, 1, 6])[:, None]
    slow = torch.stack([torch.stack([(q @ s[r].T).amax(1) for s, r in zip(stored, real)], 1) for q in query])
    assert torch.allclose(best_matches(query, stored, real), slow, atol=1e-5)


def test_conditions_by_hand():
    """Two conditions: the first wanted, the second unwanted."""
    true = torch.tensor(
        [[[0.9, 0.2], [0.9, 0.9], [0.1, 0.2]]]
    )  # one search, three books, how true each condition is
    logit = torch.log(true / (1 - true)).transpose(1, 2)
    sure = torch.tensor([[30.0, -30.0]])
    score = conditions_fit(logit, sure, torch.tensor([[1.0, 1.0]]))
    expected = [math.log(0.9 * 0.8), math.log(0.9 * 0.1), math.log(0.1 * 0.8)]
    assert score[0].tolist() == pytest.approx(expected, abs=1e-4)
    # A condition that is switched off doesn't count.
    only_first = conditions_fit(logit, sure, torch.tensor([[1.0, 0.0]]))
    assert only_first[0].tolist() == pytest.approx([math.log(0.9), math.log(0.9), math.log(0.1)], abs=1e-4)


@pytest.mark.parametrize("name", DESIGNS)
def test_scores_dont_depend_on_the_batch(name, world):
    books, searches = world
    torch.manual_seed(0)
    model = Tiny(DESIGNS[name], SIZE).eval()
    texts, asked = to_numbers(books.texts[:12]), to_numbers([search.text for search in searches[:5]])
    together = read_scores(model, asked, texts, "cpu")
    assert together.shape == (5, 12)
    short = to_numbers([books.texts[3]])
    alone = read_scores(model, to_numbers([searches[2].text]), short, "cpu")
    assert alone[0, 0] == pytest.approx(together[2, 3], abs=1e-4)


def test_what_is_stored(world):
    texts = to_numbers(world[0].texts[:3])
    for name, design in DESIGNS.items():
        if design.stores == "reader":
            continue
        vectors, real = Tiny(design, SIZE).eval().store(texts)
        expected = {"facts": [12] * 3, "one": [1] * 3, "words": (texts > 0).sum(1).tolist()}[design.stores]
        assert real.sum(1).tolist() == expected, name
        assert vectors[real].norm(dim=1).tolist() == pytest.approx([1.0] * int(real.sum()), abs=1e-5)


def test_sampled_books(world):
    books, searches = world
    torch.manual_seed(1)
    table = truth_table(searches, "cpu")
    own = torch.arange(len(searches))
    picked, right = sample(table, own, torch.from_numpy(books.has).float(), 8, 4)
    assert picked.shape == (len(searches), 8)
    for number, search in enumerate(searches):
        truth, near = right_books(search, books.has), near_miss(search, books.has)
        assert truth[picked[number, 0]]
        assert not truth[picked[number, 1:]].any()
        assert near[picked[number, 1:]].sum() >= min(4, near.sum())
        assert (right[number].numpy() == truth).all()


def test_each_condition_is_broken_equally_often():
    """Few books have the unwanted fact and many miss a wanted one. Both must be shown as wrong equally often."""
    has = np.zeros((1003, len(FACTS)), np.float32)
    has[:3, fact("Peru")] = 1  # books 0 to 2 are set in Peru, and only book 2 is a crime novel
    has[2, fact("crime")] = 1
    search = Search("", "NOT", (fact("Peru"),), (fact("crime"),))
    torch.manual_seed(4)
    table, own = truth_table([search], "cpu"), torch.zeros(2000, dtype=torch.long)
    picked, _ = sample(table, own, torch.from_numpy(has), 3, 1)
    assert 0.45 < (picked[:, 1] == 2).float().mean() < 0.55
    assert set(picked[:, 0].tolist()) == {0, 1}
    picked, _ = sample(table, own, torch.from_numpy(has), 3, 1, balanced=False)
    assert (picked[:, 1] == 2).float().mean() < 0.02  # drawn from all near misses, it hardly ever appears


@pytest.mark.parametrize("name", DESIGNS)
def test_every_design_learns(name, world):
    """Repeating four searches on a few books must get easier, and every part of the model must take part."""
    few = Books(*(part[:60] for part in (world[0].texts, world[0].has, world[0].quiet, world[0].misleading)))
    searches = make_searches(few, {"AND": 2, "NOT": 2}, 6, least=1, most=0.5)
    model, losses = learn(DESIGNS[name], SIZE, TRAINING, few, searches, seed=1, device="cpu")
    assert np.mean(losses[-10:]) < 0.8 * np.mean(losses[:5])
    assert all(part.grad is not None and part.grad.abs().sum() > 0 for part in model.parameters())


@pytest.mark.parametrize("name", [name for name, design in DESIGNS.items() if design.conditions])
def test_conditions_start_undecided(name, world):
    """If a new model is sure about everything, it never learns: all vectors collapse into one direction."""
    torch.manual_seed(2)
    model = Tiny(DESIGNS[name], SIZE | {"width": 128, "vectors": 64}).eval()
    stored = model.store(to_numbers(world[0].texts[:50]))
    query = model.ask(to_numbers([search.text for search in world[1][:20]]))
    model.settle(query, *stored)
    assert 0.4 < torch.sigmoid(model.how_true(query, *stored)).mean() < 0.6


def test_the_reader_can_start_from_a_trained_model(world):
    torch.manual_seed(5)
    trained = Tiny(DESIGNS["words"], SIZE).state_dict()
    still = TRAINING | {"steps": 1, "rate": 0.0}
    model, _ = learn(DESIGNS["reader"], SIZE, still, *world, seed=1, device="cpu", start=trained)
    own = model.state_dict()
    assert all(
        torch.equal(own[name], trained[name]) for name in trained if name.startswith(("words.", "blocks."))
    )
    assert any(name.startswith("blocks.1.") for name in own)  # its new layer
    # What it brings along moves ten times slower than what is new.
    model, _ = learn(DESIGNS["reader"], SIZE, TRAINING | {"steps": 6}, *world, 1, "cpu", start=trained)
    old = (model.state_dict()["blocks.0.out.weight"] - trained["blocks.0.out.weight"]).abs().max()
    torch.manual_seed(1)
    new = Tiny(DESIGNS["reader"], SIZE).state_dict()["blocks.1.out.weight"]
    assert 0 < old < 0.3 * (model.state_dict()["blocks.1.out.weight"] - new).abs().max()


def test_lessons_never_name_held_out_facts():
    assert not set(LESSONS) & HELD_OUT


def test_same_seed_same_model(world):
    books, searches = world
    short = TRAINING | {"steps": 3}
    first, second = (learn(DESIGNS["facts"], SIZE, short, books, searches, 7, "cpu")[1] for _ in range(2))
    assert first == pytest.approx(second, rel=1e-3)


def test_how_well_single_facts_are_found():
    """Every fact is held by books 0 to 2. Searches for places find all three, those for periods one, others none."""
    has = np.zeros((9, len(FACTS)), bool)
    has[:3] = True
    scores = np.zeros((len(LESSONS), 9))
    for row, number in zip(scores, LESSONS, strict=True):
        row[{"place": [0, 1, 2], "period": [0, 7, 8]}.get(FACTS[number][0], [6, 7, 8])] = 1
    found = single_facts(scores, has)
    assert found == pytest.approx({"place": 1, "kind": 0, "period": 1 / 3, "author": 0, "theme": 0})


def test_facts_that_too_few_books_hold_are_left_out():
    has = np.zeros((9, len(FACTS)), bool)
    has[:3, fact("Peru")] = True
    has[0, fact("crime")] = True
    assert set(single_facts(np.zeros((len(LESSONS), 9)), has)) == {"place"}
