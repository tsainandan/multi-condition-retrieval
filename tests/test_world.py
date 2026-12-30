"""The made-up world of PLAN-11.md, checked against small examples worked out by hand."""

import re

import numpy as np
import pytest

from mcr.world import (
    FACTS,
    HELD_OUT,
    Search,
    asked,
    fact,
    found_share,
    make_books,
    make_searches,
    near_miss,
    quiet_share,
    right_books,
    tokens,
    vocabulary,
)

SETTINGS = {"misleading": 5, "quiet": 0.5, "filler": 1}


@pytest.fixture(scope="module")
def books():
    return make_books(1500, 3, SETTINGS)


def table(*rows):
    """A table of true facts, from one list of names per book."""
    has = np.zeros((len(rows), len(FACTS)), bool)
    for row, names in enumerate(rows):
        has[row, [fact(name) for name in names]] = True
    return has


HAND = table(
    ["Peru", "crime", "woman"],
    ["Peru", "romance", "woman"],
    ["Peru", "crime", "man"],
    ["Kenya", "crime", "woman"],
)


def search(kind, wanted, unwanted=()):
    return Search("", kind, tuple(map(fact, wanted)), tuple(map(fact, unwanted)))


@pytest.mark.parametrize(
    ("example", "right"),
    [
        (search("ONE", ["Peru"]), [1, 1, 1, 0]),
        (search("AND", ["Peru", "woman"]), [1, 1, 0, 0]),
        (search("OR", ["Peru", "Kenya"]), [1, 1, 1, 1]),
        (search("OR", ["romance", "Kenya"]), [0, 1, 0, 1]),
        (search("NOT", ["Peru"], ["crime"]), [0, 1, 0, 0]),
        (search("NOT", ["crime", "woman"], ["Peru"]), [0, 0, 0, 1]),
    ],
)
def test_right_books_by_hand(example, right):
    assert right_books(example, HAND).tolist() == [bool(value) for value in right]


def test_near_misses_break_exactly_one_condition():
    assert near_miss(search("AND", ["Peru", "crime", "woman"]), HAND).tolist() == [False, True, True, True]
    assert near_miss(search("NOT", ["Peru", "woman"], ["crime"]), HAND).tolist() == [
        True,
        False,
        False,
        False,
    ]
    assert not near_miss(search("OR", ["Peru", "Kenya"]), HAND).any()


def test_found_share_by_hand():
    right = np.array([1, 0, 1, 0, 0], bool)
    assert found_share(np.array([0.9, 0.8, 0.7, 0.1, 0.0]), right) == 0.5  # the first 2 results hold 1 of 2
    assert found_share(np.array([0.9, 0.1, 0.7, 0.2, 0.0]), right) == 1.0


def test_quiet_share_by_hand():
    right = np.array([1, 1, 1, 0], bool)
    quiet = np.array([1, 0, 1, 1], bool)
    scores = np.array([0.9, 0.8, 0.1, 0.5])  # the first 3 results are books 0, 1 and 3
    assert quiet_share(scores, right, quiet) == 0.5
    assert np.isnan(quiet_share(scores, right, np.zeros(4, bool)))


def test_clues_belong_to_one_fact():
    small = {"a", "an", "the", "two"}
    seen = {}
    for number, (_, name, clues) in enumerate(FACTS):
        words = {word for text in (name, *clues) for word in tokens(text)} - small
        for word in words:
            assert seen.setdefault(word, number) == number, word


def test_every_book_has_six_facts(books):
    assert (books.has.sum(1) == 6).all()
    kinds = np.array([kind for kind, _, _ in FACTS])
    for kind, count in {"place": 1, "kind": 1, "period": 1, "author": 1, "theme": 2}.items():
        assert (books.has[:, kinds == kind].sum(1) == count).all()


def test_plain_facts_are_named_and_quiet_ones_hinted(books):
    for text, has, quiet in zip(books.texts[:300], books.has, books.quiet):
        words = " ".join(tokens(text))
        for number in np.flatnonzero(has):
            kind, name, clues = FACTS[number]
            if kind == "author":
                continue
            if quiet[number]:
                assert any(" ".join(tokens(clue)) in words for clue in clues)
            else:
                assert re.search(rf"\b{name.lower()}\b", words)


def test_quiet_facts_are_never_named(books):
    for text, quiet in zip(books.texts, books.quiet):
        words = " ".join(tokens(text))
        for number in np.flatnonzero(quiet):
            if FACTS[number][0] != "author":
                assert not re.search(rf"\b{FACTS[number][1].lower()}\b", words)


def test_misleading_facts_are_false(books):
    assert not (books.misleading & books.has).any()
    assert books.misleading.sum(1).max() <= SETTINGS["misleading"]
    assert books.misleading.sum(1).mean() > SETTINGS["misleading"] - 1


def test_about_half_is_quiet_and_held_out_facts_never_are(books):
    held = np.zeros(len(FACTS), bool)
    held[list(HELD_OUT)] = True
    assert not books.quiet[:, held].any()
    share = books.quiet[:, ~held].sum() / books.has[:, ~held].sum()
    assert 0.45 < share < 0.55
    assert 0.15 < len(HELD_OUT) / len(FACTS) < 0.25


def test_wrong_books_are_as_quiet_as_right_ones(books):
    """Being quiet must not give a book away."""
    for example in make_searches(books, {"AND": 60}, 1):
        assert right_books(example, books.has).sum() >= 3
    lengths = np.array([len(tokens(text)) for text in books.texts])
    assert abs(lengths[books.has[:, fact("woman")]].mean() - lengths[books.has[:, fact("man")]].mean()) < 2


def test_searches_follow_their_type(books):
    found = make_searches(books, {"ONE": 20, "AND": 60, "OR": 30, "NOT": 60}, 1)
    assert [example.type for example in found].count("NOT") == 60
    for example in found:
        right = right_books(example, books.has)
        assert 3 <= right.sum() <= 0.14 * len(right)
        assert not set(example.wanted + example.unwanted) & HELD_OUT
        assert len(example.unwanted) == (example.type == "NOT")
        assert set(tokens(example.text)) <= set(vocabulary())
        if example.type == "NOT":
            fits = books.has[:, list(example.wanted)].all(1)
            assert 0.25 <= books.has[fits, example.unwanted[0]].mean() <= 0.7


def test_searches_are_new_and_differ(books):
    first = make_searches(books, {"AND": 80, "NOT": 40}, 1)
    known = {example.key for example in first}
    assert len(known) == 120
    second = make_searches(books, {"AND": 80, "NOT": 40}, 2, avoid=known)
    assert not known & {example.key for example in second}


def test_unseen_searches_ask_for_a_held_out_fact(books):
    for example in make_searches(books, {"ONE": 5, "AND": 40}, 1, unseen=True):
        assert set(example.wanted) & HELD_OUT


def test_same_seed_same_world(books):
    again = make_books(1500, 3, SETTINGS)
    assert again.texts == books.texts and (again.has == books.has).all()
    assert make_books(50, 4, SETTINGS).texts != books.texts[:50]


def test_a_and_an(books):
    text = " ".join(books.texts)
    assert "an adventure novel" in text and not re.search(r"\ba [aeiou]", text)


def test_searches_may_come_back_but_never_the_kept_out_ones(books):
    kept = {example.key for example in make_searches(books, {"OR": 100, "NOT": 100}, 1)}
    more = make_searches(books, {"ONE": 200, "OR": 900, "NOT": 700, "AND": 50}, 2, kept, repeats=True)
    assert len(more) == 1850 and not kept & {example.key for example in more}
    pairs = [example.key for example in more if example.type == "AND"]
    assert len(set(pairs)) == 50


def test_twisted_sentences_use_the_same_words_for_true_and_false():
    from mcr.world import TWISTED_FALSE, TWISTED_TRUE

    for true, false in zip(TWISTED_TRUE, TWISTED_FALSE, strict=True):
        assert true != false and sorted(tokens(true)) == sorted(tokens(false))


def test_a_twisted_world(books):
    twisted = make_books(1500, 3, SETTINGS | {"twisted": 0.5})
    assert 0.4 < np.mean([text.count("unlike") + text.count("differs") for text in twisted.texts]) / 11 < 0.6
    assert (twisted.has.sum(1) == 6).all() and not (twisted.misleading & twisted.has).any()
    assert set(tokens(" ".join(twisted.texts))) <= set(vocabulary())
    test_plain_facts_are_named_and_quiet_ones_hinted(twisted)
    test_quiet_facts_are_never_named(twisted)


def test_a_world_without_twists_stays_as_it_was(books):
    assert make_books(1500, 3, SETTINGS | {"twisted": 0}).texts == books.texts


def test_searches_and_plain_texts_use_the_same_word_for_the_author(books):
    """A model from scratch can't know that "women" and "woman" belong together, and then never learns it."""
    assert asked(fact("woman")) == "written by a woman"
    plain = books.has[:, fact("woman")] & ~books.quiet[:, fact("woman")]
    assert all("woman" in tokens(text) for text, own in zip(books.texts, plain) if own)


def test_gender_is_never_unwanted(books):
    """ "Not written by a man" only means "written by a woman", so it wouldn't test "not"."""
    for example in make_searches(books, {"NOT": 100}, 3):
        assert FACTS[example.unwanted[0]][0] != "author"
