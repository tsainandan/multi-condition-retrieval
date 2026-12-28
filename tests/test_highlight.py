"""Tests for marking the words that match (PLAN-7.md), with made-up vectors."""

import numpy as np
import pytest

from mcr.highlight import best_matches, excerpt

AXIS = np.eye(3)


def test_each_meaningful_word_marks_its_best_match():
    query, text = "red cats that sleep", "A crimson kitten naps."
    query_vectors = [AXIS[0], AXIS[1], AXIS[0], AXIS[2]]  # red, cats, that, sleep
    query_places = [(0, 3), (4, 8), (9, 13), (14, 19)]
    vectors = [[0.1, 0.1, 0.1], AXIS[0], AXIS[1], AXIS[2]]  # A, crimson, kitten, naps
    places = [(0, 1), (2, 9), (10, 16), (17, 21)]
    marks = best_matches(query, query_vectors, query_places, text, vectors, places)
    assert {text[a:b]: word for (a, b), word in marks.items()} == {
        "crimson": "red",
        "kitten": "cats",
        "naps": "sleep",
    }


def test_a_part_of_a_word_marks_the_whole_word():
    marks = best_matches("cats", [AXIS[0]], [(0, 4)], "Some kittens", [AXIS[1], AXIS[0]], [(0, 4), (5, 8)])
    assert marks == {(5, 12): "cats"}


def test_the_markers_of_the_model_are_never_marked():
    # The first vector belongs to a marker, so it has no place in the text.
    marks = best_matches(
        "cats", [AXIS[0]], [(0, 4)], "Some dogs", [AXIS[0], AXIS[1], AXIS[2]], [(0, 0), (0, 4), (5, 9)]
    )
    assert (0, 0) not in marks and len(marks) == 1


def test_nothing_is_marked_without_meaningful_words_or_text():
    assert best_matches("that also", [AXIS[0]], [(0, 4)], "Some dogs", [AXIS[0]], [(0, 4)]) == {}
    assert best_matches("cats", [AXIS[0]], [(0, 4)], "", [], []) == {}


def test_a_short_text_is_shown_whole():
    assert excerpt("A big cat.", {(2, 5): "large"}) == [("A ", None), ("big", "large"), (" cat.", None)]


def test_the_excerpt_shows_the_part_with_the_most_marks():
    text = "start " + "filler " * 200 + "alpha beta gamma " + "filler " * 200
    a, b = text.index("alpha"), text.index("beta")
    pieces = excerpt(text, {(0, 5): "one", (a, a + 5): "two", (b, b + 4): "three"})
    assert [word for _, word in pieces if word] == ["two", "three"]
    shown = "".join(piece for piece, _ in pieces)
    assert shown.startswith("… filler") and shown.endswith("filler …") and len(shown) < 330


def test_no_text_of_the_excerpt_is_changed():
    text = "One two three. " * 100
    pieces = excerpt(text, {(4, 7): "x"})
    assert "".join(piece for piece, _ in pieces).removesuffix(" …") in text


@pytest.mark.parametrize("little", ["the", "She", "were"])
def test_little_words_of_the_text_are_never_marked(little):
    # The little word looks most like the search, but says nothing about where the condition was found.
    n, vectors = len(little), [AXIS[0], AXIS[0] * 0.9]
    marks = best_matches("cats", [AXIS[0]], [(0, 4)], f"{little} kitten", vectors, [(0, n), (n, n + 7)])
    assert marks == {(n + 1, n + 7): "cats"}


def test_words_joined_without_a_space_are_two_words():
    text = "study.The cell held 3.5 mL"
    places = [(0, 5), (5, 6), (6, 9), (9, 14), (14, 19), (19, 23), (23, 26)]
    vectors = [AXIS[0], AXIS[1], AXIS[1], AXIS[1], AXIS[1], AXIS[2], AXIS[1]]
    marks = best_matches("research 3.5", [AXIS[0], AXIS[2]], [(0, 8), (9, 12)], text, vectors, places)
    assert marks == {(0, 5): "research", (20, 23): "3.5"}


def test_white_space_around_the_excerpt_is_left_out():
    assert excerpt("\n  A big cat. \n", {(5, 8): "large"}) == [
        ("A ", None),
        ("big", "large"),
        (" cat.", None),
    ]
