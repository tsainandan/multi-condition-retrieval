"""Splitting must never lose words or produce empty pieces."""

import pytest

from mcr.split import chunks, sentences

MESSY = (
    'Plot\n\nDr. Smith (b. 1950) went to the U.S. in 1997! "Why?" she asked.\n'
    "It cost $3.50 ... and  then\tnothing. End"
)


@pytest.mark.parametrize("split", [chunks, sentences])
@pytest.mark.parametrize("text", [MESSY, "One", "word " * 250, "A b c. " * 40])
def test_no_words_are_lost_and_no_piece_is_empty(split, text):
    pieces = split(text)
    assert " ".join(pieces).split() == text.split()
    assert all(piece.strip() for piece in pieces)


@pytest.mark.parametrize("split", [chunks, sentences])
def test_blank_text_still_gives_one_piece_so_the_title_can_be_searched(split):
    assert split(" \n ") == [""]


def test_chunks_have_the_requested_number_of_words():
    pieces = chunks("word " * 250, size=100)
    assert [len(piece.split()) for piece in pieces] == [100, 100, 50]


def test_sentences_split_at_sentence_ends_and_line_breaks():
    text = "The film is set in Spain. It was released in 1997.\nCritics liked it a lot."
    assert sentences(text) == [
        "The film is set in Spain.",
        "It was released in 1997.",
        "Critics liked it a lot.",
    ]


def test_short_fragments_join_the_next_sentence():
    # "Dr." and the heading "Plot" are not sentences, so they stay with what follows.
    assert sentences("Plot\nDr. Smith moves to Spain. She writes a book.") == [
        "Plot Dr. Smith moves to Spain.",
        "She writes a book.",
    ]


def test_a_short_fragment_at_the_end_joins_the_previous_sentence():
    assert sentences("She writes a book. The end.") == ["She writes a book. The end."]
