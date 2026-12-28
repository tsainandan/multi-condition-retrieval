"""Reciprocal rank fusion tests, worked out by hand."""

from mcr.fuse import rrf


def test_document_found_by_both_lists_beats_one_found_by_a_single_list():
    # Doc 2: 1/62 + 1/61 = 0.0325. Doc 1: 1/61 = 0.0164. Doc 3: 1/62 = 0.0161.
    ids, scores = rrf([[1, 2], [2, 3]], depth=10)
    assert ids == [2, 1, 3]
    assert abs(scores[0] - (1 / 62 + 1 / 61)) < 1e-12


def test_ties_are_broken_by_document_number():
    # Each document is first in one list, so both score 1/61.
    ids, _ = rrf([[9], [4]], depth=10)
    assert ids == [4, 9]


def test_result_is_cut_to_the_requested_depth():
    ids, scores = rrf([[1, 2, 3]], depth=2)
    assert ids == [1, 2]
    assert len(scores) == 2
