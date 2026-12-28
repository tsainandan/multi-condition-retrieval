"""Learning from the first results of one search, on small examples worked out by hand."""

import pytest
import torch

from mcr.learn import learn, next_to_read

RIGHT_AND_WRONG = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
NO_QUERY = torch.zeros(2)


def test_the_fit_matches_a_hand_worked_example():
    # Centred vectors (.5, -.5) and (-.5, .5); centred marks .5 and -.5. Solving by hand gives (.25, -.25).
    weights = learn(RIGHT_AND_WRONG, torch.tensor([1.0, 0.0]), NO_QUERY, start=0, strength=1)
    assert weights.tolist() == pytest.approx([0.25, -0.25])


def test_unread_documents_like_the_right_ones_score_higher():
    torch.manual_seed(0)
    read = torch.randn(150, 32)
    marks = (read[:, 0] > 0.5).float()  # what makes a document right is hidden in one number
    unread = torch.randn(1000, 32)
    scores = unread @ learn(read, marks, torch.zeros(32), start=0, strength=0.3)
    best = unread[scores.topk(50).indices, 0]
    assert (best > 0.5).float().mean() > 0.9  # by chance it would be about 0.3


def test_holding_back_hard_leaves_only_the_starting_query():
    query = torch.tensor([0.6, 0.8])
    weights = learn(RIGHT_AND_WRONG, torch.tensor([1.0, 0.0]), query, start=4, strength=1e9)
    assert weights.tolist() == pytest.approx([2.4, 3.2])


def test_marks_that_are_all_the_same_teach_nothing():
    weights = learn(RIGHT_AND_WRONG, torch.tensor([0.2, 0.2]), NO_QUERY, start=0, strength=1)
    assert weights.tolist() == pytest.approx([0, 0])


def test_the_second_look_skips_what_was_read():
    assert next_to_read([5, 1, 6, 7], [1, 2, 3], read=[1, 2], size=2, merge=False) == [5, 6]


def test_merging_mixes_the_learned_list_with_the_rest_of_the_first_search():
    # Document 3 is on both lists, so it comes first. 5 is first on one list, 4 second on the other.
    assert next_to_read([5, 3], [1, 2, 3, 4], read=[1, 2], size=3, merge=True) == [3, 5, 4]
