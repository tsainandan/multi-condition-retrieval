import numpy as np
import torch

from mcr.diagnose import in_every_list, link_quality, recoverable_by_depth, review_sample, worst_ranks

GOLD = {"a": {1, 2, -1}, "b": {5}}
RUN = {"a": [1, 7, 8, 2], "b": [6, 5]}


def test_misses_are_correct_documents_outside_the_cutoff():
    # At cutoff 3, "a" misses document 2. -1 isn't in the collection, so there is nothing to read.
    misses, _ = review_sample(GOLD, RUN, cutoff=3, wrong_cutoff=3, n=10, seed=0)
    assert misses == [("a", 2)]


def test_false_positives_are_wrong_documents_near_the_top():
    _, wrong = review_sample(GOLD, RUN, cutoff=3, wrong_cutoff=2, n=10, seed=0)
    assert sorted(wrong) == [("a", 7), ("b", 6)]


def test_the_sample_size_is_respected_and_repeatable():
    first = review_sample(GOLD, RUN, cutoff=3, wrong_cutoff=3, n=1, seed=0)
    assert [len(part) for part in first] == [1, 1]
    assert first == review_sample(GOLD, RUN, cutoff=3, wrong_cutoff=3, n=1, seed=0)


def test_worst_rank_is_the_rank_for_the_hardest_condition():
    # Document 2 is 1st for the first condition and 3rd for the second. Document 0 is 4th and 1st.
    scores = torch.tensor([[0.1, 0.5, 0.9, 0.3], [0.8, 0.7, 0.6, 0.2]])
    assert worst_ranks(scores, [2, 0]) == [3, 4]


def test_recoverable_by_depth_counts_missed_documents_every_condition_ranks_high_enough():
    # Four correct documents. The baseline already finds one, so only the other three can be recovered.
    ranks = {7: 5, 8: 900, 9: 2500, 10: 40000}
    assert recoverable_by_depth(ranks, found=[7], depths=(1000, 3000, 50000)) == [0.25, 0.5, 0.75]


def test_a_document_missing_from_the_collection_has_no_rank():
    # Negative numbers mark missing titles. Used as an index, -1 would mean the last document.
    assert worst_ranks(torch.tensor([[0.1, 0.9]]), [-1, 1]) == [float("inf"), 1]


def test_in_every_list_counts_documents_all_conditions_rank_high_enough():
    # Top 2 for the first condition: documents 2 and 1. For the second: 0 and 1. Only 1 is in both.
    scores = torch.tensor([[0.1, 0.5, 0.9, 0.3], [0.8, 0.7, 0.6, 0.2]])
    assert [in_every_list(scores, depth) for depth in (1, 2, 3, 4)] == [0, 1, 2, 4]


def test_link_quality_counts_correct_links_and_correct_documents_they_reach():
    # Correct: 0, 1, 2. Links of 0: 1 (correct), 5. Links of 1: 0 (correct), 2 (correct). Links of 2: 6, 7.
    links = np.array([[1, 5], [0, 2], [6, 7], [0, 1], [0, 1], [0, 1], [0, 1], [0, 1]])
    # 3 of the 6 links are correct, and all three documents are linked from another correct one.
    assert link_quality({0, 1, 2}, links) == (3 / 6, 1.0)
    # Without document 1, nothing links to 2 and 2 links to nothing correct.
    assert link_quality({0, 2}, links) == (0.0, 0.0)


def test_link_quality_ignores_titles_missing_from_the_collection():
    links = np.array([[1, 2], [0, 2], [0, 1]])
    # Document -1 has no links and can't be reached: 2 of 4 links are correct, 2 of 3 documents are reached.
    assert link_quality({0, 1, -1}, links) == (2 / 4, 2 / 3)
