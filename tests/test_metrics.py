"""Metric tests. Every expected number is worked out by hand in the comments."""

import numpy as np
import pytest

from mcr.metrics import (
    bootstrap_ci,
    group_mean_ci,
    guessed_recall,
    mrecall_at_k,
    ndcg_at_k,
    paired_diff_ci,
    recall_at_k,
)


def test_recall_is_one_when_every_correct_document_is_in_the_top_k():
    assert recall_at_k({1, 2}, [2, 1, 9], k=2) == 1.0


def test_recall_is_zero_on_a_total_miss():
    assert recall_at_k({1, 2}, [7, 8, 9], k=3) == 0.0


def test_recall_counts_only_the_top_k():
    # Correct: 1, 2, 3, 4. The top 3 are 1, 9, 2, so 2 of 4 are found. 3 is at rank 4.
    assert recall_at_k({1, 2, 3, 4}, [1, 9, 2, 3], k=3) == 0.5


def test_recall_handles_fewer_results_than_requested():
    # Only 2 results came back for k=100. One of the 4 correct documents is there.
    assert recall_at_k({1, 2, 3, 4}, [1, 9], k=100) == 0.25


def test_correct_document_missing_from_the_collection_still_counts_as_a_miss():
    # -5 stands for a title that is not in the collection. It stays in the denominator.
    assert recall_at_k({1, -5}, [1, 2, 3], k=3) == 0.5


def test_recall_rejects_a_ranking_with_a_repeated_document():
    # Duplicate titles must be merged earlier; repeats would waste places in the top k.
    with pytest.raises(ValueError, match="repeated"):
        recall_at_k({1}, [1, 1, 2], k=3)


def test_recall_rejects_a_query_without_correct_documents():
    with pytest.raises(ValueError, match="no correct documents"):
        recall_at_k(set(), [1, 2], k=2)


def test_mrecall_needs_every_correct_document():
    assert mrecall_at_k({1, 2}, [1, 2, 3], k=2) == 1.0
    assert mrecall_at_k({1, 2}, [1, 3, 2], k=2) == 0.0


def test_bootstrap_mean_is_the_plain_average():
    mean, low, high = bootstrap_ci([0.0, 0.5, 1.0, 0.5], seed=0)
    assert mean == 0.5
    assert low < 0.5 < high


def test_bootstrap_interval_has_no_width_when_all_queries_score_the_same():
    assert bootstrap_ci([0.25] * 10, seed=0) == (0.25, 0.25, 0.25)


def test_bootstrap_interval_matches_the_textbook_formula():
    # 400 queries, half score 0 and half 1: mean 0.5, standard error 0.5 / 20 = 0.025,
    # so the 95% interval is close to 0.5 +/- 1.96 * 0.025 = 0.451 to 0.549.
    _, low, high = bootstrap_ci([0.0, 1.0] * 200, seed=0)
    assert low == pytest.approx(0.451, abs=0.005)
    assert high == pytest.approx(0.549, abs=0.005)


def test_bootstrap_is_repeatable_with_the_same_seed():
    values = np.linspace(0, 1, 37)
    assert bootstrap_ci(values, seed=3) == bootstrap_ci(values, seed=3)


def test_identical_methods_differ_by_exactly_zero():
    scores = [0.1, 0.7, 0.3, 1.0]
    assert paired_diff_ci(scores, scores, seed=0) == (0.0, 0.0, 0.0)


def test_paired_difference_pairs_by_query():
    # A beats B by exactly 0.25 on every query, so the interval has no width,
    # even though the scores themselves vary a lot between queries.
    a = [0.25, 0.75, 1.0, 0.5]
    b = [0.0, 0.5, 0.75, 0.25]
    assert paired_diff_ci(a, b, seed=0) == (0.25, 0.25, 0.25)


def test_paired_difference_rejects_different_numbers_of_queries():
    with pytest.raises(ValueError):
        paired_diff_ci([0.1, 0.2], [0.1], seed=0)


def test_ndcg_rewards_correct_documents_near_the_top():
    # Correct: 1, 2, 3. Found at ranks 1 and 3: 1/log2(2) + 1/log2(4) = 1 + 0.5 = 1.5.
    # Best possible, ranks 1 to 3: 1 + 1/log2(3) + 0.5 = 2.1309. So 1.5 / 2.1309 = 0.7039.
    assert ndcg_at_k({1, 2, 3}, [1, 9, 2], k=10) == pytest.approx(0.7039, abs=1e-4)


def test_ndcg_is_one_when_the_top_k_is_full_of_correct_documents():
    # Three documents are correct, but only two fit in the top 2.
    assert ndcg_at_k({1, 2, 3}, [3, 1], k=2) == 1.0


def test_ndcg_ignores_what_comes_after_the_top_k():
    assert ndcg_at_k({1}, [7, 8, 1], k=2) == 0.0


def test_ndcg_rejects_a_ranking_with_a_repeated_document():
    with pytest.raises(ValueError, match="repeated"):
        ndcg_at_k({1}, [1, 1], k=10)


def test_the_mean_of_groups_counts_every_group_once():
    # Averages are 1 and 0, so 0.5. Over all five values it would be 0.8.
    average, low, high = group_mean_ci([[1, 1, 1, 1], [0]], seed=0)
    assert (average, low, high) == (0.5, 0.5, 0.5)


def test_the_interval_of_groups_resamples_inside_each_group():
    # The first group is always 0 or 1 on average 0.5; the second never changes.
    average, low, high = group_mean_ci([[0, 1] * 50, [1] * 100], seed=0)
    # Spread of the first average: 0.5 / sqrt(100) = 0.05. Halved by the second group: 0.025.
    assert average == 0.75
    assert low == pytest.approx(0.75 - 1.96 * 0.025, abs=0.01)
    assert high == pytest.approx(0.75 + 1.96 * 0.025, abs=0.01)


def test_recall_guessed_from_half_of_the_documents():
    # The sample stands for twice as many documents, so the first 4 of all are guessed as the first 2 wrong ones.
    # One wrong document is above 7: found. Three are above 9: not found.
    assert guessed_recall({7, 9}, [1, 7, 2, 3, 9], k=4, share=2) == 0.5


def test_a_correct_document_that_was_not_ranked_is_not_found_by_the_guess():
    assert guessed_recall({7, 8}, [7, 1], k=4, share=2) == 0.5
