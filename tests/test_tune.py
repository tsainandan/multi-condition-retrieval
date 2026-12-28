"""Settings must be chosen without looking at the queries they are scored on."""

import numpy as np
import pytest

from mcr.tune import choose_in_rotation


def test_every_query_uses_the_setting_that_is_best_on_the_other_folds():
    # 4 queries in 2 folds. Setting 1 is good only for queries 0 and 1, setting 2 only for 2 and 3.
    table = np.array([[0.1, 0.1, 0.1, 0.1], [0.9, 0.9, 0.0, 0.0], [0.0, 0.0, 0.9, 0.9]])
    folds = np.array([0, 0, 1, 1])
    # Queries 0 and 1 are scored with what was best on queries 2 and 3, and the other way round.
    assert choose_in_rotation(table, folds).tolist() == [2, 2, 1, 1]


def test_a_querys_own_score_never_changes_its_setting():
    rng = np.random.default_rng(0)
    table, folds = rng.random((6, 40)), np.arange(40) % 5
    chosen = choose_in_rotation(table, folds)
    for query in range(40):
        changed = table.copy()
        changed[:, query] = rng.random(6) * 100
        assert choose_in_rotation(changed, folds)[query] == chosen[query]


def test_ties_go_to_the_first_setting():
    assert choose_in_rotation(np.ones((3, 4)), np.array([0, 1, 0, 1])).tolist() == [0, 0, 0, 0]


def test_one_fold_is_refused():
    with pytest.raises(ValueError, match="folds"):
        choose_in_rotation(np.ones((3, 4)), np.zeros(4, dtype=int))
