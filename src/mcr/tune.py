"""Choose settings on some queries and score them on others."""

import numpy as np


def choose_in_rotation(table, folds):
    """For each query, the setting with the best mean score on the other folds.

    `table` has one row per setting and one column per query. Ties go to the first setting.
    """
    if len(set(folds)) < 2:
        raise ValueError("need at least two folds")
    chosen = np.empty(table.shape[1], dtype=np.int64)
    for fold in set(folds):
        chosen[folds == fold] = table[:, folds != fold].mean(axis=1).argmax()
    return chosen
