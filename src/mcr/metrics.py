"""Recall and confidence intervals.

Recall follows QUEST's own analyze_retriever.py: found correct documents / all correct documents.
"""

import numpy as np


def recall_at_k(gold, ranked, k):
    """Share of the correct documents that appear in the first k results."""
    gold = set(gold)
    if not gold:
        raise ValueError("query has no correct documents")
    if len(set(ranked)) != len(ranked):
        raise ValueError("ranking has a repeated document")
    return len(gold.intersection(ranked[:k])) / len(gold)


def mrecall_at_k(gold, ranked, k):
    """1 if every correct document is in the first k results, else 0."""
    return float(recall_at_k(gold, ranked, k) == 1.0)


def bootstrap_ci(values, seed, resamples=10_000):
    """Mean and 95% confidence interval, from resampling queries with replacement."""
    values = np.asarray(values, dtype=np.float64)
    picks = np.random.default_rng(seed).integers(len(values), size=(resamples, len(values)))
    low, high = np.percentile(values[picks].mean(axis=1), [2.5, 97.5])
    return float(values.mean()), float(low), float(high)


def paired_diff_ci(a, b, seed, resamples=10_000):
    """Mean of a - b per query, with its 95% confidence interval."""
    if len(a) != len(b):
        raise ValueError("both methods must be scored on the same queries")
    return bootstrap_ci(np.asarray(a) - np.asarray(b), seed, resamples)


def ndcg_at_k(gold, ranked, k):
    """How well the first k results are ordered: 1 if they hold as many correct documents as they can.

    A correct document counts 1 / log2(rank + 1), so 1 at rank 1 and 0.5 at rank 3.
    """
    gold = set(gold)
    if not gold:
        raise ValueError("query has no correct documents")
    if len(set(ranked)) != len(ranked):
        raise ValueError("ranking has a repeated document")
    worth = 1 / np.log2(np.arange(2, k + 2))
    found = sum(worth[place] for place, doc in enumerate(ranked[:k]) if doc in gold)
    return float(found / worth[: len(gold)].sum())


def group_mean_ci(groups, seed, resamples=10_000):
    """Average of the groups' averages, so that every group counts once, and its 95% confidence interval.

    Queries are resampled within each group.
    """
    rng = np.random.default_rng(seed)
    averages = []
    for values in groups:
        values = np.asarray(values, dtype=np.float64)
        averages.append(values[rng.integers(len(values), size=(resamples, len(values)))].mean(axis=1))
    low, high = np.percentile(np.mean(averages, axis=0), [2.5, 97.5])
    return float(np.mean([np.mean(values) for values in groups])), float(low), float(high)
