"""The stop-rule measure, and the sample for manual review."""

import random


def recoverable_recall(gold, baseline, per_condition):
    """Recall that would be gained by finding every recoverable miss.

    A correct document is a recoverable miss if the baseline's results leave it out,
    but every condition, searched alone, finds it.
    """
    missed = set(gold) - set(baseline)
    found_by_all = missed.intersection(*map(set, per_condition))
    return len(found_by_all) / len(set(gold))


def worst_ranks(scores, docs):
    """Each document's rank for the condition that ranks it lowest. `scores` has one row per condition."""
    return [
        int((scores > scores[:, [doc]]).sum(dim=1).max()) + 1 if doc >= 0 else float("inf") for doc in docs
    ]


def in_every_list(scores, depth):
    """How many documents are among the best `depth` for every condition."""
    counts = scores.new_zeros(scores.shape[1])
    for row in scores:
        counts[row.topk(depth).indices] += 1
    return int((counts == len(scores)).sum())


def recoverable_by_depth(ranks, found, depths):
    """Recoverable recall if a condition may look `depth` documents deep, for each depth."""
    missed = [rank for doc, rank in ranks.items() if doc not in found]
    return [sum(rank <= depth for rank in missed) / len(ranks) for depth in depths]


def review_sample(gold, run, cutoff, wrong_cutoff, n, seed):
    """Pick up to n apparent misses and n apparent false positives to check by hand.

    A miss is a correct document outside the first `cutoff` results. A false positive is a
    wrong document in the first `wrong_cutoff` results.
    """
    misses, wrong = [], []
    for query, ranked in run.items():
        misses += [(query, doc) for doc in sorted(gold[query]) if doc >= 0 and doc not in ranked[:cutoff]]
        wrong += [(query, doc) for doc in ranked[:wrong_cutoff] if doc not in gold[query]]
    rng = random.Random(seed)
    return tuple(rng.sample(found, min(n, len(found))) for found in (misses, wrong))


def link_quality(gold, links):
    """Share of the correct documents' links that are correct too, and share of them such a link reaches."""
    present = [doc for doc in gold if doc >= 0]
    linked = links[present].ravel().tolist() if present else []
    correct = [doc for doc in linked if doc in gold]
    return (len(correct) / len(linked) if linked else 0.0), len(set(correct)) / len(gold)
