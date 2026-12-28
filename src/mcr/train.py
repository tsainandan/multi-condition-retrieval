"""Train a search model on QUEST without letting it see the conditions it is scored on."""

from itertools import combinations

import numpy as np
import torch

from mcr.data import Query


def _conditions(query):
    return {c.lower().strip() for c in query.conditions}


def shares_condition(queries, others):
    """For each query, whether one of its conditions also appears in the other queries."""
    seen = {condition for other in others for condition in _conditions(other)}
    return [not seen.isdisjoint(_conditions(query)) for query in queries]


def without_conditions(queries, names):
    """The queries that use none of these conditions."""
    names = {name.lower().strip() for name in names}
    return [query for query in queries if names.isdisjoint(_conditions(query))]


def and_searches(singles, least, most):
    """AND searches from two or three searches with one condition, where they share enough documents.

    Worded like QUEST's own, before its annotators reworded them.
    """
    using = {}
    for i, query in enumerate(singles):
        for title in set(query.gold):
            using.setdefault(title, []).append(i)
    made = []
    for size, wording in ((2, "{} that are also {}"), (3, "{} that are also both {} and {}")):
        shared = {}
        for title, own in using.items():
            for group in combinations(own, size):
                shared.setdefault(group, []).append(title)
        for group, titles in sorted(shared.items()):
            if least <= len(titles) <= most:
                parts = [singles[i] for i in group]
                text = wording.format(*(q.text for q in parts))
                id = "+".join(q.id for q in parts)
                conditions = tuple(q.text for q in parts)
                made.append(Query(id, text, text, conditions, f"AND-{size}", tuple(sorted(titles)), ()))
    return made


def split_by_condition(queries, parts, seed):
    """A part number for each query. Queries that share a condition always land in the same part."""
    conditions = [_conditions(q) for q in queries]
    using = {}
    for i, own in enumerate(conditions):
        for condition in own:
            using.setdefault(condition, []).append(i)
    group = [None] * len(queries)
    groups = []
    for i in range(len(queries)):
        if group[i] is None:
            group[i], members = len(groups), [i]
            for member in members:  # the list grows while linked queries are found
                for condition in conditions[member]:
                    for other in using[condition]:
                        if group[other] is None:
                            group[other] = len(groups)
                            members.append(other)
            groups.append(members)
    # Biggest groups first, each into the part that is furthest behind on its kind of query, then on size.
    np.random.default_rng(seed).shuffle(groups)
    is_and = np.array([q.type.startswith("AND") for q in queries])
    sizes = np.zeros((parts, 2), dtype=int)  # other queries, AND queries
    part_of = np.empty(len(queries), dtype=int)
    for members in sorted(groups, key=len, reverse=True):
        own = np.bincount(is_and[members].astype(int), minlength=2)
        part = min(range(parts), key=lambda p: (((sizes[p] + own) ** 2).sum() - (sizes[p] ** 2).sum(), p))
        sizes[part] += own
        part_of[members] = part
    return part_of


def order_of_queries(n, per_step, steps, seed):
    """Which queries each training step uses. Every query comes once before any comes again."""
    rng = np.random.default_rng(seed)
    passes = [rng.permutation(n) for _ in range(-(-per_step * steps // n))]
    return np.concatenate(passes)[: per_step * steps].reshape(steps, per_step).tolist()


def draw(gold, found, n_correct, n_wrong, rng):
    """Some correct documents of a query, and some wrong ones from its search results."""
    wrong = [doc for doc in found if doc not in gold]
    return tuple(
        rng.choice(docs, min(n, len(docs)), replace=False).tolist()
        for docs, n in ((sorted(gold), n_correct), (wrong, n_wrong))
    )


def contrastive_loss(scores, correct, temperature):
    """How far each correct document is from beating all wrong ones. Correct ones don't compete.

    `scores` and `correct` have one row per query and one column per document.
    """
    scores = scores / temperature
    wrong = scores.masked_fill(correct, -torch.inf).logsumexp(dim=1, keepdim=True)
    per_document = torch.logaddexp(scores, wrong) - scores
    return ((per_document * correct).sum(dim=1) / correct.sum(dim=1)).mean()
