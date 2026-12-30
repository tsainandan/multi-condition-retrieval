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


def or_and_not_searches(singles, least, most):
    """OR and NOT searches from two searches with one condition that share a document, so they fit together.

    A NOT search needs enough documents that stay and enough that are left out.
    """
    using = {}
    for i, query in enumerate(singles):
        for title in set(query.gold):
            using.setdefault(title, []).append(i)
    ors, nots = [], []
    for a, b in sorted({pair for own in using.values() for pair in combinations(own, 2)}):
        first, second = singles[a], singles[b]
        either = tuple(sorted({*first.gold, *second.gold}))
        if len(either) <= most:
            text = f"{first.text} or {second.text}"
            ors.append(
                Query(f"{first.id}|{second.id}", text, text, (first.text, second.text), "OR", either, ())
            )
        for keep, drop in ((first, second), (second, first)):
            left = tuple(sorted(set(keep.gold) - set(drop.gold)))
            if min(len(left), len(set(keep.gold) & set(drop.gold))) >= least:
                text = f"{keep.text} that are not {drop.text}"
                parts = (keep.text, drop.text)
                nots.append(Query(f"{keep.id}-{drop.id}", text, text, parts, "NOT", left, ()))
    return ors, nots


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


def grouped_order(n_singles, groups, per_step, groups_per_step, steps, seed):
    """Which searches each training step uses, so that joined searches come with the ones they are made of.

    The first `n_singles` searches have one condition. Search `n_singles + k` joins the searches in `groups[k]`.
    Each step takes the next few groups and fills up with single searches. No search comes twice in a step.
    """
    if groups_per_step * (1 + max(map(len, groups))) > per_step:
        raise ValueError("the groups don't fit into a step")
    rng = np.random.default_rng(seed)

    def endless(n):
        while True:
            yield from rng.permutation(n).tolist()

    joined, single, order = endless(len(groups)), endless(n_singles), []
    for _ in range(steps):
        own = {}  # used as a set that keeps its order
        for _ in range(groups_per_step):
            k = next(joined)
            own |= dict.fromkeys([n_singles + k, *groups[k]])
        while len(own) < per_step:
            own[next(single)] = None
        order.append(list(own))
    return order


def mixed_order(sizes, per_kind, steps, seed):
    """Which searches each training step uses, with a set number of each kind.

    The searches are numbered kind after kind. Every one of a kind comes once before any comes again.
    """
    starts = np.cumsum([0, *sizes])
    kinds = [
        np.array(order_of_queries(size, each, steps, [seed, kind])) + starts[kind]
        for kind, (size, each) in enumerate(zip(sizes, per_kind))
        if each
    ]
    return np.concatenate(kinds, axis=1).tolist()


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
