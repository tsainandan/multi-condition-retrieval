"""Learn from the first results of one search, then decide what to read next."""

import torch

from mcr.fuse import rrf


def learn(vectors, marks, query, start, strength):
    """Weights that predict each read document's mark from its vector (ridge regression).

    The fit starts from `start` x the query's own vector. A larger `strength` keeps it closer to that.
    """
    centred = vectors - vectors.mean(dim=0)
    left = marks - marks.mean() - start * (centred @ query)  # what the query alone doesn't explain
    system = centred @ centred.T + strength * torch.eye(len(marks), device=vectors.device)
    return start * query + centred.T @ torch.linalg.solve(system, left)


def next_to_read(learned, first_search, read, size, merge):
    """The best unread documents, from the learned list alone or merged with the rest of the first search."""
    read = set(read)
    lists = [[doc for doc in ranking if doc not in read] for ranking in (learned, first_search)]
    return (rrf(lists, size)[0] if merge else lists[0])[:size]
