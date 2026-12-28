"""Reciprocal rank fusion (RRF): merge ranked lists using only the ranks."""

from collections import defaultdict


def rrf(rankings, depth, constant=60):
    """A document earns 1 / (constant + rank) from each list. Ties go to the lower number."""
    points = defaultdict(float)
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            points[doc] += 1 / (constant + rank)
    ids = sorted(points, key=lambda doc: (-points[doc], doc))[:depth]
    return ids, [points[doc] for doc in ids]
