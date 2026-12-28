"""Group a document's word vectors into a few components (PLAN-4.md, test K).

A grouping is one group number per vector. No torch here, so that worker processes stay small.
"""

from itertools import pairwise

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

WAYS = ("meaning", "order", "random", "length")


def by_meaning(vectors, sizes):
    """One grouping per size, by Ward's method: keep joining the two groups that this blurs least."""
    n = len(vectors)
    if n == 1:
        return [np.zeros(1, dtype=np.int32) for _ in sizes]
    tree = linkage(vectors, "ward")
    step = np.arange(n - 1, dtype=np.float64)  # the tree lists its merges in order
    # Keeping the first n - size merges leaves exactly `size` groups, also when distances tie.
    return [fcluster(tree, n - min(size, n) - 0.5, "monocrit", monocrit=step) - 1 for size in sizes]


def by_order(n, size):
    """Equal stretches of neighbouring words."""
    return np.arange(n) * min(size, n) // n


def by_chance(n, sizes, seed):
    """Groups as large as in `by_order`, with random members."""
    place = np.random.default_rng(seed).permutation(n)
    return [by_order(n, size)[place] for size in sizes]


def size_for_length(n, size, average):
    """Components for a document of n vectors, when one of average length gets `size`."""
    return max(1, min(n, round(size * n / average)))


def group_documents(vectors, starts, first, sizes, average, seed):
    """Group each document in every way and size.

    Document `first + i` has the vectors from starts[i] to starts[i + 1]. For each (way, size), returns the
    component of each vector, numbered through the whole block, and the document of each component.
    """
    parts = {(way, size): [] for way in WAYS for size in sizes}
    for i, (start, end) in enumerate(pairwise(starts)):
        n = end - start
        by_length = [size_for_length(n, size, average) for size in sizes]
        meaning = by_meaning(vectors[start:end], [*sizes, *by_length])
        found = {
            "meaning": meaning[: len(sizes)],
            "order": [by_order(n, size) for size in sizes],
            "random": by_chance(n, sizes, [seed, first + i]),
            "length": meaning[len(sizes) :],
        }
        for way in WAYS:
            for size, groups in zip(sizes, found[way]):
                parts[way, size].append(groups)
    return {key: _number_through(groups, first) for key, groups in parts.items()}


def _number_through(groups, first):
    counts = [int(g.max()) + 1 for g in groups]
    before = np.concatenate([[0], np.cumsum(counts)[:-1]])
    component = np.concatenate([g + b for g, b in zip(groups, before)]).astype(np.int32)
    return component, np.repeat(np.arange(first, first + len(groups), dtype=np.int32), counts)


def smallest_enough(differences, sizes, margin):
    """The smallest size that loses less than the margin for certain. Sizes are tried in order until one fails.

    `differences` maps a size to (average, low, high) of its recall minus that of no merging.
    """
    enough = None
    for size in sizes:
        if differences[size][1] <= -margin:
            break
        enough = size
    return enough


def group_block(folder, start, starts, first, sizes, average, seed):
    """`group_documents` for a worker process, which reads its own vectors from the stored index."""
    vectors = np.load(f"{folder}/vectors.npy", mmap_mode="r")[start : start + starts[-1]]
    return group_documents(np.asarray(vectors, dtype=np.float32), starts, first, sizes, average, seed)
