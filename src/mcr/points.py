"""Shared points: one point for each meaning, linked to every document that has it (PLAN-5.md, test N)."""

import numpy as np
import torch
from torch.nn.functional import normalize

from mcr.attention import attend, document_blocks, merge_best
from mcr.words import no_results, query_words


def find_points(vectors, n_points, rounds, seed, block):
    """K-means: move each point to the middle of the vectors nearest to it, for a few rounds."""
    start = torch.from_numpy(np.random.default_rng(seed).permutation(len(vectors))[:n_points])
    points = vectors[start.to(vectors.device)].float()
    for _ in range(rounds):
        nearest = nearest_point(vectors, points, block)
        total = torch.zeros_like(points).index_add_(0, nearest, vectors.float())
        used = torch.bincount(nearest, minlength=n_points) > 0
        points = torch.where(used[:, None], normalize(total), points)
    return points


def nearest_point(vectors, points, block):
    """The number of the most similar point for each vector."""
    # Full precision: this model's vectors are so alike that 16 bits would tie many points.
    return torch.cat([(part.float() @ points.T).argmax(1) for part in vectors.split(block)])


def link(point_of_vector, doc_of_vector, n_points):
    """The points of each document, without repeats: matching lists of points and documents."""
    pairs = np.unique(np.asarray(doc_of_vector, dtype=np.int64) * n_points + point_of_vector)
    return (pairs % n_points).astype(np.int32), (pairs // n_points).astype(np.int32)


def rarity(points, n_points, n_docs):
    """High for a point with few documents. `points` holds one entry per link."""
    return np.log((n_docs + 1) / (np.bincount(points, minlength=n_points) + 1))


def best_points(linked, rare, n):
    """The points that most of the given documents share and few others have, best first.

    `linked` lists the points of each document.
    """
    points, shared = np.unique(np.concatenate(linked), return_counts=True)
    return points[np.argsort(-shared * rare[points], kind="stable")[:n]]


def random_points(linked, n, seed):
    """As many points of the same documents, picked at random."""
    return np.random.default_rng(seed).permutation(np.unique(np.concatenate(linked)))[:n]


def meaning_at(points, vectors, point_of_vector):
    """For each point, the average of the given vectors that belong to it, scaled to length 1."""
    average = np.stack([vectors[point_of_vector == p].astype(np.float32).sum(0) for p in points])
    return average / np.linalg.norm(average, axis=1, keepdims=True)


def search_links(queries, points, point_of_link, doc_of_link, depth, block, device, words_at_once=4000):
    """Best documents for each query when a document is only a list of points."""
    points = points.to(device).float()
    link_point = torch.from_numpy(np.asarray(point_of_link)).to(device).long()
    link_doc = torch.from_numpy(np.asarray(doc_of_link)).to(device).long()
    blocks = list(document_blocks(doc_of_link, block))
    groups, size = [[]], 0
    for query in queries:
        if groups[-1] and size + len(query) > words_at_once:
            groups.append([])
            size = 0
        groups[-1].append(query)
        size += len(query)
    found = []
    for group in groups:
        words, query_of_word = query_words(group, device)
        similar = words @ points.T
        best = no_results(len(group), device)
        for start, end in blocks:
            docs = link_doc[start:end]
            first, n_docs = docs[0].item(), (docs[-1] - docs[0]).item() + 1
            matches = attend(similar[:, link_point[start:end]], docs - first, n_docs, temperature=0)
            totals = matches.new_zeros(len(group), n_docs).index_add_(0, query_of_word, matches)
            ids = torch.arange(first, first + n_docs, device=device).expand(len(group), -1)
            best = merge_best(best, (ids, totals), depth)
        found.append(best)
    return tuple(torch.cat(part) for part in zip(*found))
