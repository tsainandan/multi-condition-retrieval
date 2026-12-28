"""Exact search: compare every query with every piece, with no shortcuts."""

import numpy as np
import torch


def best_piece_scores(queries, vectors, doc_of_piece, n_docs, block, device):
    """Score of each document for each query: its best-matching piece.

    `vectors` may be a file on disk larger than memory; it is read `block` pieces at a time.
    """
    queries = torch.from_numpy(np.asarray(queries, dtype=np.float32)).to(device)
    best = torch.full((len(queries), n_docs), -torch.inf, device=device)
    for start in range(0, len(vectors), block):
        pieces = torch.from_numpy(np.array(vectors[start : start + block])).to(device).float()
        docs = torch.from_numpy(np.array(doc_of_piece[start : start + block], dtype=np.int64)).to(device)
        best.scatter_reduce_(1, docs.expand(len(queries), -1), queries @ pieces.T, "amax")
    return best


def combine(condition_scores, how):
    """Turn one row of scores per condition into a single score per document."""
    if how == "average":
        return condition_scores.mean(dim=0)
    if how == "minimum":
        return condition_scores.amin(dim=0)
    raise ValueError(f"unknown way to combine conditions: {how}")


def top_k(scores, k):
    """Best k documents per row. Equal scores are ordered by document number."""
    values, ids = scores.topk(min(k, scores.shape[1]), dim=1)
    ids, order = ids.sort(dim=1)
    values, order = values.gather(1, order).sort(dim=1, descending=True, stable=True)
    return ids.gather(1, order), values
