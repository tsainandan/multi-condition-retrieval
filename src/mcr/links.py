"""Links between documents, and reranking that follows them.

The reranking is graph-based adaptive reranking (GAR), https://arxiv.org/abs/2208.08942.
"""

import numpy as np
import torch

from mcr.rerank import best_first


def nearest(vectors, k, rows_at_once, device):
    """The k most similar other documents of each document, most similar first."""
    vectors = torch.from_numpy(np.array(vectors)).to(device).float()
    links = np.empty((len(vectors), k), dtype=np.int32)
    for start in range(0, len(vectors), rows_at_once):
        scores = vectors[start : start + rows_at_once] @ vectors.T
        rows = torch.arange(len(scores), device=device)
        scores[rows, start + rows] = -torch.inf  # a document is not its own neighbour
        links[start : start + len(scores)] = scores.topk(k, dim=1).indices.cpu().numpy()
    return links


def random_links(n_docs, k, seed):
    """k random other documents for each document."""
    steps = np.random.default_rng(seed).integers(1, n_docs, size=(n_docs, k))
    return ((np.arange(n_docs)[:, None] + steps) % n_docs).astype(np.int32)


def rerank_with_links(first_search, links, score, budget, batch):
    """Score `budget` documents, taking turns between the first search and links of the best so far.

    `score(documents)` returns one score per document. Returns (documents, scores), best first.
    """
    found = {}
    waiting = {}  # linked documents not scored yet, with the best score of a document linking to them
    use_links = False
    while len(found) < budget:
        size = min(batch, budget - len(found))
        from_search = [doc for doc in first_search if doc not in found][:size]
        from_links = sorted(waiting, key=lambda doc: -waiting[doc])[:size]
        docs = (from_links or from_search) if use_links else (from_search or from_links)
        if not docs:
            break
        found |= zip(docs, score(docs))
        for doc in docs:
            waiting.pop(doc, None)
        for doc in docs:
            for linked in links[doc].tolist():
                if linked not in found:
                    waiting[linked] = max(found[doc], waiting.get(linked, -np.inf))
        use_links = not use_links
    return best_first(list(found), list(found.values()))
