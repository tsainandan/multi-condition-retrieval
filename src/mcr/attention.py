"""Attention-style search: each part of a query weighs all the sentences of a document.

A setting is (temperature, whole_query, neighbours, document):
- temperature: how evenly attention spreads over the sentences. 0 looks only at the best one.
- whole_query: weight of the whole query's score. The conditions share the rest equally.
- neighbours, document: how much a sentence listens to the sentences beside it and to its whole
  document, compared with 1 for itself.
"""

import numpy as np
import torch


def attend(scores, docs, n_docs, temperature):
    """One score per document: the average of its sentence scores, weighted by softmax(score / temperature)."""
    best = scores.new_full((len(scores), n_docs), -torch.inf)
    best.scatter_reduce_(1, docs.expand(len(scores), -1), scores, "amax")
    if temperature == 0:
        return best
    weights = ((scores - best[:, docs]) / temperature).exp()
    total = torch.zeros_like(best).index_add_(1, docs, weights)
    return torch.zeros_like(best).index_add_(1, docs, weights * scores) / total


def neighbour_scores(scores, docs):
    """Average score of the sentences just before and after, in the same document."""
    linked = (docs[1:] == docs[:-1]).to(scores.dtype)
    total, count = torch.zeros_like(scores), torch.zeros_like(scores[0])
    total[:, 1:] += scores[:, :-1] * linked
    total[:, :-1] += scores[:, 1:] * linked
    count[1:] += linked
    count[:-1] += linked
    return torch.where(count > 0, total / count.clamp(min=1), scores)


def share(own, beside, whole, neighbours, document):
    """Mix a sentence's score with its neighbours' and its document's."""
    return (own + neighbours * beside + document * whole) / (1 + neighbours + document)


def shuffle_inside(doc_of_piece, seed):
    """Random order of the sentences inside each document, so neighbours become random ones."""
    return np.lexsort((np.random.default_rng(seed).random(len(doc_of_piece)), doc_of_piece))


def document_blocks(doc_of_piece, block):
    """Start and end of runs of about `block` sentences that never cut a document in two."""
    start = 0
    while start < len(doc_of_piece):
        end = min(start + block, len(doc_of_piece))
        if end < len(doc_of_piece):
            end = int(np.searchsorted(doc_of_piece, doc_of_piece[end], side="left"))
        if end <= start:  # a single document is longer than the block
            end = int(np.searchsorted(doc_of_piece, doc_of_piece[start], side="right"))
        yield start, end
        start = end


def merge_best(old, new, k):
    """Best k of two lists of (document numbers, scores). Equal scores are ordered by document number."""
    ids, values = torch.cat([old[0], new[0]], dim=1), torch.cat([old[1], new[1]], dim=1)
    values, place = values.topk(min(k, values.shape[1]), dim=1)
    ids, order = ids.gather(1, place).sort(dim=1)
    values, order = values.gather(1, order).sort(dim=1, descending=True, stable=True)
    return ids.gather(1, order), values


def search(
    queries, parts, vectors, doc_of_piece, document_vectors, settings, depth, block, device,
    order=None, document_link=None,
):  # fmt: skip
    """Best documents per query for every setting, comparing with every sentence.

    `parts` lists the rows of `queries` that belong to each query: the whole query, then its conditions.
    `order` and `document_link` replace the real links with others, to test whether links matter.
    """
    queries = torch.from_numpy(np.asarray(queries, dtype=np.float32)).to(device)
    whole_rows = torch.tensor([rows[0] for rows in parts], device=device)
    average = torch.zeros(len(parts), len(queries), device=device)
    for query, rows in enumerate(parts):
        average[query, rows[1:]] = 1 / len(rows[1:])
    documents = np.array(document_vectors)
    if document_link is not None:
        documents = documents[document_link]
    document_scores = queries @ torch.from_numpy(documents).to(device).float().T

    empty = (
        torch.empty(len(parts), 0, dtype=torch.int64, device=device),
        torch.empty(len(parts), 0, device=device),
    )
    best = {setting: empty for setting in settings}
    groups = {}  # settings that share the slow steps
    for setting in settings:
        temperature, _, neighbours, document = setting
        groups.setdefault((neighbours, document), {}).setdefault(temperature, []).append(setting)

    for start, end in document_blocks(doc_of_piece, block):
        pieces = np.array(vectors[start:end])
        if order is not None:
            pieces = pieces[order[start:end] - start]
        docs = torch.from_numpy(np.array(doc_of_piece[start:end], dtype=np.int64)).to(device)
        first, n_docs = docs[0].item(), (docs[-1] - docs[0]).item() + 1
        own = queries @ torch.from_numpy(pieces).to(device).float().T
        beside, whole = neighbour_scores(own, docs), document_scores[:, docs]
        docs -= first
        ids = torch.arange(first, first + n_docs, device=device).expand(len(parts), -1)
        for (neighbours, document), temperatures in groups.items():
            mixed = share(own, beside, whole, neighbours, document)
            for temperature, members in temperatures.items():
                scores = attend(mixed, docs, n_docs, temperature)
                for_whole, for_conditions = scores[whole_rows], average @ scores
                for setting in members:
                    combined = setting[1] * for_whole + (1 - setting[1]) * for_conditions
                    best[setting] = merge_best(best[setting], (ids, combined), depth)
    return best
