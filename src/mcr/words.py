"""Word-by-word matching, as in ColBERT: every query word looks for its best match in a document."""

import numpy as np
import torch

from mcr.attention import attend, document_blocks, merge_best


def search_words(queries, vectors, doc_of_vector, depth, block, device):
    """Best documents for each query, comparing with every word of every document.

    `queries` holds one array of word vectors per query. A document's score is the sum, over the
    query's words, of the best match among the document's words (MaxSim).
    """
    words, query_of_word = query_words(queries, device)
    best = no_results(len(queries), device)
    for start, end in document_blocks(doc_of_vector, block):
        docs = torch.from_numpy(np.array(doc_of_vector[start:end], dtype=np.int64)).to(device)
        first, n_docs = docs[0].item(), (docs[-1] - docs[0]).item() + 1
        found = torch.from_numpy(np.array(vectors[start:end])).to(device)
        totals = _match(words, query_of_word, len(queries), found, docs - first, n_docs)
        ids = torch.arange(first, first + n_docs, device=device).expand(len(queries), -1)
        best = merge_best(best, (ids, totals), depth)
    return best


def query_words(queries, device):
    """All query words together, and the query each belongs to."""
    query_of_word = np.repeat(np.arange(len(queries)), [len(q) for q in queries])
    words = np.concatenate(queries).astype(np.float32)
    return torch.from_numpy(words).to(device), torch.from_numpy(query_of_word).to(device)


def no_results(n_queries, device):
    return (
        torch.empty(n_queries, 0, dtype=torch.int64, device=device),
        torch.empty(n_queries, 0, device=device),
    )


def _match(words, query_of_word, n_queries, vectors, docs, n_docs):
    matches = attend(words @ vectors.float().T, docs, n_docs, temperature=0)
    return matches.new_zeros(n_queries, n_docs).index_add_(0, query_of_word, matches)


def merge_groups(vectors, group, n_groups):
    """The average of each group, scaled back to length 1. A vector alone in its group stays as it is."""
    total = torch.zeros(n_groups, vectors.shape[1], device=vectors.device)
    total.index_add_(0, group, vectors.float())
    alone = torch.bincount(group, minlength=n_groups)[:, None] == 1
    # Rounded like the stored vectors, so that scores are those of a real index.
    return torch.where(alone, total, torch.nn.functional.normalize(total)).half()


def search_components(words, query_of_word, n_queries, vectors, component, doc_of_component, block):
    """Every query's score for every document of a block, after merging its vectors into components.

    The documents are numbered without gaps. Columns are in their order.
    """
    device = vectors.device
    group = torch.from_numpy(component.astype(np.int64)).to(device)
    merged = merge_groups(vectors, group, len(doc_of_component))
    first = int(doc_of_component[0])
    totals = []
    for start, end in document_blocks(doc_of_component, block):
        docs = torch.from_numpy(doc_of_component[start:end].astype(np.int64)).to(device)
        n_docs = (docs[-1] - docs[0]).item() + 1
        totals.append(_match(words, query_of_word, n_queries, merged[start:end], docs - docs[0], n_docs))
    totals = torch.cat(totals, dim=1)
    if totals.shape[1] != int(doc_of_component[-1]) - first + 1:
        raise ValueError("a document has no component")
    return totals


def weighted_scores(words, query_of_word, weights, n_queries, vectors, docs, n_docs, block):
    """Every query's score for every document of a block, for several ways to weigh the words.

    `weights` has one row per way and one column per word. Returns ways x queries x documents.
    """
    matches = []
    for start, end in document_blocks(docs, block):
        own = torch.from_numpy(docs[start:end].astype(np.int64)).to(vectors.device)
        size = (own[-1] - own[0]).item() + 1
        matches.append(attend(words @ vectors[start:end].float().T, own - own[0], size, temperature=0))
    matches = torch.cat(matches, dim=1)
    if matches.shape[1] != n_docs:
        raise ValueError("a document has no vectors")
    totals = matches.new_zeros(len(weights), n_queries, n_docs)
    for total, weight in zip(totals, weights):
        total.index_add_(0, query_of_word, matches * weight[:, None])
    return totals
