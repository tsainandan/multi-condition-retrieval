"""BM25 keyword search with the bm25s library's default settings."""

import bm25s


def bm25_search(texts, queries, k):
    """Best k documents and scores per query. Documents sharing no words with it are left out.

    `texts` may be a generator, so the whole collection never has to be in memory.
    """
    index = bm25s.BM25()
    index.index(bm25s.tokenize(texts, show_progress=False), show_progress=False)
    n_docs = index.scores["num_docs"]
    found, scores = index.retrieve(
        bm25s.tokenize(queries, show_progress=False), k=min(k, n_docs), show_progress=False
    )
    return [(docs[values > 0].tolist(), values[values > 0].tolist()) for docs, values in zip(found, scores)]
