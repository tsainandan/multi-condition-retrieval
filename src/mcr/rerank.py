"""Re-score each query's candidates, saving after every query so a stopped run can continue."""

import json

import numpy as np


def rerank_all(candidates, score, path):
    """`score(query id, documents)` returns one score per document. Ties keep the given order."""

    def work(query):
        return best_first(candidates[query], score(query, candidates[query]))

    return each_query(candidates, work, path)


def only_new(score, known):
    """Wrap `score` to reuse the scores in `known`, which maps a query to {document: score}."""

    def score_new(query, docs):
        saved = known.get(query, {})
        new = [doc for doc in docs if doc not in saved]
        values = saved | dict(zip(new, score(query, new) if new else []))
        return [values[doc] for doc in docs]

    return score_new


def best_first(docs, scores):
    """Sort documents by score. Ties keep the given order."""
    ranked = sorted(zip(scores, docs), key=lambda pair: -pair[0])
    return [doc for _, doc in ranked], [float(value) for value, _ in ranked]


def mix(first, second, weight):
    """Combine two scores of the same documents. `weight` is the share of the second.

    Each is first put on the same scale: average 0 and spread 1 within the list.
    """
    return ((1 - weight) * _same_scale(first) + weight * _same_scale(second)).tolist()


def reread(docs, first, read, depth, weight):
    """The list after a reranker has read its first `depth` documents. The others stay behind them."""
    mixed = mix(first[:depth], read[:depth], weight)
    return best_first(docs[:depth], mixed)[0] + docs[depth:]


def _same_scale(scores):
    scores = np.asarray(scores, dtype=np.float64)
    spread = scores.std()
    return (scores - scores.mean()) / spread if spread > 0 else np.zeros(len(scores))


def each_query(queries, work, path):
    """Do `work(query id)`, which returns (documents, scores), once per query and save each result."""
    results = {}
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                break  # the run was stopped while writing this line
            results[row["query"]] = (row["docs"], row["scores"])
        path.write_text("".join(_line(query, *result) for query, result in results.items()))
    with open(path, "a") as file:
        for query in queries:
            if query in results:
                continue
            results[query] = work(query)
            file.write(_line(query, *results[query]))
            file.flush()
    return results


def _line(query, docs, scores):
    return json.dumps({"query": query, "docs": docs, "scores": scores}) + "\n"
