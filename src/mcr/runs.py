"""Save and load ranked results: the best documents for each query."""

import numpy as np


def save_run(path, results, depth):
    """`results` maps a query id to (document numbers, scores), best first."""
    ids = np.full((len(results), depth), -1, dtype=np.int32)
    scores = np.full((len(results), depth), np.nan, dtype=np.float32)
    for row, (docs, values) in enumerate(results.values()):
        docs, values = docs[:depth], values[:depth]
        ids[row, : len(docs)] = docs
        scores[row, : len(values)] = values
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, queries=np.array(list(results)), ids=ids, scores=scores)


def load_run(path):
    """Map each query id to its ranked document numbers."""
    run = np.load(path)
    return {str(q): row[row >= 0].tolist() for q, row in zip(run["queries"], run["ids"])}


def load_scores(path):
    """Map each query id to {document number: score}."""
    run = np.load(path)
    return {
        str(q): dict(zip(ids[ids >= 0].tolist(), scores[ids >= 0].tolist()))
        for q, ids, scores in zip(run["queries"], run["ids"], run["scores"])
    }
