"""Word-by-word matching (MaxSim), on numbers small enough to work out by hand."""

import numpy as np
import pytest
import torch

from mcr.words import search_words, weighted_scores

# Document 0 has word vectors 0-1, document 1 has 2, document 2 has 3-5.
DOC_OF_WORD = np.array([0, 0, 1, 2, 2, 2])
WORDS = np.array([[1, 0], [0, 0.5], [0.6, 0.8], [0, 1], [-1, 0], [0.5, 0]], dtype=np.float16)


def test_each_query_word_takes_its_best_match_and_the_matches_are_added():
    query = np.array([[1, 0], [0, 1]], dtype=np.float32)
    ids, scores = search_words([query], WORDS, DOC_OF_WORD, depth=3, block=100, device="cpu")
    # Document 0: 1 + 0.5. Document 1: 0.6 + 0.8. Document 2: 0.5 + 1.
    # Documents 0 and 2 tie, so the lower number comes first.
    assert ids.tolist() == [[0, 2, 1]]
    assert scores[0].tolist() == pytest.approx([1.5, 1.5, 1.4], abs=1e-3)


def test_queries_of_different_lengths_are_kept_apart():
    queries = [np.array([[0, 1]], dtype=np.float32), np.array([[-1, 0], [-1, 0], [0, 1]], dtype=np.float32)]
    ids, scores = search_words(queries, WORDS, DOC_OF_WORD, depth=1, block=100, device="cpu")
    # Query 1: document 2 matches -1 twice exactly, then 1 for the last word.
    assert ids.tolist() == [[2], [2]]
    assert scores[:, 0].tolist() == pytest.approx([1, 3])


@pytest.mark.parametrize("block", [1, 7, 40, 1000])
def test_search_matches_plain_loops_whatever_the_block_size(block):
    rng = np.random.default_rng(0)
    docs = np.repeat(np.arange(15), rng.integers(1, 12, size=15))
    words = rng.normal(size=(len(docs), 6)).astype(np.float16)
    queries = [rng.normal(size=(n, 6)).astype(np.float32) for n in (3, 1, 5)]
    ids, scores = search_words(queries, words, docs, depth=6, block=block, device="cpu")
    for i, query in enumerate(queries):
        expected = [
            sum(max(float(q @ w.astype(np.float32)) for w in words[docs == doc]) for q in query)
            for doc in range(15)
        ]
        best = sorted(range(15), key=lambda doc: -expected[doc])[:6]
        assert ids[i].tolist() == best
        assert scores[i].tolist() == pytest.approx([expected[doc] for doc in best], abs=1e-3)


def test_weighted_search_scores_every_mix_of_weights_at_once():
    # Query 0 has the words east and north, query 1 has north. Document 5 says east, 6 says both.
    words = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    weights = torch.tensor([[1.0, 1.0, 1.0], [2.0, 0.5, 0.0]])
    vectors = torch.tensor([[1.0, 0.0], [0.6, 0.8], [1.0, 0.0]])
    docs = np.array([5, 6, 6])
    for block in (1, 10):
        totals = weighted_scores(words, torch.tensor([0, 0, 1]), weights, 2, vectors, docs, 2, block)
        assert totals.shape == (2, 2, 2)  # mixes, queries, documents
        assert totals[0].numpy() == pytest.approx(np.array([[1, 1.8], [0, 0.8]]))
        assert totals[1].numpy() == pytest.approx(np.array([[2, 2.4], [0, 0]]))
