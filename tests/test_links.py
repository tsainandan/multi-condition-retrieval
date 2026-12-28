"""Links between documents, and reranking that follows them."""

import numpy as np
import pytest

from mcr.links import nearest, random_links, rerank_with_links


@pytest.mark.parametrize("rows", [1, 2, 100])
def test_nearest_documents_come_first_and_never_include_itself(rows):
    # Angles of 0, 10, 30 and 90 degrees. Document 4 is an exact copy of document 0.
    angles = np.radians([0, 10, 30, 90, 0])
    vectors = np.stack([np.cos(angles), np.sin(angles)], axis=1).astype(np.float16)
    links = nearest(vectors, 2, rows_at_once=rows, device="cpu")
    assert links[0].tolist() == [4, 1]
    assert links[4].tolist() == [0, 1]
    assert links[2].tolist()[0] == 1
    assert links[3].tolist() == [2, 1]


def test_random_links_never_include_itself_and_repeat_with_the_same_seed():
    links = random_links(50, 16, seed=0)
    assert links.shape == (50, 16)
    assert (links != np.arange(50)[:, None]).all()
    assert links.min() >= 0 and links.max() < 50
    assert (links == random_links(50, 16, seed=0)).all()
    assert len(np.unique(links)) == 50


class Scorer:
    """Stands in for the reranker and remembers what it was asked."""

    def __init__(self, scores):
        self.scores = scores
        self.batches = []

    def __call__(self, docs):
        self.batches.append(list(docs))
        return [self.scores.get(doc, 0.0) for doc in docs]


# The first search found 0-5. Documents 10-13 are only reachable through links.
LINKS = np.zeros((14, 2), dtype=np.int32)
LINKS[0], LINKS[1], LINKS[10] = [10, 1], [11, 12], [13, 0]
LINKS[2:6] = [0, 1]
LINKS[11:] = [0, 1]


def test_batches_alternate_between_the_first_search_and_links_of_the_best():
    scorer = Scorer({0: 0.2, 1: 0.9, 10: 0.1, 11: 0.8, 12: 0.3, 13: 0.95, 2: 0.5})
    docs, scores = rerank_with_links([0, 1, 2, 3, 4, 5], LINKS, scorer, budget=7, batch=2)
    # Document 1 scored higher than 0, so its links (11, 12) come before 10.
    # The fourth batch takes 10; its own link, 13, is only seen after that.
    assert scorer.batches == [[0, 1], [11, 12], [2, 3], [10]]
    assert docs == [1, 11, 2, 12, 0, 10, 3]
    assert scores == [0.9, 0.8, 0.5, 0.3, 0.2, 0.1, 0.0]


def test_links_can_reach_two_steps_away():
    scorer = Scorer({0: 0.2, 1: 0.9, 10: 0.1, 11: 0.8, 12: 0.3, 13: 0.95, 2: 0.5})
    docs, _ = rerank_with_links([0, 1, 2, 3, 4, 5], LINKS, scorer, budget=10, batch=2)
    assert scorer.batches == [[0, 1], [11, 12], [2, 3], [10], [4, 5], [13]]
    assert docs[0] == 13


def test_never_scores_a_document_twice_or_goes_over_budget():
    rng = np.random.default_rng(0)
    links = random_links(60, 4, seed=1)
    values = {doc: float(rng.random()) for doc in range(60)}
    for budget in (1, 5, 17, 40):
        scorer = Scorer(values)
        docs, scores = rerank_with_links(list(range(45)), links, scorer, budget=budget, batch=4)
        asked = [doc for batch in scorer.batches for doc in batch]
        assert len(asked) == len(set(asked)) == len(docs) == budget
        assert sorted(asked) == sorted(docs)
        assert scores == sorted(scores, reverse=True)


def test_when_links_run_out_the_first_search_fills_the_budget():
    links = np.array([[1], [0], [3], [2]], dtype=np.int32)
    scorer = Scorer({})
    docs, _ = rerank_with_links([0, 1, 2, 3], links, scorer, budget=4, batch=2)
    assert scorer.batches == [[0, 1], [2, 3]]
    assert docs == [0, 1, 2, 3]


def test_when_the_first_search_runs_out_links_fill_the_budget():
    links = np.array([[1], [2], [3], [0]], dtype=np.int32)
    scorer = Scorer({})
    rerank_with_links([0], links, scorer, budget=3, batch=1)
    assert scorer.batches == [[0], [1], [2]]
