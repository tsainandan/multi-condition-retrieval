"""Exact search on made-up vectors where the right answer is known."""

import numpy as np
import pytest
import torch

from mcr.search import best_piece_scores, combine, top_k

# 5 documents, 7 pieces. Document 1 has pieces 1-2, document 3 has pieces 4-5.
DOC_OF_PIECE = np.array([0, 1, 1, 2, 3, 3, 4])
PIECES = np.array(
    [
        [1.0, 0.0],  # doc 0: only about condition A
        [0.9, 0.0],  # doc 1: one piece about A ...
        [0.0, 0.8],  #        ... and one about B
        [0.5, 0.5],  # doc 2: a little of both in one piece
        [0.0, 1.0],  # doc 3: only about B
        [0.1, 0.0],
        [0.0, 0.0],  # doc 4: about neither
    ],
    dtype=np.float16,
)
A_AND_B = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
EXPECTED = [[1.0, 0.9, 0.5, 0.1, 0.0], [0.0, 0.8, 0.5, 1.0, 0.0]]


def scores(block=100):
    return best_piece_scores(A_AND_B, PIECES, DOC_OF_PIECE, n_docs=5, block=block, device="cpu")


def test_a_document_scores_as_its_best_piece():
    np.testing.assert_allclose(scores().numpy(), EXPECTED, atol=1e-3)


@pytest.mark.parametrize("block", [1, 2, 3, 5])
def test_searching_in_blocks_gives_the_same_answer(block):
    # Block sizes 2, 3 and 5 each cut a document's pieces across two blocks.
    assert torch.equal(scores(block), scores())


def test_negative_scores_are_kept():
    result = best_piece_scores(-A_AND_B[:1], PIECES[:1], DOC_OF_PIECE[:1], n_docs=1, block=10, device="cpu")
    assert result.item() == -1.0


def test_average_combines_conditions():
    # (1.0+0.0)/2, (0.9+0.8)/2, 0.5, (0.1+1.0)/2, 0
    np.testing.assert_allclose(combine(scores(), "average").numpy(), [0.5, 0.85, 0.5, 0.55, 0.0], atol=1e-3)


def test_minimum_scores_a_document_by_its_worst_condition():
    np.testing.assert_allclose(combine(scores(), "minimum").numpy(), [0.0, 0.8, 0.5, 0.1, 0.0], atol=1e-3)


def test_top_k_sorts_by_score_then_document_number():
    ids, values = top_k(torch.tensor([[0.5, 0.9, 0.5, 0.1]]), k=3)
    assert ids.tolist() == [[1, 0, 2]]
    assert values[0].tolist() == pytest.approx([0.9, 0.5, 0.5])


def test_top_k_larger_than_the_collection_returns_everything():
    ids, _ = top_k(torch.tensor([[0.1, 0.2]]), k=10)
    assert ids.tolist() == [[1, 0]]
