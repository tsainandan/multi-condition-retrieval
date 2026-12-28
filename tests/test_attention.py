"""Attention over the sentences of a document, on numbers small enough to work out by hand."""

import math

import numpy as np
import pytest
import torch

from mcr.attention import attend, document_blocks, merge_best, neighbour_scores, search, share, shuffle_inside

# 3 documents: document 0 has sentences 0-2, document 1 has sentence 3, document 2 has sentences 4-5.
DOCS = torch.tensor([0, 0, 0, 1, 2, 2])
SCORES = torch.tensor([[0.1, 0.4, 0.7, 0.5, 0.2, 0.2]])


def test_zero_temperature_looks_only_at_the_best_sentence():
    assert attend(SCORES, DOCS, 3, 0)[0].tolist() == pytest.approx([0.7, 0.5, 0.2])


def test_attention_is_an_average_weighted_by_score():
    # Temperature 0.3 makes neighbouring weights in document 0 differ by a factor e: 1, e, e^2.
    e = math.e
    expected = (0.1 + 0.4 * e + 0.7 * e**2) / (1 + e + e**2)
    assert attend(SCORES, DOCS, 3, 0.3)[0].tolist() == pytest.approx([expected, 0.5, 0.2])


def test_very_high_temperature_is_a_plain_average():
    assert attend(SCORES, DOCS, 3, 1e6)[0].tolist() == pytest.approx([0.4, 0.5, 0.2], abs=1e-5)


def test_very_low_temperature_stays_finite():
    assert attend(-SCORES, DOCS, 3, 1e-4)[0].tolist() == pytest.approx([-0.1, -0.5, -0.2])


def test_neighbours_are_the_sentences_beside_it_in_the_same_document():
    # Sentence 1 averages 0.1 and 0.7. A lone sentence has no neighbours, so it keeps its own score.
    assert neighbour_scores(SCORES, DOCS)[0].tolist() == pytest.approx([0.4, 0.4, 0.4, 0.5, 0.2, 0.2])
    uneven = torch.tensor([[0.0, 0.2, 0.8, 0.5, 0.1, 0.3]])
    assert neighbour_scores(uneven, DOCS)[0].tolist() == pytest.approx([0.2, 0.4, 0.2, 0.5, 0.3, 0.1])


def test_sharing_is_a_weighted_average_of_sentence_neighbours_and_document():
    own, beside, whole = (torch.tensor([[0.6]]), torch.tensor([[0.3]]), torch.tensor([[0.9]]))
    # (0.6 + 0.5 x 0.3 + 2 x 0.9) / (1 + 0.5 + 2)
    assert share(own, beside, whole, neighbours=0.5, document=2).item() == pytest.approx(2.55 / 3.5)
    assert share(own, beside, whole, neighbours=0, document=0).item() == pytest.approx(0.6)


@pytest.mark.parametrize(
    "block, expected", [(1, [(0, 3), (3, 4), (4, 6)]), (4, [(0, 4), (4, 6)]), (9, [(0, 6)])]
)
def test_blocks_never_cut_a_document(block, expected):
    assert list(document_blocks(DOCS.numpy(), block)) == expected


def test_shuffling_keeps_every_sentence_in_its_document():
    docs = np.repeat([0, 1, 2], [50, 1, 50])
    order = shuffle_inside(docs, seed=0)
    assert sorted(order) == list(range(101))
    assert (docs[order] == docs).all()
    assert (order != np.arange(101)).sum() > 80
    assert (order == shuffle_inside(docs, seed=0)).all()


def test_merging_keeps_the_best_and_orders_ties_by_document_number():
    old = (torch.tensor([[7, 2]]), torch.tensor([[0.9, 0.5]]))
    new = (torch.tensor([[1, 9, 4]]), torch.tensor([[0.5, 0.7, 0.1]]))
    ids, values = merge_best(old, new, 4)
    assert ids.tolist() == [[7, 9, 1, 2]]
    assert values[0].tolist() == pytest.approx([0.9, 0.7, 0.5, 0.5])


# --- the whole search -------------------------------------------------------------------------------

RNG = np.random.default_rng(0)
DOC_OF_PIECE = np.repeat(np.arange(12), RNG.integers(1, 9, size=12))
PIECES = RNG.normal(size=(len(DOC_OF_PIECE), 8)).astype(np.float16)
WHOLE = RNG.normal(size=(12, 8)).astype(np.float16)
QUERIES = RNG.normal(size=(5, 8)).astype(np.float32)
PARTS = [[0, 1, 2], [3, 4]]  # query 0 has two conditions, query 1 has one; the whole query comes first


def by_hand(parts, temperature, whole_query, neighbours, document, order=None, doc_link=None):
    """The same method written with plain loops."""
    pieces = PIECES if order is None else PIECES[order]
    doc_link = np.arange(12) if doc_link is None else doc_link
    result = []
    for doc in range(12):
        own = [i for i in range(len(pieces)) if DOC_OF_PIECE[i] == doc]
        part_scores = []
        for row in parts:
            s = [float(QUERIES[row] @ pieces[i].astype(np.float32)) for i in own]
            whole = float(QUERIES[row] @ WHOLE[doc_link[doc]].astype(np.float32))
            mixed = []
            for i in range(len(s)):
                beside = [s[j] for j in (i - 1, i + 1) if 0 <= j < len(s)] or [s[i]]
                total = s[i] + neighbours * sum(beside) / len(beside) + document * whole
                mixed.append(total / (1 + neighbours + document))
            if temperature == 0:
                part_scores.append(max(mixed))
            else:
                w = [math.exp((m - max(mixed)) / temperature) for m in mixed]
                part_scores.append(sum(a * b for a, b in zip(w, mixed)) / sum(w))
        rest = part_scores[1:]
        result.append(whole_query * part_scores[0] + (1 - whole_query) * sum(rest) / len(rest))
    return result


SETTINGS = [(0, 1, 0, 0), (0.5, 1, 0, 0), (0, 0.25, 0, 0), (0.5, 0.5, 0.5, 0), (0, 0, 0, 2), (2, 0.75, 1, 1)]


@pytest.mark.parametrize("block", [1, 10, 1000])
@pytest.mark.parametrize("random", [False, True])
def test_search_matches_plain_loops(block, random):
    order = shuffle_inside(DOC_OF_PIECE, seed=1) if random else None
    doc_link = RNG.permutation(12) if random else None
    found = search(
        QUERIES, PARTS, PIECES, DOC_OF_PIECE, WHOLE, SETTINGS, depth=5, block=block, device="cpu",
        order=order, document_link=doc_link,
    )  # fmt: skip
    assert list(found) == SETTINGS
    for setting, (ids, values) in found.items():
        for query, parts in enumerate(PARTS):
            expected = by_hand(parts, *setting, order=order, doc_link=doc_link)
            best = sorted(range(12), key=lambda doc: -expected[doc])[:5]
            assert ids[query].tolist() == best
            assert values[query].tolist() == pytest.approx([expected[doc] for doc in best], abs=1e-4)
