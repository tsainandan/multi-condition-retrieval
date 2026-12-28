"""Merging a document's word vectors into components, on documents small enough to work out by hand."""

import numpy as np
import pytest
import torch

from mcr.components import by_chance, by_meaning, by_order, group_documents, size_for_length, smallest_enough
from mcr.words import merge_groups, query_words, search_components, search_words

# Vectors 0 and 2 point right, vectors 1 and 3 point up.
FOUR = np.array([[1, 0], [0, 1], [0.995, 0.0999], [0.0999, 0.995]], dtype=np.float32)


def same_groups(groups):
    """The members of each group, whatever the groups are called."""
    return sorted(np.flatnonzero(groups == g).tolist() for g in set(groups.tolist()))


def test_vectors_that_are_close_in_meaning_are_merged_first():
    one, two, three, all_four = by_meaning(FOUR, [1, 2, 3, 4])
    assert same_groups(one) == [[0, 1, 2, 3]]
    assert same_groups(two) == [[0, 2], [1, 3]]
    assert len(same_groups(three)) == 3
    assert same_groups(all_four) == [[0], [1], [2], [3]]


def test_a_document_with_fewer_vectors_than_the_size_keeps_them_all():
    assert same_groups(by_meaning(FOUR, [9])[0]) == [[0], [1], [2], [3]]
    assert same_groups(by_meaning(FOUR[:1], [2])[0]) == [[0]]


def test_equal_vectors_still_give_the_exact_number_of_groups():
    groups = by_meaning(np.ones((6, 2), dtype=np.float32), [1, 3, 5])
    assert [len(set(g.tolist())) for g in groups] == [1, 3, 5]


def test_order_cuts_the_text_into_equal_stretches():
    assert by_order(6, 3).tolist() == [0, 0, 1, 1, 2, 2]
    assert by_order(5, 2).tolist() == [0, 0, 0, 1, 1]
    assert by_order(3, 8).tolist() == [0, 1, 2]


def test_chance_gives_groups_of_the_same_sizes_in_a_repeatable_random_order():
    groups = by_chance(100, [4, 200], seed=[0, 7])
    assert np.bincount(groups[0]).tolist() == [25, 25, 25, 25]
    assert groups[0].tolist() != by_order(100, 4).tolist()
    assert sorted(groups[1].tolist()) == list(range(100))
    assert groups[0].tolist() == by_chance(100, [4], seed=[0, 7])[0].tolist()


def test_longer_documents_get_more_components_in_the_length_way():
    # The average document has 200 vectors and gets 32.
    assert size_for_length(200, 32, average=200) == 32
    assert size_for_length(100, 32, average=200) == 16
    assert size_for_length(400, 32, average=200) == 64
    assert size_for_length(2, 32, average=200) == 1  # never none
    assert size_for_length(50, 400, average=200) == 50  # never more than it has


def test_components_are_numbered_through_a_block_of_documents():
    # Document 5 has the four vectors above, document 6 has one.
    vectors = np.concatenate([FOUR, FOUR[:1]])
    found = group_documents(vectors, starts=[0, 4, 5], first=5, sizes=[2], average=2.5, seed=0)
    assert set(found) == {("meaning", 2), ("order", 2), ("random", 2), ("length", 2)}
    component, doc = found["order", 2]
    assert component.tolist() == [0, 0, 1, 1, 2]
    assert doc.tolist() == [5, 5, 6]
    component, doc = found["meaning", 2]
    assert component[0] == component[2] != component[1] == component[3]
    assert component[4] == 2 and doc.tolist() == [5, 5, 6]
    # 4 vectors where 2.5 is average: 2 x 4 / 2.5 = 3.2 components. 1 vector: 0.8, so 1.
    assert found["length", 2][1].tolist() == [5, 5, 5, 6]


def test_a_component_is_the_average_scaled_back_to_length_one():
    vectors = torch.tensor([[1.0, 0], [0, 1], [0.5, 0]])
    merged = merge_groups(vectors, torch.tensor([0, 0, 1]), 2)
    half = 0.5**0.5
    # A vector that stays alone isn't touched.
    assert merged.tolist() == [pytest.approx([half, half], abs=1e-3), [0.5, 0]]


def test_searching_unmerged_components_is_the_ordinary_search():
    rng = np.random.default_rng(1)
    docs = np.repeat(np.arange(20), rng.integers(1, 9, size=20))
    vectors = rng.normal(size=(len(docs), 6)).astype(np.float16)
    queries = [rng.normal(size=(n, 6)).astype(np.float32) for n in (3, 1, 5)]
    ids, scores = search_words(queries, vectors, docs, depth=20, block=1000, device="cpu")
    unmerged = np.arange(len(docs))
    totals = search_components(
        *query_words(queries, "cpu"), 3, torch.from_numpy(vectors), unmerged, docs, block=7
    )
    assert torch.allclose(totals.gather(1, ids), scores)


def test_searching_components_uses_the_best_component_for_each_query_word():
    # One document of two components: up-right (merged from vectors 0 and 1) and left.
    vectors = torch.tensor([[1.0, 0], [0, 1], [-1, 0]])
    query = np.array([[1, 0], [-1, 0]], dtype=np.float32)
    component, doc = np.array([0, 0, 1]), np.array([3, 3])
    totals = search_components(*query_words([query], "cpu"), 1, vectors, component, doc, block=10)
    assert totals.tolist() == [[pytest.approx(0.5**0.5 + 1, abs=1e-3)]]


def test_the_smallest_size_that_is_enough_stops_at_the_first_failure():
    # Differences against no merging, as (average, low, high).
    losses = {32: (-0.01, -0.02, 0.0), 16: (-0.02, -0.029, 0.0), 8: (-0.03, -0.04, 0.0), 4: (0, -0.01, 0)}
    assert smallest_enough(losses, [32, 16, 8, 4], margin=0.03) == 16
    assert smallest_enough({32: (-0.01, -0.031, 0.01)}, [32], margin=0.03) is None
