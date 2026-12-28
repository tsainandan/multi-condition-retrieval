"""Shared points: small cases worked out by hand."""

import numpy as np
import pytest
import torch

from mcr.points import (
    best_points,
    find_points,
    link,
    meaning_at,
    nearest_point,
    random_points,
    rarity,
    search_links,
)

EAST, NORTH, WEST = [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]


def unit(degrees):
    return [float(np.cos(np.radians(degrees))), float(np.sin(np.radians(degrees)))]


def test_every_vector_goes_to_its_nearest_point_whatever_the_block_size():
    vectors = torch.tensor([unit(10), unit(80), unit(100), unit(170)])
    for block in (1, 3, 10):
        assert nearest_point(vectors, torch.tensor([EAST, NORTH, WEST]), block).tolist() == [0, 1, 1, 2]


def test_points_settle_in_the_middle_of_each_cluster():
    vectors = torch.tensor([unit(d) for d in (0, 20, 90, 110)])
    points = find_points(vectors, 2, rounds=10, seed=0, block=10)
    angles = sorted(np.degrees(np.arctan2(points[:, 1], points[:, 0])).tolist())
    assert angles == pytest.approx([10, 100], abs=0.01)


def test_a_point_that_nobody_is_near_stays_where_it_was():
    vectors = torch.tensor([EAST, EAST, NORTH])
    points = find_points(vectors, 3, rounds=3, seed=0, block=10)
    assert torch.isfinite(points).all()
    assert points.norm(dim=1).tolist() == pytest.approx([1, 1, 1])


def test_a_document_links_once_to_each_of_its_points():
    # Document 0 touches points 2, 2, 1. Document 1 touches 1. Document 3 touches 0 and 2.
    points, docs = link(np.array([2, 2, 1, 1, 0, 2]), np.array([0, 0, 0, 1, 3, 3]), n_points=4)
    assert docs.tolist() == [0, 0, 1, 3, 3]
    assert points.tolist() == [1, 2, 1, 0, 2]


def test_rarity_counts_the_documents_of_a_point():
    # 3 documents; the points have 2, 1 and 0 of them: log(4/3), log(4/2), log(4/1).
    assert rarity(np.array([0, 0, 1]), n_points=3, n_docs=3) == pytest.approx(np.log([4 / 3, 2, 4]))


def test_the_best_points_are_shared_and_rare():
    linked = [[0, 1], [0, 2], [0, 1, 3]]
    rare = np.array([0.1, 2.0, 3.0, 5.0])
    # 0: 3 x 0.1. 1: 2 x 2 = 4. 2: 1 x 3. 3: 1 x 5.
    assert best_points(linked, rare, 2).tolist() == [3, 1]
    assert best_points(linked, rare, 10).tolist() == [3, 1, 2, 0]


def test_random_points_come_from_the_same_documents_without_repeats():
    linked = [[0, 1], [0, 2], [0, 1, 3]]
    picked = random_points(linked, 3, seed=[0, 5])
    assert len(set(picked.tolist())) == 3
    assert set(picked.tolist()) <= {0, 1, 2, 3}
    assert picked.tolist() == random_points(linked, 3, seed=[0, 5]).tolist()
    assert sorted(random_points(linked, 10, seed=0).tolist()) == [0, 1, 2, 3]


def test_the_meaning_at_a_point_is_the_average_of_its_vectors():
    vectors = np.array([EAST, NORTH, WEST], dtype=np.float16)
    found = meaning_at(np.array([7, 4]), vectors, np.array([4, 4, 7]))
    assert found == pytest.approx(np.array([WEST, unit(45)]), abs=1e-6)


def test_searching_links_scores_each_document_by_its_points():
    # Points east and north. Document 0 links to east, 1 to both, 2 to north.
    points, docs = np.array([0, 0, 1, 1]), np.array([0, 1, 1, 2])
    queries = [np.array([EAST, NORTH]), np.array([unit(60)])]
    for block in (1, 100):
        ids, scores = search_links(queries, torch.tensor([EAST, NORTH]), points, docs, 3, block, "cpu")
        assert ids.tolist() == [[1, 0, 2], [1, 2, 0]]
        assert scores.numpy() == pytest.approx(
            np.array([[2, 1, 1], [np.sqrt(3) / 2, np.sqrt(3) / 2, 0.5]]), abs=1e-6
        )
