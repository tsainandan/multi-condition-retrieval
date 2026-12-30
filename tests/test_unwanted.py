"""PLAN-12.md: searching for the wanted part and subtracting the unwanted one. All examples are made up."""

import numpy as np
import pytest

from mcr.data import Query
from mcr.unwanted import best_weight, marked_parts, match_documents, read_rows, split_search, subtract


def query(*conditions, id="q", text="", type="NOT"):
    return Query(id, text, "", conditions, type, (), ())


def test_marked_parts_leave_out_the_last_condition():
    assert marked_parts(query("Spy novels", "Novels about sailing")) == ("Spy novels", "Novels about sailing")
    found = marked_parts(query("Spy novels", "1950s novels", "Novels about sailing"))
    assert found == ("Spy novels that are also 1950s novels", "Novels about sailing")


@pytest.mark.parametrize(
    ("text", "wanted", "unwanted"),
    [
        ("Spy novels set in Norway but not about sailing", "Spy novels set in Norway", "about sailing"),
        ("Spy novels that are not set in Norway.", "Spy novels", "set in Norway"),
        ("spy novels which aren't about sailing", "spy novels", "about sailing"),
        ("Spy novels, excluding those about sailing", "Spy novels", "about sailing"),
        ("Films from Peru except for comedies", "Films from Peru", "comedies"),
        ("Films from Peru other than comedies", "Films from Peru", "comedies"),
        ("Birds of Peru that do not live in Chile", "Birds of Peru", "live in Chile"),
        ("Birds of Peru without the ones found in Chile?", "Birds of Peru", "found in Chile"),
        ("Not comedies, but films from Peru", "films from Peru", "comedies"),
        ("Non-Peruvian spy novels", "spy novels", "Peruvian"),
        ("1950s non musical films", "1950s films", "musical"),
        (
            "Non-fiction books about Peru but not about sailing",
            "Non-fiction books about Peru",
            "about sailing",
        ),
    ],
)
def test_split_search(text, wanted, unwanted):
    assert split_search(text) == (wanted, unwanted)


@pytest.mark.parametrize(
    "text",
    [
        "Spy novels set in Norway",
        "Notable novels about knots",
        "Books about nothing",
        "Non-fiction books about Peru",
        "not",
    ],
)
def test_a_search_without_not_is_left_alone(text):
    assert split_search(text) is None


def test_match_documents_by_hand():
    """Documents 2, 5 and 7 have 2, 1 and 1 vectors. Each search word takes its best match, then the average."""
    vectors = np.array([[1, 0], [0, 1], [0.6, 0.8], [0, -1]], dtype=np.float16)
    doc_of_vector = np.array([2, 2, 5, 7])
    searches = [np.array([[1, 0], [0, 1]], dtype=np.float32), np.array([[0, 1]], dtype=np.float32)]
    found = match_documents(searches, vectors, doc_of_vector, [7, 2, 5], "cpu")  # in the order asked for
    assert found == pytest.approx(np.array([[-0.5, 1, 0.7], [-1, 1, 0.8]]), abs=1e-3)


def test_a_document_without_vectors_is_an_error():
    with pytest.raises(ValueError):
        match_documents([np.ones((1, 2))], np.ones((1, 2)), np.array([2]), [3], "cpu")


def test_subtract_changes_the_order():
    docs, wanted, unwanted = [4, 8, 9], np.array([0.9, 0.8, 0.1]), np.array([0.9, 0.1, 0.1])
    assert subtract(docs, wanted, unwanted, 0)[0] == [4, 8, 9]
    ranked, scores = subtract(docs, wanted, unwanted, 0.5)
    assert ranked == [8, 4, 9] and scores == pytest.approx([0.75, 0.45, 0.05])


def test_the_weight_comes_from_the_other_parts():
    """Weight 1 is best for part 0's searches, 0.5 for the others. So part 0 must get 0.5."""
    recalls = {
        0: {"a": 0.1, "b": 0.5, "c": 0.4},
        0.5: {"a": 0.2, "b": 0.8, "c": 0.7},
        1: {"a": 0.9, "b": 0.6, "c": 0.7},
    }
    part_of = {"a": 0, "b": 1, "c": 2}
    assert best_weight(recalls, part_of, 0) == 0.5
    assert best_weight(recalls, part_of, 1) == 1


def test_the_lower_weight_wins_ties():
    assert best_weight({0.5: {"b": 0.8}, 0: {"b": 0.8}}, {"b": 1}, 0) == 0


def test_reading_from_disk_gives_the_same(tmp_path):
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(50, 4)).astype(np.float16)
    doc_of_vector = np.sort(rng.integers(0, 6, 50)).astype(np.int32)
    np.save(tmp_path / "vectors.npy", vectors)
    on_disk = np.load(tmp_path / "vectors.npy", mmap_mode="r")
    searches = [rng.normal(size=(3, 4)), rng.normal(size=(2, 4))]
    expected = match_documents(searches, vectors, doc_of_vector, [4, 0, 5], "cpu")
    assert (match_documents(searches, on_disk, doc_of_vector, [4, 0, 5], "cpu") == expected).all()
    assert (read_rows(on_disk, [3, 40], [9, 41]) == vectors[[3, 4, 5, 6, 7, 8, 40]]).all()
