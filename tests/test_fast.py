"""Tests for the parts of the search tool that find documents quickly (PLAN-7.md)."""

import numpy as np
import pytest
import torch

from mcr.bm25 import bm25_search
from mcr.fast import Keywords, Links, Vectors, build_links, compare, learn_points, link_documents
from mcr.points import search_links
from mcr.words import search_words

DIM = 8


def unit(rng, n):
    vectors = rng.normal(size=(n, DIM))
    return (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float16)


@pytest.fixture
def stored(tmp_path):
    """30 documents with 1 to 6 word vectors each: the file, and the document of every vector."""
    rng = np.random.default_rng(0)
    count = rng.integers(1, 7, size=30)
    vectors, docs = unit(rng, count.sum()), np.repeat(np.arange(30), count)
    np.save(tmp_path / "vectors.npy", vectors)
    np.save(tmp_path / "docs.npy", docs.astype(np.int32))
    return tmp_path, vectors, docs


def test_reads_only_the_vectors_of_the_documents_asked_for(stored):
    folder, vectors, docs = stored
    found = Vectors.of_index(folder).read(np.array([4, 0, 17]))
    assert [len(f) for f in found] == [(docs == d).sum() for d in (4, 0, 17)]
    np.testing.assert_array_equal(found[0], vectors[docs == 4])
    np.testing.assert_array_equal(found[2], vectors[docs == 17])


def test_a_document_without_vectors_is_read_as_empty(tmp_path):
    (tmp_path / "raw.bin").write_bytes(unit(np.random.default_rng(0), 3).tobytes())
    stored = Vectors(tmp_path / "raw.bin", 0, DIM, first=np.array([0, 3]), count=np.array([3, 0]))
    assert [f.shape for f in stored.read(np.array([0, 1]))] == [(3, DIM), (0, DIM)]


def test_comparing_a_few_documents_gives_the_scores_of_the_full_search(stored):
    folder, vectors, docs = stored
    words = unit(np.random.default_rng(1), 5)
    ids, scores = search_words([words], vectors, docs, 30, 1000, "cpu")
    full = dict(zip(ids[0].tolist(), scores[0].tolist()))
    places = np.array([21, 3, 9, 14])
    own = compare(words, Vectors.of_index(folder), places, "cpu", at_once=2)
    np.testing.assert_allclose(own, [full[p] for p in places], rtol=1e-5)


def test_a_document_without_vectors_comes_last(tmp_path):
    vectors = unit(np.random.default_rng(0), 3)
    (tmp_path / "raw.bin").write_bytes(vectors.tobytes())
    stored = Vectors(tmp_path / "raw.bin", 0, DIM, first=np.array([0, 3]), count=np.array([3, 0]))
    assert compare(vectors[:1], stored, np.array([0, 1]), "cpu")[1] == -np.inf


def test_links_find_the_same_documents_as_in_the_experiment(stored, tmp_path):
    _folder, vectors, docs = stored
    points = torch.from_numpy(unit(np.random.default_rng(2), 6).astype(np.float32))
    point, doc = link_documents(vectors, docs, points, block=10)
    Links.save(tmp_path / "links", points, point, doc)
    words = unit(np.random.default_rng(1), 5)
    ids, _ = search_links([words], points, point, doc, 7, 1000, "cpu")
    found = Links.load(tmp_path / "links", "cpu")
    assert found.search(words, 7).tolist() == ids[0].tolist()
    assert found.search(words, 7, numbers_at_once=60).tolist() == ids[0].tolist()  # a few links at a time


def test_points_are_learned_from_a_sample_of_the_documents(stored):
    points = learn_points(Vectors.of_index(stored[0]), sample=20, size=4, rounds=3, seed=0, device="cpu")
    assert points.shape == (4, DIM)
    np.testing.assert_allclose(points.norm(dim=1), 1, atol=1e-3)


def test_a_stopped_build_of_links_continues_and_gives_the_same(stored, tmp_path, monkeypatch):
    store, ids = Vectors.of_index(stored[0]), np.arange(30) * 2  # numbers with gaps, as after deleting
    how = {"sample": 20, "size": 6, "rounds": 2, "seed": 0, "device": "cpu", "docs_at_once": 8}
    build_links(store, ids, tmp_path / "whole", **how)

    read, calls = Vectors.read, []

    def failing(self, places):
        calls.append(places)
        if len(calls) == 4:
            raise KeyboardInterrupt
        return read(self, places)

    monkeypatch.setattr(Vectors, "read", failing)
    with pytest.raises(KeyboardInterrupt):
        build_links(store, ids, tmp_path / "stopped", **how)
    assert not (tmp_path / "stopped" / "links").exists()
    build_links(store, ids, tmp_path / "stopped", **how)
    assert len(calls) == 6  # the sample, 2 blocks, the one that failed, and the last 2 blocks

    whole, stopped = (Links.read(tmp_path / name / "links") for name in ("whole", "stopped"))
    for own, other in zip(whole, stopped):
        np.testing.assert_array_equal(own, other)
    assert set(whole[2].tolist()) == set(ids.tolist())


def test_there_are_never_more_points_than_vectors(stored):
    store = Vectors.of_index(stored[0])
    points = learn_points(store, sample=2, size=5000, rounds=1, seed=0, device="cpu")
    assert len(points) <= store.count.sum()


TEXTS = ["cats and dogs", "dogs", "a fast horse", "horses run fast", "cats cats cats"]


def test_saved_keywords_find_the_same_as_the_experiment(tmp_path):
    Keywords.build(tmp_path / "keywords", TEXTS)
    keywords = Keywords.load(tmp_path / "keywords")
    for query in ("cats", "fast dogs", "horse"):
        assert keywords.search(query, 3).tolist() == bm25_search(TEXTS, [query], 3)[0][0]


def test_a_search_without_any_known_word_finds_nothing(tmp_path):
    Keywords.build(tmp_path / "keywords", TEXTS)
    keywords = Keywords.load(tmp_path / "keywords")
    assert keywords.search("zebra", 3).tolist() == []
    assert keywords.search("the", 3).tolist() == []
    assert keywords.search("???", 3).tolist() == []


def test_a_collection_without_any_word_can_be_searched(tmp_path):
    Keywords.build(tmp_path / "keywords", ["", "..."])
    assert Keywords.load(tmp_path / "keywords").search("cats", 3).tolist() == []
