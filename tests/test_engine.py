"""Tests for the search that improves its list in steps (PLAN-7.md), with made-up models."""

import numpy as np
import pytest

from mcr.engine import Engine
from mcr.rerank import best_first, mix

HOW = {
    "query_tokens": 128,
    "from_links": 3,
    "from_keywords": 2,
    "steps": [2, 4],
    "deep": [5, 6],
    "weight": 0.75,
    "max_doc_tokens": 512,
    "token_budget": 4096,
}
FULL = [5.0, 9.0, 1.0, 7.0, 8.0, 2.0, 6.0]  # what the full comparison gives documents 0 to 6
SECOND = {0: 3.0, 1: 0.0, 2: 9.0, 3: 5.0, 4: 1.0, 5: 9.0, 6: 4.0}  # what the reranker gives them


class Embedder:
    def queries(self, texts, max_tokens):
        assert max_tokens == 128
        return [np.ones((1, 1), dtype=np.float32) for _ in texts]


class Reranker:
    def __init__(self):
        self.read = []

    def score(self, query, texts, max_doc_tokens, token_budget):
        self.read.append([int(text) for text in texts])
        return np.array([SECOND[int(text)] for text in texts])


class Finder:
    def __init__(self, found):
        self.found = found

    def search(self, query, k):
        return np.array(self.found[:k], dtype=np.int64)


class Store:
    """One vector with one number per document, so that its score is that number."""

    def read(self, places):
        return [np.array([[FULL[p]]], dtype=np.float16) for p in places]


class Small:
    vectors, links, keywords = Store(), None, None

    def __len__(self):
        return len(FULL)

    def texts(self, places):
        return [str(p) for p in places]


class Big(Small):
    links, keywords = Finder([6, 2, 5, 1]), Finder([2, 0, 4])


def lists(collection, reranker=None, deep=False):
    engine = Engine(Embedder(), reranker or Reranker(), HOW, "cpu")
    return {step.name: step.places for step in engine.search(collection, "a search", deep)}


def test_the_first_list_of_a_small_collection_compares_everything():
    assert lists(Small())["first"] == [1, 4, 3, 6, 0, 5, 2][:4]


def test_a_big_collection_only_compares_what_links_and_keywords_find():
    # links give 6, 2, 5 and keywords 2, 0. Document 1, the best, was missed by both.
    assert lists(Big())["first"] == [6, 0, 5, 2]


def test_each_step_reads_only_new_documents():
    reranker = Reranker()
    found = lists(Small(), reranker)
    assert reranker.read == [[1, 4], [3, 6]]
    assert list(found) == ["first", "read 2", "read 4"]


def test_the_last_list_is_the_one_of_the_experiment():
    docs = [1, 4, 3, 6]
    expected = best_first(docs, mix([FULL[d] for d in docs], [SECOND[d] for d in docs], 0.75))[0]
    assert lists(Small())["read 4"] == expected


def test_documents_not_read_yet_follow_in_their_old_order():
    assert lists(Small())["read 2"][2:] == [3, 6]


def test_a_collection_smaller_than_the_steps_works():
    class Tiny(Small):
        def __len__(self):
            return 3

    found = lists(Tiny())
    assert list(found) == ["first", "read 2", "read 3"]
    assert sorted(found["read 3"]) == [0, 1, 2]


def test_an_empty_collection_gives_an_empty_list():
    class Empty(Small):
        def __len__(self):
            return 0

    assert lists(Empty()) == {"first": []}


def test_an_empty_search_is_refused():
    with pytest.raises(ValueError, match="empty"):
        list(Engine(Embedder(), Reranker(), HOW, "cpu").search(Small(), "  "))


def test_a_document_without_any_word_is_left_out():
    class Gap(Small):
        class vectors:
            @staticmethod
            def read(places):
                return [
                    np.empty((0, 1), dtype=np.float16) if p == 1 else Store().read([p])[0] for p in places
                ]

    assert lists(Gap())["first"] == [4, 3, 6, 0]


def test_only_the_last_list_says_so():
    engine = Engine(Embedder(), Reranker(), HOW, "cpu")
    assert [step.last for step in engine.search(Small(), "a search")] == [False, False, True]


def test_a_search_without_any_word_is_refused():
    with pytest.raises(ValueError, match="no words"):
        next(Engine(Embedder(), Reranker(), HOW, "cpu").search(Small(), " ?! "))


def test_a_deep_search_continues_after_the_normal_steps():
    reranker = Reranker()
    found = lists(Small(), reranker, deep=True)
    assert list(found) == ["first", "read 2", "read 4", "read 5", "read 6"]
    assert reranker.read == [[1, 4], [3, 6], [0], [5]]
    docs = [1, 4, 3, 6, 0, 5]
    assert (
        found["read 6"] == best_first(docs, mix([FULL[d] for d in docs], [SECOND[d] for d in docs], 0.75))[0]
    )


def test_a_deep_search_gives_the_same_lists_on_the_way():
    normal, deep = lists(Small()), lists(Small(), deep=True)
    assert deep["read 4"][:4] == normal["read 4"] and deep["first"][:4] == normal["first"]


def test_searching_deeper_reads_only_what_the_last_search_did_not():
    reranker = Reranker()
    engine = Engine(Embedder(), reranker, HOW, "cpu")
    list(engine.search(Small(), "a search"))
    again = [step.places for step in engine.search(Small(), "a search", deep=True)]
    assert reranker.read == [[1, 4], [3, 6], [0], [5]]
    assert again == list(lists(Small(), deep=True).values())


def test_another_search_reads_everything_itself():
    reranker = Reranker()
    engine = Engine(Embedder(), reranker, HOW, "cpu")
    list(engine.search(Small(), "a search"))
    list(engine.search(Small(), "another"))
    assert reranker.read == [[1, 4], [3, 6]] * 2


def test_a_search_says_whether_going_deeper_could_read_more():
    class Four(Small):
        def __len__(self):
            return 4

    engine = Engine(Embedder(), Reranker(), HOW, "cpu")
    more = {
        (len(collection), deep): list(engine.search(collection, "a search", deep))[-1].more
        for collection in (Small(), Four())
        for deep in (False, True)
    }
    assert more == {(7, False): True, (7, True): False, (4, False): False, (4, True): False}
