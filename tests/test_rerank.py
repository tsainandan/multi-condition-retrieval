"""Reranking takes hours, so a stopped run must continue where it left off."""

import pytest

from mcr.rerank import each_query, mix, only_new, rerank_all, reread

CANDIDATES = {"a": [3, 1, 2], "b": [4, 5]}


class Scorer:
    """Stands in for the model: a document's score is its number divided by 10."""

    def __init__(self, fail_on=None):
        self.asked = []
        self.fail_on = fail_on

    def __call__(self, query, docs):
        if query == self.fail_on:
            raise KeyboardInterrupt
        self.asked.append(query)
        return [doc / 10 for doc in docs]


def test_documents_are_sorted_by_the_new_score(tmp_path):
    results = rerank_all(CANDIDATES, Scorer(), tmp_path / "partial.jsonl")
    assert results == {"a": ([3, 2, 1], [0.3, 0.2, 0.1]), "b": ([5, 4], [0.5, 0.4])}


def test_equal_scores_keep_the_candidate_order(tmp_path):
    results = rerank_all({"a": [3, 1, 2]}, lambda query, docs: [0.5] * 3, tmp_path / "partial.jsonl")
    assert results["a"][0] == [3, 1, 2]


def test_a_stopped_run_continues_without_repeating_finished_queries(tmp_path):
    path = tmp_path / "partial.jsonl"
    with pytest.raises(KeyboardInterrupt):
        rerank_all(CANDIDATES, Scorer(fail_on="b"), path)
    scorer = Scorer()
    assert rerank_all(CANDIDATES, scorer, path)["a"] == ([3, 2, 1], [0.3, 0.2, 0.1])
    assert scorer.asked == ["b"]


def test_a_half_written_last_line_is_done_again(tmp_path):
    path = tmp_path / "partial.jsonl"
    rerank_all({"a": [1]}, Scorer(), path)
    with open(path, "a") as file:
        file.write('{"query": "b", "do')  # the power went out here
    scorer = Scorer()
    assert set(rerank_all(CANDIDATES | {"a": [1]}, scorer, path)) == {"a", "b"}
    assert scorer.asked == ["b"]
    assert set(rerank_all(CANDIDATES | {"a": [1]}, Scorer(), path)) == {"a", "b"}


def test_any_work_per_query_is_saved_and_not_repeated(tmp_path):
    path, asked = tmp_path / "partial.jsonl", []

    def work(query):
        asked.append(query)
        return [2, 1], [0.5, 0.25]

    first = each_query(["a", "b"], work, path)
    assert first == {"a": ([2, 1], [0.5, 0.25]), "b": ([2, 1], [0.5, 0.25])}
    assert each_query(["a", "b"], work, path) == first
    assert asked == ["a", "b"]


def test_saved_scores_are_reused_and_only_new_documents_are_scored():
    asked = []

    def score(query, docs):
        asked.append((query, docs))
        return [doc / 10 for doc in docs]

    score = only_new(score, {"a": {1: 0.9}, "c": {6: 0.7}})
    assert score("a", [3, 1, 2]) == [0.3, 0.9, 0.2]  # keeps the order it was asked in
    assert score("b", [1]) == [0.1]  # document 1 was only scored for another query
    assert score("c", [6]) == [0.7]
    assert asked == [("a", [3, 2]), ("b", [1])]  # the model isn't called when nothing is new


def test_mixing_puts_both_scores_on_the_same_scale():
    # Average 2 and spread sqrt(2/3) for the first, average 20 and ten times the spread for the second.
    first, second = [1, 2, 3], [30, 20, 10]
    one = 1.5**0.5
    assert mix(first, second, 0) == pytest.approx([-one, 0, one])
    assert mix(first, second, 1) == pytest.approx([one, 0, -one])
    assert mix(first, second, 0.5) == pytest.approx([0, 0, 0])
    assert mix(first, second, 0.75) == pytest.approx([one / 2, 0, -one / 2])


def test_mixing_ignores_a_list_where_every_score_is_the_same():
    assert mix([1, 1], [5, 7], 0.5) == pytest.approx([-0.5, 0.5])
    assert mix([1], [5], 0.5) == [0]


def test_only_the_documents_that_were_read_change_places():
    docs, first, read = [7, 8, 9, 5], [4.0, 3.0, 2.0, 1.0], [0.0, 10.0, 20.0, 99.0]
    # With weight 1 only the reader counts. Document 5 is never read, so it stays last.
    assert reread(docs, first, read, depth=3, weight=1) == [9, 8, 7, 5]
    assert reread(docs, first, read, depth=4, weight=1) == [5, 9, 8, 7]
    assert reread(docs, first, read, depth=2, weight=1) == [8, 7, 9, 5]
    assert reread(docs, first, read, depth=4, weight=0) == docs


def test_reading_deeper_than_the_list_reads_all_of_it():
    assert reread([1, 2], [2.0, 1.0], [0.0, 1.0], depth=1000, weight=1) == [2, 1]
