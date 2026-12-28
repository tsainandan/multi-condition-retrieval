"""BM25, saved runs, and the stop-rule measure."""

from mcr.bm25 import bm25_search
from mcr.diagnose import recoverable_recall
from mcr.runs import load_run, load_scores, save_run


def test_bm25_ranks_the_document_with_both_words_first():
    texts = ["a film about ghosts", "a film set in Spain", "ghosts in Spain", "cooking pasta"]
    ids = bm25_search(texts, ["ghosts Spain"], k=4)[0][0]
    assert ids[0] == 2
    assert set(ids[1:]) == {0, 1}


def test_bm25_leaves_out_documents_that_share_no_words_with_the_query():
    ids, scores = bm25_search(["red apple", "green pear", "blue plum"], ["apple"], k=3)[0]
    assert ids == [0]
    assert len(scores) == 1


def test_a_saved_run_loads_back_with_uneven_lengths(tmp_path):
    path = tmp_path / "run.npz"
    save_run(path, {"q1": ([5, 2], [0.9, 0.1]), "q2": ([], [])}, depth=3)
    assert load_run(path) == {"q1": [5, 2], "q2": []}


def test_recoverable_recall_worked_by_hand():
    # Correct: 1, 2, 3, 4. The baseline's top 100 already has 1.
    # Doc 2 is found by both conditions: recoverable.
    # Doc 3 is found by one condition only, and doc 4 by neither.
    # So 1 of the 4 correct documents is recoverable: 0.25.
    share = recoverable_recall({1, 2, 3, 4}, baseline=[1, 9], per_condition=[[2, 3, 1], [2, 1]])
    assert share == 0.25


def test_nothing_is_recoverable_when_the_baseline_missed_nothing():
    assert recoverable_recall({1}, baseline=[1], per_condition=[[1], [1]]) == 0.0


def test_scores_can_be_looked_up_by_query_and_document(tmp_path):
    save_run(tmp_path / "a.npz", {"q": ([7, 3], [0.5, 0.25])}, depth=4)
    assert load_scores(tmp_path / "a.npz") == {"q": {7: 0.5, 3: 0.25}}
