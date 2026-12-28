"""Building an index must survive being stopped, and must never save bad vectors."""

import numpy as np
import pytest

from mcr.embed import batches_by_budget, build_index, load_index, redo_broken, tokenize

TEXTS = {0: ["a", "bbb"], 1: ["cc"], 2: ["dddd", "e", "ff"], 3: ["ggggg"]}


def pieces_of(doc):
    return TEXTS[doc]


class LengthEncoder:
    """Stands in for a model: a text's vector is [its length, 1]."""

    def __init__(self, fail_after=None):
        self.seen = []
        self.fail_after = fail_after

    def __call__(self, texts):
        if self.fail_after is not None and len(self.seen) >= self.fail_after:
            raise KeyboardInterrupt
        self.seen += texts
        return np.array([[len(t), 1] for t in texts], dtype=np.float32)


def test_vectors_keep_the_order_of_the_pieces(tmp_path):
    build_index(tmp_path, LengthEncoder(), pieces_of, n_docs=4, docs_per_block=2, settings={})
    vectors, doc_of_piece = load_index(tmp_path)
    assert vectors[:, 0].tolist() == [1, 3, 2, 4, 1, 2, 5]
    assert doc_of_piece.tolist() == [0, 0, 1, 2, 2, 2, 3]


def test_a_block_is_embedded_a_few_documents_at_a_time(tmp_path):
    """The largest blocks hold 500,000 sentences, too many to embed at once with 8 GB of memory."""
    calls = []

    def encoder(texts):
        calls.append(texts)
        return LengthEncoder()(texts)

    build_index(tmp_path, encoder, pieces_of, n_docs=4, docs_per_block=3, settings={}, docs_at_once=2)
    assert calls == [["a", "bbb", "cc"], ["dddd", "e", "ff"], ["ggggg"]]
    vectors, doc_of_piece = load_index(tmp_path)
    assert vectors[:, 0].tolist() == [1, 3, 2, 4, 1, 2, 5]
    assert doc_of_piece.tolist() == [0, 0, 1, 2, 2, 2, 3]


def test_a_stopped_build_continues_without_repeating_finished_blocks(tmp_path):
    with pytest.raises(KeyboardInterrupt):
        build_index(tmp_path, LengthEncoder(fail_after=3), pieces_of, n_docs=4, docs_per_block=2, settings={})
    with pytest.raises(FileNotFoundError):
        load_index(tmp_path)  # an unfinished index can't be used by mistake

    encoder = LengthEncoder()
    build_index(tmp_path, encoder, pieces_of, n_docs=4, docs_per_block=2, settings={})
    assert sorted(encoder.seen) == ["dddd", "e", "ff", "ggggg"]
    vectors, _ = load_index(tmp_path)
    assert vectors[:, 0].tolist() == [1, 3, 2, 4, 1, 2, 5]


def test_a_finished_index_is_not_built_again(tmp_path):
    build_index(tmp_path, LengthEncoder(), pieces_of, n_docs=4, docs_per_block=2, settings={})
    encoder = LengthEncoder()
    build_index(tmp_path, encoder, pieces_of, n_docs=4, docs_per_block=2, settings={})
    assert encoder.seen == []


def test_changed_settings_are_refused_instead_of_mixing_two_indexes(tmp_path):
    build_index(tmp_path, LengthEncoder(), pieces_of, n_docs=4, docs_per_block=2, settings={"model": "one"})
    with pytest.raises(ValueError, match="different settings"):
        build_index(
            tmp_path, LengthEncoder(), pieces_of, n_docs=4, docs_per_block=2, settings={"model": "two"}
        )


def test_bad_vectors_stop_the_build(tmp_path):
    def broken(texts):
        return np.full((len(texts), 2), np.nan, dtype=np.float32)

    with pytest.raises(ValueError, match="not finite"):
        build_index(tmp_path, broken, pieces_of, n_docs=4, docs_per_block=2, settings={})


def test_batches_group_similar_lengths_within_the_budget():
    # Sorted lengths: 1, 2, 2, 5, 9. A batch costs its longest text times its size (max 10).
    # [9] costs 9. Adding 5 would cost 18. [5, 2] costs 10. [2, 1] costs 4.
    assert batches_by_budget([5, 1, 9, 2, 2], budget=10) == [[2], [0, 3], [4, 1]]


def test_a_text_longer_than_the_budget_gets_its_own_batch():
    assert batches_by_budget([50, 1], budget=10) == [[0], [1]]


def test_tokenize_hands_over_a_few_texts_at_a_time():
    """A block can hold 480,000 sentences. Tokenizing them together needed about 6 GB of memory."""
    sizes = []

    def tokenizer(texts, truncation, max_length):
        sizes.append(len(texts))
        return {"input_ids": [[int(word) for word in text.split()][:max_length] for text in texts]}

    tokens = tokenize(tokenizer, [f"{i} 7 8" for i in range(25)], max_tokens=2, texts_at_once=10)
    assert sizes == [10, 10, 5]
    assert [t.tolist() for t in tokens] == [[i, 7] for i in range(25)]
    assert tokens[0].dtype == np.int32


def test_a_text_can_have_many_vectors(tmp_path):
    """Word-level models give one vector per word piece: here, one per letter."""

    def letters(texts):
        return [np.array([[ord(c), 1] for c in text], dtype=np.float32) for text in texts]

    build_index(tmp_path, letters, pieces_of, n_docs=4, docs_per_block=2, settings={}, docs_at_once=1)
    vectors, doc_of_vector = load_index(tmp_path)
    assert "".join(chr(int(v)) for v in vectors[:, 0]) == "abbbccddddeffggggg"
    assert doc_of_vector.tolist() == [0] * 4 + [1] * 2 + [2] * 7 + [3] * 5


def test_only_texts_with_broken_vectors_are_done_again():
    broken = {"b": np.array([[np.nan, 1.0]]), "d": np.array([[1.0, 2.0], [np.inf, 0.0]])}
    again = []

    def careful(texts):
        again.extend(texts)
        return [np.array([[7.0, 7.0]]) for _ in texts]

    found = redo_broken(["a", "b", "c", "d"], lambda t: [broken.get(x, np.zeros((1, 2))) for x in t], careful)
    assert again == ["b", "d"]
    assert [v.tolist() for v in found] == [[[0, 0]], [[7, 7]], [[0, 0]], [[7, 7]]]


def test_nothing_is_redone_when_all_vectors_are_fine():
    assert len(redo_broken(["a"], lambda t: [np.zeros((1, 2))], careful=None)) == 1
