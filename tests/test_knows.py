"""Asking a language model what documents leave out (PLAN-17.md)."""

import numpy as np
import pytest
import torch

from mcr.knows import (
    NAME,
    PackedLinear,
    add_facts,
    clean,
    facts_of,
    hide_name,
    in_groups,
    ordinary_words,
    question,
    shuffled,
    unpack,
    wins,
)

COMMON = {
    "is",
    "a",
    "tree",
    "from",
    "the",
    "dog",
    "king",
    "novel",
    "by",
    "name",
    "red",
    "and",
    "wood",
    "of",
    "bat",
}


def test_the_name_of_a_document_is_hidden_everywhere():
    text = "'''''Khaya anthotheca''''', or '''red mahogany''', is a tree. The name ''anthotheca'' is Greek. Red mahogany is red."
    hidden = hide_name("Khaya anthotheca", text, COMMON)
    for word in ("Khaya", "anthotheca", "mahogany"):
        assert word.lower() not in hidden.lower()
    assert hidden.count(NAME) >= 3
    assert "is a tree" in hidden and hidden.endswith("is red.")  # an ordinary word on its own stays


def test_words_of_a_title_stay_where_they_mean_something():
    text = "'''''The Dog King''''' is a 1995 novel. The king has a dog. The Dog King won a prize."
    hidden = hide_name("The Dog King (novel)", text, COMMON)
    assert "The king has a dog" in hidden
    assert "Dog King" not in hidden
    assert "1995 novel" in hidden


def test_a_latin_name_in_brackets_is_hidden_too():
    text = "The '''red bat''' (''Lasiurus borealis'') is a bat. ''Lasiurus'' is from ''The Red Tree''."
    hidden = hide_name("Red bat", text, COMMON)
    assert "lasiurus" not in hidden.lower() and "borealis" not in hidden.lower()
    assert "is a bat" in hidden and "The Red Tree" in hidden


def test_work_in_small_groups_gives_the_same_result():
    calls = []

    def triple(a, b, factor, flag=None):
        calls.append(len(a))
        return a * factor + b, None if flag is None else a

    a, b = torch.randn(5, 2), torch.randn(5, 2)
    out, state = in_groups(triple, 2)(a, b, 3, flag=1)
    assert torch.equal(out, a * 3 + b) and torch.equal(state, a)
    assert calls == [2, 2, 1]
    assert in_groups(triple, 2)(a, b, 3)[1] is None


def test_marks_of_the_wiki_text_are_removed():
    assert clean("'''''Bathory''''' is ''good'', isn't it") == "Bathory is good, isn't it"


def test_ordinary_words_are_in_enough_texts():
    texts = ["a tree", "A tree, a tree", "a khaya"]
    assert ordinary_words(texts, 2) == {"a", "tree"}


def test_a_question_holds_what_it_should():
    full = question("Flora of Kenya", "Khaya", "A tree.")
    assert "Flora of Kenya" in full and "Khaya" in full and "A tree." in full
    alone = question("Flora of Kenya", "Khaya", None)
    assert "Khaya" in alone and "Text:" not in alone
    hidden = question("Flora of Kenya", None, f"{NAME} is a tree.")
    assert "Title:" not in hidden and NAME in hidden


def test_facts_are_read_line_by_line():
    answer = "- Flora of Kenya\n2. 1980s films\n\n* flora of Kenya\n1990s in film\nHalf a li"
    assert facts_of(answer, 15, finished=False) == ["Flora of Kenya", "1980s films", "1990s in film"]
    assert facts_of(answer, 2, finished=True) == ["Flora of Kenya", "1980s films"]
    assert facts_of(
        "Here is a list of facts that go on for much longer than any fact should ever do, really\nTrees",
        15,
        True,
    ) == ["Trees"]


def test_every_document_gets_the_facts_of_another():
    rng = np.random.default_rng(0)
    for n in (2, 3, 10):
        for _ in range(20):
            order = shuffled(n, rng)
            assert sorted(order) == list(range(n))
            assert all(i != j for i, j in enumerate(order))


def test_wins_counts_ties_half():
    # documents 1 and 2 are correct, 3 and 4 wrong
    score = {1: 0.9, 2: 0.1, 3: 0.5, 4: 0.1}
    assert wins(score, [1, 2], [3, 4]) == pytest.approx((1 + 1 + 0 + 0.5) / 4)


def test_facts_only_raise_words_they_match_better():
    best = torch.tensor([[0.5, 0.2], [0.4, 0.4]])  # two documents, two search words
    search = torch.eye(2)
    facts = [np.array([[0.1, 0.9]], dtype=np.float32), np.zeros((0, 2), dtype=np.float32)]
    assert torch.allclose(add_facts(best, search, facts), torch.tensor([1.4, 0.8]))


def test_packed_numbers_come_back():
    # Eight 4-bit numbers in each int32, lowest first, stored with 8 added; one scale for each group of 4.
    numbers = torch.tensor([[-8, -1, 0, 7, 1, 2, 3, 4], [5, 6, 7, -7, -6, -5, -4, -3]])
    packed = torch.zeros(2, 1, dtype=torch.int64)
    for i in range(8):
        packed[:, 0] |= (numbers[:, i] + 8) << (4 * i)
    packed = torch.where(packed >= 2**31, packed - 2**32, packed).to(torch.int32)
    scale = torch.tensor([[0.5, 2.0], [1.0, 0.25]])
    expected = numbers * scale.repeat_interleave(4, 1)
    assert torch.equal(unpack(packed, scale, 8), expected)
    layer = PackedLinear(packed, scale, 8, None)
    x = torch.randn(3, 8)
    assert torch.allclose(layer(x), x @ expected.T)


@pytest.mark.models
def test_the_small_model_knows_easy_things_and_batches_do_not_change_answers():
    import yaml

    from mcr.knows import LanguageModel

    model = LanguageModel(
        **yaml.safe_load(open("configs/knows.yaml"))["language_models"]["small"], device="cuda"
    )
    text = "The Nairobi fig is a tree that grows only around the city of Nairobi."
    asked = [
        question("Trees of Kenya", "Nairobi fig", text),
        question("Trees of Japan", "Nairobi fig", text),
        question("Films about trains", "Nairobi fig", text + " It is tall." * 60),
    ]
    together, in_format = model.sure(asked, 4096)
    assert together[0] > together[1] and together[0] > together[2]
    assert in_format.min() > 0.5  # it really answers yes or no
    alone = np.concatenate([model.sure([prompt], 4096)[0] for prompt in asked])
    assert np.abs(np.exp(together) - np.exp(alone)).max() < 0.05
    asked = [
        f"Name three {things}, one per line, nothing else." for things in ("countries in Africa", "colours")
    ]
    asked.append("Here is a long text. " * 40 + asked[0])
    together = model.write(asked, 40, 3, 2)  # read as two and one, written together
    assert [len(facts_of(answer, 15, done)) for answer, done in together] == [3, 3, 3]
    assert together == [model.write([prompt], 40, 1, 1)[0] for prompt in asked]
    ids = model.tokenizer(
        model.tokenizer.apply_chat_template(
            [{"role": "user", "content": asked[0]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        ),
        add_special_tokens=False,
        return_tensors="pt",
    ).to("cuda")
    theirs = model.model.generate(**ids, max_new_tokens=40, do_sample=False)[0, ids["input_ids"].shape[1] :]
    # The library's own way. It goes on for one empty line after the sign that the answer is over
    assert model.tokenizer.decode(theirs, skip_special_tokens=True).strip() == together[0][0].strip()
