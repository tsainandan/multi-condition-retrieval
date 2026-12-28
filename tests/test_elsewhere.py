"""Tests for the two datasets of PLAN-6.md, on tiny made-up examples."""

import json
from collections import Counter

import pytest

from mcr.elsewhere import (
    SIZES,
    Collection,
    Question,
    likes_of,
    limit_plus,
    load_limit,
    load_prosearch,
    sample,
)

PEOPLE = {
    # person: what they like
    0: {"Tea", "Jazz", "Fish and Chips"},
    1: {"Tea", "Jazz"},
    2: {"Tea", "the Rams"},
    3: {"Chess"},
}


def test_a_person_likes_everything_in_the_list():
    text = "Ann Lee likes Tea, Fish and Chips, The Sound of Wind in the Trees and Jazz."
    assert likes_of("Ann Lee", text) == ["Tea", "Fish and Chips", "The Sound of Wind in the Trees", "Jazz"]


def test_a_text_that_is_not_a_list_of_likes_is_rejected():
    with pytest.raises(ValueError, match="Ann Lee"):
        likes_of("Ann Lee", "Ann Lee hates Tea.")


def questions(per_type=50):
    return {q.text: q for q in limit_plus(PEOPLE, ["Chess"], per_type, seed=0)}


def test_every_kind_of_question_has_the_right_answers():
    found = questions()
    assert found["Who likes Chess?"].gold == {3}
    either = found.get("Who likes Chess or the Rams?") or found["Who likes the Rams or Chess?"]
    assert either.gold == {2, 3}
    both = found.get("Who likes Tea and also Jazz?") or found["Who likes Jazz and also Tea?"]
    assert both.gold == {0, 1}
    for q in found.values():
        if q.text == "Who likes Tea but not Jazz?":
            assert q.gold == {2}
        if q.text == "Who likes Jazz but not Tea?":
            raise AssertionError("nobody does, so it must not be asked")


def test_three_things_can_be_joined():
    found = questions().values()
    kinds = {q.type: q for q in found}
    assert kinds["AND-3"].gold == {0}  # only person 0 likes three things that others like too
    text = kinds["AND-3"].text
    assert text.startswith("Who likes ") and " and also both " in text and text.count(" and ") >= 2
    # Tea and Jazz: 0 and 1, but 0 also likes Fish and Chips. Tea and the Rams: only 2.
    excluded = [q for q in found if q.type == "AND-NOT" and q.text.endswith(" but not Fish and Chips?")]
    assert {("Jazz" in q.text, q.gold) for q in excluded} == {(True, frozenset({1})), (False, frozenset({2}))}


def test_no_question_is_asked_twice_and_the_seed_fixes_them():
    first = limit_plus(PEOPLE, ["Chess"], 50, seed=0)
    assert len({(q.type, q.text) for q in first}) == len(first)
    assert first == limit_plus(PEOPLE, ["Chess"], 50, seed=0)


def test_questions_are_spread_over_the_sizes_of_their_answers():
    # Things t1..t200 are liked by 1..200 people. "or" questions could have up to 400 answers.
    people = {p: {f"t{n}" for n in range(1, 201) if p < n} for p in range(200)}
    chosen = [q for q in limit_plus(people, ["t1"], 20, seed=0) if q.type == "AND-2"]
    per_size = Counter(
        next(i for i, (low, high) in enumerate(SIZES) if low <= len(q.gold) <= high) for q in chosen
    )
    assert per_size == {0: 4, 1: 4, 2: 4, 3: 4, 4: 4}


def test_limit_is_read_with_people_as_documents(tmp_path):
    rows = [{"_id": "Ann Lee", "title": "", "text": "Ann Lee likes Tea and Jazz."}]
    rows += [{"_id": "Bo Ray", "title": "", "text": "Bo Ray likes Tea and Chess."}]
    (tmp_path / "corpus.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "queries.jsonl").write_text(json.dumps({"_id": "q", "text": "Who likes Chess?"}) + "\n")
    found = load_limit(tmp_path, per_type=5, seed=0)
    assert found.texts == ["Ann Lee likes Tea and Jazz.", "Bo Ray likes Tea and Chess."]
    assert found.pools == {"all": (0, 2)}
    assert [q.gold for q in found.questions if q.type == "ONE"] == [{1}]


def write_field(folder, field, paragraphs, queries, correct):
    (folder / field).mkdir()
    rows = [{"id": id, "head": "Methods", "paragraph": text} for id, text in paragraphs.items()]
    (folder / field / "paragraphs.json").write_text(json.dumps(rows))
    asked = {
        id: {"query": text, "type": kind, "constraint_count": count, "has_negation": False}
        for id, (text, kind, count) in queries.items()
    }
    (folder / field / "queries_raw.json").write_text(json.dumps(asked))
    marks = {id: {doc: 1 for doc in docs} for id, docs in correct.items()}
    (folder / field / "qrels_stage1.json").write_text(json.dumps(marks))


def test_prosearch_keeps_its_fields_apart(tmp_path):
    # Both fields call their paragraphs "1" and "2".
    write_field(
        tmp_path, "cells", {"1": "a", "2": "b"}, {"q1": ("Find b.", "reproduction", 3)}, {"q1": ["2"]}
    )
    asked = {"q2": ("What is c?", "input_exploration", 4)}
    write_field(tmp_path, "metals", {"1": "c", "2": "d"}, asked, {"q2": ["1"]})
    found = load_prosearch(tmp_path)
    assert found.texts == ["a", "b", "c", "d"]
    assert found.pools == {"cells": (0, 2), "metals": (2, 4)}
    first, second = found.questions
    assert (first.gold, first.pool, first.type, first.groups) == (
        {1},
        "cells",
        "cells",
        ("3 conditions", "find"),
    )
    assert (second.gold, second.pool, second.groups) == ({2}, "metals", ("4 conditions", "ask"))


def test_a_correct_paragraph_that_is_missing_is_an_error(tmp_path):
    write_field(tmp_path, "cells", {"1": "a"}, {"q1": ("Find b.", "reproduction", 3)}, {"q1": ["2"]})
    with pytest.raises(KeyError):
        load_prosearch(tmp_path)


def test_a_sample_keeps_the_correct_documents_and_renumbers_them():
    texts = [f"text {i}" for i in range(20)]
    asked = [
        Question("q1", "first", "a", frozenset({3}), "a", ()),
        Question("q2", "second", "b", frozenset({15, 17}), "b", ()),
    ]
    small = sample(Collection(texts, asked, {"a": (0, 10), "b": (10, 20)}), n_questions=2, n_docs=8, seed=0)
    assert len(small.texts) == 8
    for q in small.questions:
        first, end = small.pools[q.pool]
        assert all(first <= doc < end for doc in q.gold)
    gold = {q.id: {small.texts[doc] for doc in q.gold} for q in small.questions}
    assert gold == {"q1": {"text 3"}, "q2": {"text 15", "text 17"}}
