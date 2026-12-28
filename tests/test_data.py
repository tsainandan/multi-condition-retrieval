import json

import pytest

from mcr.data import (
    Documents,
    gold_numbers,
    load_conditions,
    load_extra,
    load_queries,
    pilot_sample,
    sha256_of,
)


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def query_row(query, original, docs, template, evidence=None):
    return {
        "query": query,
        "original_query": original,
        "docs": docs,
        "metadata": {"template": template, "evidence_ratings": evidence, "domain": "films"},
    }


@pytest.fixture
def quest_dir(tmp_path):
    write_jsonl(
        tmp_path / "documents.jsonl",
        [
            {"title": "Alpha", "text": "first text"},
            {"title": "Beta", "text": "beta – text"},
            {"title": "Alpha", "text": "second text"},
            {"title": "Gamma", "text": "gamma text"},
        ],
    )
    write_jsonl(
        tmp_path / "train.jsonl",
        [
            query_row(
                "films both x and y",
                "<mark>X films</mark> that are also <mark>Y films</mark>",
                ["Alpha", "Missing title"],
                "_ that are also _",
                {"Alpha": ["Complete", "Complete", "Partial"], "Missing title": ["Partial"]},
            ),
            query_row("z films", "<mark>Z films</mark>", ["Beta"], "_"),
            query_row("x or y", "<mark>X</mark> or <mark>Y</mark>", ["Beta"], "_ or _"),
            query_row("x not y", "<mark>X</mark> that are not <mark>Y</mark>", ["Beta"], "_ that are not _"),
            query_row(
                "all three",
                "<mark>X</mark> that are also both <mark>Y</mark> and <mark>Z</mark>",
                ["Beta"],
                "_ that are also both _ and _",
            ),
        ],
    )
    write_jsonl(tmp_path / "val.jsonl", [query_row("w", "<mark>W</mark>", ["Gamma"], "_")])
    write_jsonl(tmp_path / "test.jsonl", [query_row("t", "<mark>T</mark>", ["Gamma"], "_")])
    return tmp_path


def test_documents_with_the_same_title_are_merged(quest_dir):
    docs = Documents(quest_dir / "documents.jsonl")
    assert docs.titles == ["Alpha", "Beta", "Gamma"]
    assert docs.text(0) == "first text\nsecond text"
    assert docs.text(1) == "beta – text"


def test_a_subset_is_renumbered_from_zero(quest_dir):
    docs = Documents(quest_dir / "documents.jsonl").subset([1, 2])
    assert docs.titles == ["Beta", "Gamma"]
    assert docs.text(1) == "gamma text"
    assert len(docs) == 2


def test_query_fields_are_read_from_the_marked_query(quest_dir):
    query = load_queries(quest_dir, "train")[0]
    assert query.id == "train-0"
    assert query.text == "films both x and y"
    assert query.original == "X films that are also Y films"
    assert query.conditions == ("X films", "Y films")
    assert query.gold == ("Alpha", "Missing title")


def test_complete_evidence_needs_a_majority_of_annotators(quest_dir):
    assert load_queries(quest_dir, "train")[0].gold_complete == ("Alpha",)


def test_query_types(quest_dir):
    assert [q.type for q in load_queries(quest_dir, "train")] == ["AND-2", "ONE", "OR", "NOT", "AND-3"]


def test_development_set_is_train_plus_validation(quest_dir):
    assert [q.id for q in load_queries(quest_dir, "dev")] == [f"train-{i}" for i in range(5)] + ["val-0"]


def test_test_set_is_blocked_unless_asked_for_explicitly(quest_dir):
    with pytest.raises(PermissionError, match="--final"):
        load_queries(quest_dir, "test")
    assert load_queries(quest_dir, "test", final=True)[0].id == "test-0"


def test_pilot_keeps_every_correct_document_and_only_and_queries(quest_dir):
    docs = Documents(quest_dir / "documents.jsonl")
    queries = load_queries(quest_dir, "train")
    chosen, keep = pilot_sample(docs, queries, n_queries=2, n_docs=3, seed=0)
    assert {q.type for q in chosen} == {"AND-2", "AND-3"}
    assert keep == sorted(keep) and len(set(keep)) == 3
    assert {0, 1} <= set(keep)  # Alpha and Beta are correct for the two AND queries


def test_file_hash(tmp_path):
    path = tmp_path / "x"
    path.write_bytes(b"abc")
    assert sha256_of(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_correct_titles_become_document_numbers_and_missing_ones_stay_as_misses(quest_dir):
    query = load_queries(quest_dir, "train")[0]
    gold = gold_numbers(query.gold, {"Alpha": 0, "Beta": 1})
    assert len(gold) == 2 and 0 in gold  # "Missing title" keeps its place in the count ...
    assert min(gold) < 0  # ... but can never match a real document


def test_queries_without_correct_documents_are_dropped_but_ids_stay_stable(tmp_path):
    # QUEST has 10 of these in its training file. They can't be scored.
    row = query_row("nothing fits", "<mark>N</mark>", [], "_")
    write_jsonl(tmp_path / "train.jsonl", [row, query_row("z", "<mark>Z</mark>", ["Beta"], "_")])
    assert [q.id for q in load_queries(tmp_path, "train")] == ["train-1"]


def test_extra_searches_leave_out_those_of_the_training_queries(quest_dir):
    row = query_row("films both x and y", "<mark>X films</mark>", ["Alpha"], "_")
    extra = {"query": "Films set in Oslo", "original_query": None, "docs": ["Alpha", "Gamma"], "metadata": {}}
    write_jsonl(quest_dir / "train_aug.jsonl", [row, extra])
    (only,) = load_extra(quest_dir)
    assert (only.id, only.text, only.type) == ("extra-1", "Films set in Oslo", "ONE")
    assert only.conditions == ("Films set in Oslo",)
    assert only.gold == ("Alpha", "Gamma")


def test_only_the_names_of_the_conditions_are_read_from_the_test_queries(quest_dir):
    assert load_conditions(quest_dir, "test") == {"T"}
    assert load_conditions(quest_dir, "train") == {"X films", "Y films", "Z films", "X", "Y", "Z"}
