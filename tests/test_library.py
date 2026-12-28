"""Tests for the library and the command line (PLAN-7.md), with made-up models and a small folder."""

import socket

import numpy as np
import pytest

from mcr.cli import main
from mcr.engine import Engine
from mcr.library import Library, models_here

WORDS = ["cat", "dog", "bird"]


class Embedder:
    """One vector for each known word."""

    def queries(self, texts, max_tokens):
        return self.documents(texts, None, None)

    def documents(self, texts, max_tokens, texts_per_batch):
        return [np.eye(3, dtype=np.float32)[[WORDS.index(w) for w, _ in self._known(text)]] for text in texts]

    def places(self, text, task, max_tokens):
        return [(start, start + len(word)) for word, start in self._known(text)]

    def _known(self, text):
        return sorted(
            ((w, text.lower().index(w)) for w in WORDS if w in text.lower()), key=lambda pair: pair[1]
        )


class Reranker:
    def score(self, query, texts, *limits):
        return np.array([len(set(query.split()) & set(text.split())) for text in texts], dtype=float)


@pytest.fixture
def library(tmp_path, monkeypatch):
    config = {
        "seed": 0,
        "indexes": {"words": {"max_tokens": 512, "texts_per_batch": 32}},
        "tool": {
            "folder": str(tmp_path / "collections"),
            "search_model": str(tmp_path),
            "reranker": str(tmp_path),
            "published": {"search_model": "published-model"},
            "query_tokens": 128,
            "steps": [1, 2],
            "deep": [3],
            "weight": 0.75,
            "max_doc_tokens": 512,
            "token_budget": 4096,
            "compare_all": 100,
            "links": {"sample": 10, "size": 4, "rounds": 1},
        },
    }
    (tmp_path / "pets").mkdir()
    (tmp_path / "pets" / "a.txt").write_text("My cat sleeps.")
    (tmp_path / "pets" / "b.txt").write_text("A bird flew away.")
    made = Library(config, device="cpu")
    made.embedder = Embedder()
    made.engine = Engine(made.embedder, Reranker(), config["tool"], "cpu")
    monkeypatch.setattr("mcr.cli.Library", lambda config: made)
    monkeypatch.setattr("mcr.cli.load_config", lambda path: config)
    return made, tmp_path / "pets"


def test_a_folder_can_be_added_and_searched_with_marks(library):
    made, folder = library
    made.add(folder, "pets")
    assert made.names() == ["pets"] and made.size("pets") == 2
    steps = list(made.search("pets", "a cat", show=1))
    assert [step["last"] for step in steps] == [False, False, True]
    best = steps[0]["results"][0]
    assert (best["title"], best["file"], best["place"]) == ("a", "a.txt", "line 1")
    assert best["pieces"] == [("My ", None), ("cat", "cat"), (" sleeps.", None)]


def test_a_changed_collection_is_read_again(library):
    made, folder = library
    made.add(folder, "pets")
    assert len(made.open("pets")) == 2
    (folder / "c.txt").write_text("A dog.")
    made.add(folder, "pets")
    assert len(made.open("pets")) == 3


@pytest.mark.parametrize("name", ["../elsewhere", "", "a/b", "quest", ".hidden"])
def test_bad_names_are_refused(library, name):
    made, folder = library
    with pytest.raises(ValueError, match="name"):
        made.add(folder, name)


def test_the_command_line_adds_lists_and_searches(library, capsys):
    _, folder = library
    (folder / "photo.png").write_bytes(b"x")
    main(["add", str(folder), "--name", "pets"])
    shown = capsys.readouterr().out
    assert "2 new files" in shown and "photo.png: not text, Markdown or PDF" in shown
    main(["list"])
    assert capsys.readouterr().out == "pets: 2 passages\n"
    main(["search", "a cat", "--in", "pets", "--show", "1"])
    shown = capsys.readouterr()
    assert "1. a - a.txt - line 1" in shown.out and "My cat sleeps." in shown.out and "b.txt" not in shown.out
    assert "first list after" in shown.err


def test_a_big_collection_without_links_is_not_finished(library):
    made, folder = library
    made.add(folder, "pets")
    made.how["compare_all"] = 1  # as if the import had stopped before the links were built
    with pytest.raises(ValueError, match="not finished"):
        made.open("pets")


def test_warming_up_uses_every_part_of_a_search(library, monkeypatch):
    made, folder = library
    made.add(folder, "pets")
    used = []
    monkeypatch.setattr(made.engine, "search", lambda collection, words: used.append(len(collection)) or [])
    made.warm_up()
    assert used == [2]


def test_warming_up_without_collections_is_fine(library):
    library[0].warm_up()


def test_an_unknown_collection_gives_a_plain_message(library):
    with pytest.raises(SystemExit, match='no finished collection "cars"'):
        main(["search", "a cat", "--in", "cars"])


def test_a_port_that_is_in_use_gives_a_plain_message(library):
    taken = socket.create_server(("127.0.0.1", 0))
    with taken, pytest.raises(SystemExit, match="mcr: .*in use"):
        main(["serve", "--port", str(taken.getsockname()[1])])


def test_a_deep_search_reads_more_and_shows_more(library, capsys):
    made, folder = library
    for i in range(12):
        (folder / f"more-{i}.txt").write_text(f"Text {i} without a pet.\n\nA dog.")
    made.add(folder, "pets")
    assert [step["more"] for step in made.search("pets", "a cat", show=1)][-1] is True
    deep = list(made.search("pets", "a cat", show=1, deep=True))
    assert [step["name"] for step in deep] == ["first", "read 1", "read 2", "read 3"]
    assert (deep[-1]["last"], deep[-1]["more"]) == (True, False)
    main(["search", "a cat", "--in", "pets", "--deep"])
    shown = capsys.readouterr()
    assert "  3. " in shown.out and "read 3 passages after" in shown.err


def test_quick_and_deep_do_not_go_together(library, capsys):
    with pytest.raises(SystemExit):
        main(["search", "a cat", "--in", "pets", "--quick", "--deep"])
    assert "not allowed with" in capsys.readouterr().err


def test_a_deep_search_shows_a_hundred_results_unless_told_otherwise(library, monkeypatch):
    made, folder = library
    made.add(folder, "pets")
    asked = []

    def search(name, words, show, deep=False):
        asked.append((show, deep))
        return iter([{"name": "first", "seconds": 0.0, "last": True, "more": False, "results": []}])

    monkeypatch.setattr(made, "search", search)
    for extra in ([], ["--deep"], ["--deep", "--show", "5"]):
        main(["search", "a cat", "--in", "pets", *extra])
    assert asked == [(10, False), (100, True), (5, True)]


def test_the_trained_models_are_used_only_if_both_are_here(tmp_path):
    published = {"search_model": "maker/search", "search_revision": "1", "reranker": "maker/reader"}
    ours = {"search_model": str(tmp_path / "search"), "reranker": str(tmp_path / "reader")}
    how = ours | {"weight": 0.75, "published": published}
    (tmp_path / "search").mkdir()
    assert models_here(how) == how | published
    (tmp_path / "reader").mkdir()
    assert models_here(how) == how


def test_the_published_models_are_named_before_they_are_loaded(library, capsys):
    made, folder = library
    main(["add", str(folder), "--name", "pets"])
    assert "published" not in capsys.readouterr().err
    made.how["published"] = {"search_model": made.how["search_model"]}
    main(["add", str(folder), "--name", "pets"])
    assert "published models" in capsys.readouterr().err


def test_importing_without_the_stored_vectors_gives_a_plain_message(library, tmp_path):
    library[0].how["indexes"] = {"quest": str(tmp_path / "nothing")}
    with pytest.raises(SystemExit, match="the experiments"):
        main(["import", "quest"])


@pytest.mark.parametrize("here", [True, False])
def test_a_model_on_this_computer_is_loaded_without_asking_the_network(here):
    from mcr.models import from_here_first  # slow to load

    asked = []

    def load(local_files_only):
        asked.append("this computer" if local_files_only else "network")
        if local_files_only and not here:
            raise OSError("not in the cached files")
        return "model"

    assert from_here_first(load) == "model"
    assert asked == (["this computer"] if here else ["this computer", "network"])
