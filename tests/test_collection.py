"""Tests for a collection on disk (PLAN-7.md)."""

import numpy as np
import pytest

from mcr.collection import Collection, connect, import_index, update_folder

DOCS = [
    {"title": "Cats", "place": "", "text": "Cats sleep."},
    {"title": "Dogs", "place": "part 2", "text": "Dogs bark."},
    {"title": "", "place": "", "text": "Birds sing."},
]


@pytest.fixture
def index(tmp_path):
    folder = tmp_path / "index"
    folder.mkdir()
    np.save(folder / "vectors.npy", np.arange(5 * 4, dtype=np.float16).reshape(5, 4))
    np.save(folder / "docs.npy", np.array([0, 0, 1, 2, 2], dtype=np.int32))
    (folder / "settings.json").write_text('{"model": {"name": "our-model"}, "n_docs": 3}')
    return folder


def test_an_imported_index_keeps_texts_and_vectors_together(index, tmp_path):
    import_index(tmp_path / "pets", DOCS, index, model="our-model", reads_title=True)
    pets = Collection(tmp_path / "pets", "our-model", "cpu")
    assert len(pets) == 3
    assert pets.texts([1, 0]) == ["Dogs\nDogs bark.", "Cats\nCats sleep."]
    assert pets.passages([1])[0] == {"title": "Dogs", "place": "part 2", "text": "Dogs bark.", "file": ""}
    assert [len(v) for v in pets.vectors.read([0, 1, 2])] == [2, 1, 2]
    assert pets.links is None
    assert pets.keywords.search("dogs", 5).tolist() == [1]


def test_models_only_read_the_title_where_they_should(index, tmp_path):
    import_index(tmp_path / "pets", DOCS, index, model="our-model", reads_title=False)
    assert Collection(tmp_path / "pets", "our-model", "cpu").texts([1]) == ["Dogs bark."]


def test_an_index_of_another_model_is_refused(index, tmp_path):
    with pytest.raises(ValueError, match="other-model"):
        import_index(tmp_path / "pets", DOCS, index, model="other-model", reads_title=True)
    import_index(tmp_path / "pets", DOCS, index, model="our-model", reads_title=True)
    with pytest.raises(ValueError, match="our-model"):
        Collection(tmp_path / "pets", "other-model", "cpu")


def test_texts_that_do_not_match_the_index_are_refused(index, tmp_path):
    with pytest.raises(ValueError, match="2 documents"):
        import_index(tmp_path / "pets", DOCS[:2], index, model="our-model", reads_title=True)
    assert not (tmp_path / "pets").exists()  # nothing half-finished is left to be searched


def test_a_folder_that_is_not_a_collection_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="nothing"):
        Collection(tmp_path / "nothing", "our-model", "cpu")


WORDS = ["cat", "dog", "bird", "fish"]
LINKS = {"sample": 10, "size": 4, "rounds": 1, "seed": 0, "device": "cpu"}


class FakeEmbedder:
    """One vector for each known word in a text. Counts the texts it was given."""

    def __init__(self):
        self.seen = []

    def __call__(self, texts):
        self.seen += texts
        return [
            np.eye(4, dtype=np.float32)[[i for i, w in enumerate(WORDS) if w in text.lower()]]
            for text in texts
        ]


@pytest.fixture
def notes(tmp_path):
    folder = tmp_path / "notes"
    folder.mkdir()
    for name, text in (("a", "A cat."), ("b", "A dog and a bird."), ("c", "A fish.")):
        (folder / f"{name}.txt").write_text(text)
    return folder


def update(notes, embed, compare_all=100):
    return update_folder(notes.parent / "made", notes, embed, "our-model", compare_all, LINKS)


def opened(notes):
    return Collection(notes.parent / "made", "our-model", "cpu")


def files_of(collection):
    return [p["file"] for p in collection.passages(range(len(collection)))]


def test_a_folder_becomes_a_collection(notes):
    embed = FakeEmbedder()
    report = update(notes, embed)
    made = opened(notes)
    assert (report["new"], report["removed"], report["skipped"]) == (3, 0, {})
    assert files_of(made) == ["a.txt", "b.txt", "c.txt"]
    assert embed.seen == ["a\nA cat.", "b\nA dog and a bird.", "c\nA fish."] == made.texts([0, 1, 2])
    assert [len(v) for v in made.vectors.read([0, 1, 2])] == [1, 2, 1]
    assert made.keywords.search("bird", 5).tolist() == [1]


def test_only_new_and_changed_files_are_read_again(notes):
    update(notes, FakeEmbedder())
    (notes / "a.txt").unlink()
    (notes / "b.txt").write_text("Now only a very big dog.")
    (notes / "d.txt").write_text("Another cat.")
    embed = FakeEmbedder()
    report = update(notes, embed)
    made = opened(notes)
    assert (report["new"], report["changed"], report["removed"]) == (1, 1, 1)
    assert sorted(embed.seen) == ["b\nNow only a very big dog.", "d\nAnother cat."]
    assert files_of(made) == ["c.txt", "b.txt", "d.txt"]
    np.testing.assert_array_equal(made.vectors.read([2])[0], np.eye(4)[[0]])
    assert made.keywords.search("bird", 5).tolist() == []
    assert made.keywords.search("cat", 5).tolist() == [2]


def test_nothing_changes_without_changes(notes):
    update(notes, FakeEmbedder())
    embed = FakeEmbedder()
    report = update(notes, embed)
    assert embed.seen == [] and (report["new"], report["changed"], report["removed"]) == (0, 0, 0)


def test_files_that_cannot_be_read_are_reported_and_the_rest_works(notes):
    (notes / "empty.txt").write_text("")
    (notes / "photo.jpg").write_bytes(b"x")
    report = update(notes, FakeEmbedder())
    assert report["skipped"] == {"empty.txt": "no text in it", "photo.jpg": "not text, Markdown or PDF"}
    assert len(opened(notes)) == 3


def test_a_file_that_became_unreadable_is_no_longer_found(notes):
    update(notes, FakeEmbedder())
    (notes / "a.txt").write_bytes(b"\0\0\0")
    assert update(notes, FakeEmbedder())["skipped"] == {"a.txt": "not text"}
    assert files_of(opened(notes)) == ["b.txt", "c.txt"]


def test_a_stopped_update_is_not_searched_and_continues(notes):
    update(notes, FakeEmbedder())
    (notes / "d.txt").write_text("Another cat.")

    def stop(texts):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        update(notes, stop)
    with pytest.raises(FileNotFoundError, match="made"):
        opened(notes)
    embed = FakeEmbedder()
    update(notes, embed)
    assert embed.seen == ["d\nAnother cat."]
    assert len(opened(notes)) == 4


def test_links_follow_the_changes_of_a_big_folder(notes):
    update(notes, FakeEmbedder(), compare_all=2)
    points = np.load(notes.parent / "made" / "links" / "points.npy")
    (notes / "a.txt").unlink()
    (notes / "d.txt").write_text("Another cat.")
    update(notes, FakeEmbedder(), compare_all=2)
    made = opened(notes)
    assert files_of(made) == ["b.txt", "c.txt", "d.txt"]
    np.testing.assert_array_equal(np.load(notes.parent / "made" / "links" / "points.npy"), points)
    assert sorted(set(made.links.doc_of_link.tolist())) == [0, 1, 2]
    assert made.links.search(np.eye(4)[[0]], 1).tolist() == [2]  # the new file about a cat


def test_the_number_of_a_removed_passage_is_never_used_again(notes):
    update(notes, FakeEmbedder())
    (notes / "c.txt").unlink()
    update(notes, FakeEmbedder())
    (notes / "d.txt").write_text("Another cat.")
    update(notes, FakeEmbedder())
    with connect(notes.parent / "made") as db:
        assert [id for (id,) in db.execute("SELECT id FROM passages ORDER BY id")] == [1, 2, 4]


def test_a_collection_of_one_folder_is_not_mixed_with_another(notes, tmp_path):
    update(notes, FakeEmbedder())
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(ValueError, match="notes"):
        update_folder(tmp_path / "made", other, FakeEmbedder(), "our-model", 100, LINKS)
    with pytest.raises(FileNotFoundError, match="missing"):
        update_folder(tmp_path / "new", tmp_path / "missing", FakeEmbedder(), "our-model", 100, LINKS)


def test_a_first_build_stopped_after_storing_the_vectors_continues(notes, monkeypatch):
    def stop(*args):
        raise KeyboardInterrupt

    with monkeypatch.context() as broken, pytest.raises(KeyboardInterrupt):
        broken.setattr("mcr.collection.write_keywords", stop)
        update(notes, FakeEmbedder())
    embed = FakeEmbedder()
    update(notes, embed)
    assert embed.seen == []
    assert [v.shape for v in opened(notes).vectors.read([0, 1, 2])] == [(1, 4), (2, 4), (1, 4)]


def test_a_folder_without_readable_files_gives_an_empty_collection(tmp_path):
    (tmp_path / "notes").mkdir()
    update(tmp_path / "notes", FakeEmbedder())
    made = opened(tmp_path / "notes")
    assert len(made) == 0 and made.keywords.search("cat", 5).tolist() == []
