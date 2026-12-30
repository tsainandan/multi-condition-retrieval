"""The reader: a small attention network over stored word vectors. Small enough for the processor."""

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from mcr.reader import Reader, ReaderTrainer, pad, read_documents
from mcr.words import search_words

SIZE = 16


class Stored:
    """Stands in for mcr.fast.Vectors, but in memory."""

    def __init__(self, documents):
        self.documents = documents
        self.count = np.array([len(d) for d in documents])

    def read(self, places):
        return [self.documents[place] for place in places]


def unit(rng, *shape):
    found = rng.normal(size=shape).astype(np.float32)
    return found / np.linalg.norm(found, axis=-1, keepdims=True)


@pytest.fixture
def world():
    rng = np.random.default_rng(0)
    documents = [unit(rng, n, SIZE).astype(np.float16) for n in rng.integers(1, 9, 40)]
    searches = [unit(rng, n, SIZE) for n in (3, 5, 2)]
    return searches, documents


def stirred(looks=2):
    """A reader whose learned part is no longer zero."""
    torch.manual_seed(0)
    reader = Reader(looks, size=SIZE, heads=2).eval()
    torch.nn.init.normal_(reader.learned.weight)
    return reader


def test_pad_marks_what_is_real():
    padded, real = pad([np.ones((1, 2)), np.ones((3, 2))], "cpu")
    assert padded.shape == (2, 3, 2)
    assert real.tolist() == [[True, False, False], [True, True, True]]
    assert padded[0, 1:].abs().sum() == 0


def test_an_untrained_reader_gives_todays_results(world):
    searches, documents = world
    doc_of_vector = np.repeat(np.arange(40), [len(d) for d in documents])
    ids, scores = search_words(searches, np.concatenate(documents), doc_of_vector, 10, 1000, "cpu")
    found = read_documents(
        {"new": Reader(2, SIZE, 2).eval()}, searches, Stored(documents), range(40), 10, "cpu"
    )
    assert found["new"][0].tolist() == ids.tolist()
    # Today's score is a sum over the words of the search. The reader starts from the average.
    average = scores / torch.tensor([3, 5, 2])[:, None]
    assert torch.allclose(found["new"][1] / 100, average, atol=1e-4)


def test_todays_score_is_also_given_next_to_the_readers(world):
    searches, documents = world
    found = read_documents({"new": stirred()}, searches, Stored(documents), range(40), 10, "cpu")
    plain = read_documents(
        {"new": Reader(1, SIZE, 2).eval()}, searches, Stored(documents), range(40), 10, "cpu"
    )
    assert found["today"][0].tolist() == plain["new"][0].tolist()
    assert found["new"][0].tolist() != plain["new"][0].tolist()


def test_a_score_doesnt_depend_on_what_is_read_with_it(world):
    searches, documents = world
    reader = stirred()

    def score(some, docs):
        with torch.inference_mode():
            return reader(*pad(some, "cpu"), *pad([d.astype(np.float32) for d in docs], "cpu"))[0]

    together = score(searches, documents)
    for s in range(3):
        for d in (0, 7, 23):
            alone = score([searches[s]], [documents[d]])
            assert alone.item() == pytest.approx(together[s, d].item(), abs=1e-2)


def test_reading_in_small_pieces_changes_nothing(world):
    searches, documents = world
    readers = {"new": stirred()}
    whole = read_documents(readers, searches, Stored(documents), range(40), 40, "cpu")
    pieces = read_documents(
        readers, searches, Stored(documents), range(40), 40, "cpu", budget=12, at_once=7, together=2
    )
    assert pieces["new"][0].tolist() == whole["new"][0].tolist()
    assert torch.allclose(pieces["new"][1], whole["new"][1], atol=1e-2)


def test_only_the_given_documents_are_read(world):
    searches, documents = world
    found = read_documents({"new": stirred()}, searches, Stored(documents), [4, 9, 30], 40, "cpu")
    assert all(sorted(row) == [4, 9, 30] for row in found["new"][0].tolist())


def test_it_learns_not_which_adding_up_matches_cannot():
    """A search is one word for the wanted fact and one for the unwanted fact, with a marker added to it.

    Every document has the wanted fact. The correct ones lack the unwanted one.
    """
    rng = np.random.default_rng(1)
    facts, marker = torch.from_numpy(unit(rng, 12, SIZE)), torch.from_numpy(unit(rng, SIZE))

    def batch():
        asked, has = [], np.zeros((32, 12), dtype=bool)
        for s in range(8):
            wanted, unwanted, *others = rng.permutation(12)
            asked.append((wanted, unwanted))
            for i in range(4):
                has[4 * s + i, [wanted, *others[:3]] if i < 2 else [wanted, unwanted, *others[:2]]] = True
        words = torch.stack(
            [torch.stack([facts[w], F.normalize(facts[u] + marker, dim=0)]) for w, u in asked]
        )
        documents = torch.stack([facts[np.flatnonzero(own)] for own in has])
        correct = torch.from_numpy(np.stack([has[:, w] & ~has[:, u] for w, u in asked]))
        return words, torch.ones(8, 2, dtype=bool), documents, torch.ones(32, 4, dtype=bool), correct

    def right_order(reader):
        """How often a correct document beats a wrong one of the same search."""
        wins = []
        with torch.inference_mode():
            for _ in range(20):
                words, real, stored, kept, _ = batch()
                for which in (0, 1):
                    scores = reader.eval()(words, real, stored, kept)[which]
                    own = torch.stack([scores[s, 4 * s : 4 * s + 4] for s in range(8)])
                    wins.append((own[:, :2, None] > own[:, None, 2:]).float().mean().item())
        return np.mean(wins[::2]), np.mean(wins[1::2])  # the reader, and adding up matches

    torch.manual_seed(0)
    trainer = ReaderTrainer({"two": Reader(2, SIZE, 2, scale=10)}, rate=3e-3, steps=300)
    losses = [trainer.step(*batch())["two"] for _ in range(300)]
    reader, adding_up = right_order(trainer.readers["two"])
    assert np.mean(losses[-20:]) < np.mean(losses[:20]) / 2
    assert adding_up < 0.5  # it prefers documents that have the unwanted fact
    assert reader > 0.9


def test_training_continues_where_it_stopped(tmp_path):
    rng = np.random.default_rng(2)

    def batch(seed):
        rng = np.random.default_rng(seed)
        words, stored = (torch.from_numpy(unit(rng, *shape)) for shape in ((2, 3, SIZE), (6, 4, SIZE)))
        real, kept = torch.ones(2, 3, dtype=torch.bool), torch.ones(6, 4, dtype=torch.bool)
        return words, real, stored, kept, torch.tensor([[True, True] + [False] * 4, [False] * 4 + [True] * 2])

    def fresh():
        torch.manual_seed(int(rng.integers(100)))
        torch.manual_seed(5)
        return ReaderTrainer({"one": Reader(1, SIZE, 2, dropout=0)}, rate=1e-3, steps=6)

    whole = fresh()
    losses = [whole.step(*batch(i))["one"] for i in range(6)]
    first = fresh()
    [first.step(*batch(i)) for i in range(3)]
    first.save_state(tmp_path / "state.pt", done=3)
    second = fresh()
    assert second.load_state(tmp_path / "state.pt")["done"] == 3
    assert [second.step(*batch(i))["one"] for i in range(3, 6)] == pytest.approx(losses[3:], rel=1e-4)


def test_a_saved_reader_gives_the_same_scores(world, tmp_path):
    searches, documents = world
    reader = stirred(looks=1)
    reader.save(tmp_path / "reader.pt")
    again = Reader.load(tmp_path / "reader.pt", "cpu")
    first, second = (
        read_documents({"new": r}, searches, Stored(documents), range(40), 5, "cpu") for r in (reader, again)
    )
    assert first["new"][1].tolist() == second["new"][1].tolist()


def test_reading_without_a_reader_is_refused(world):
    searches, documents = world
    with pytest.raises(ValueError, match="no reader"):
        read_documents({}, searches, Stored(documents), range(40), 5, "cpu")
