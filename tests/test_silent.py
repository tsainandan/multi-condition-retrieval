"""Silent vectors (PLAN-16.md): deleting words, making exercises, and searching with the extra vectors."""

import numpy as np
import pytest
import torch

from mcr.models import WordEmbedder
from mcr.reader import pad
from mcr.silent import (
    SilentEmbedder,
    SilentTrainer,
    add_slots,
    count_terms,
    exercise,
    finding_loss,
    read_both,
    root,
    roots,
    terms,
    weigh_terms,
    without,
)
from mcr.words import search_words

SIZE = 8


def test_forms_of_a_name_share_a_root():
    for one, other in (
        ("Kenya", "Kenyan"),
        ("Africa", "African"),
        ("Italy", "Italian"),
        ("Japan", "Japanese"),
    ):
        assert root(one) == root(other), one
    assert root("novels") == root("novel")
    assert root("Kenya") != root("Korea")


def test_years_and_decades_stay_apart():
    assert root("1990") != root("1990s")


def test_deleting_takes_every_form_and_leaves_the_rest():
    text = "Kenya lily\nA Kenyan plant, found in Kenya's hills."
    assert without(text, {root("Kenya")}).split() == ["lily", "A", "plant,", "found", "in", "'s", "hills."]
    assert root("Kenya") not in roots(without(text, {root("Kenya")}))


def test_terms_are_names_and_single_words_without_filler():
    found = terms("Lily\nHowever, the lily grows in East Africa and in Kenya.")
    assert found[(root("East"), root("Africa"))] == "East Africa"
    assert found[(root("Kenya"),)] == "Kenya"
    assert found[(root("lily"),)].lower() == "lily"
    assert not any("the" in key or "howev" in key or "however" in key for key in found)


def test_a_name_ends_at_a_line_and_leaves_out_small_words():
    found = terms("Lily\nBank of England opened. Kenya and Norway met.")
    assert found[(root("Bank"), root("England"))] == "Bank of England"
    assert not any(len(key) > 1 and key != (root("Bank"), root("England")) for key in found)


def test_a_term_counts_once_per_document():
    counts = count_terms(["Lily lily lily", "A lily and a rose"])
    assert counts[(root("lily"),)] == 2 and counts[(root("rose"),)] == 1


def test_words_of_the_group_weigh_more_than_words_found_everywhere():
    group = [
        terms(t) for t in ("thriller became known", "thriller became", "thriller comedy", "drama became")
    ]
    counts = {(root("thriller"),): 10, (root("became"),): 750, (root("comedy"),): 30, (root("known"),): 2}
    weights = weigh_terms(0, group, counts, 1000, least=5)
    assert weights[(root("thriller"),)] > 0
    assert (root("became"),) not in weights  # three quarters say it here, and everywhere
    assert (root("known"),) not in weights  # too rare to learn


def test_a_word_that_no_other_document_of_the_group_says_is_left_alone():
    group = [terms("thriller lions"), terms("thriller zebras"), terms("comedy zebras")]
    counts = {key: 10 for own in group for key in own}
    assert list(weigh_terms(0, group, counts, 1000, least=5)) == [(root("thriller"),)]


def test_a_word_that_the_whole_group_says_is_left_alone():
    group = [terms("thriller film"), terms("thriller film"), terms("comedy film")]
    counts = {key: 10 for own in group for key in own}
    assert list(weigh_terms(0, group, counts, 1000, least=5)) == [(root("thriller"),)]


@pytest.fixture
def group():
    texts = [
        "Lily\nA thriller from Kenya with lions.",
        "Rose\nA thriller from Kenya with zebras.",
        "Tulip\nA comedy from Norway with lions.",
        "Daisy\nA comedy from Norway with zebras.",
    ]
    counts = {key: 10 for text in texts for key in terms(text)}
    return texts, counts


def test_an_exercise_hides_what_its_searches_ask_for(group):
    texts, counts = group
    for seed in range(20):
        made = exercise(0, texts, counts, 1000, np.random.default_rng(seed), least=5, gaps=3, said=2)
        assert 1 <= len(made.searches) <= 3
        left = roots(made.text)
        for search in made.searches:
            assert not set(search.key) & left  # the deleted words are gone
            assert set(search.key) <= roots(texts[0])  # and were there
            assert search.gap in search.text
            assert roots(search.text) - set(search.key) - {root("and")} <= left  # the others are still said


def test_an_exercise_without_deleting_keeps_the_text(group):
    texts, counts = group
    made = exercise(0, texts, counts, 1000, np.random.default_rng(0), least=5, gaps=3, said=2, delete=False)
    assert made.text == texts[0] and made.searches


def test_a_document_without_usable_words_gives_no_exercise():
    assert exercise(0, ["the and"], {}, 1000, np.random.default_rng(0), least=5, gaps=3, said=2) is None


def test_slots_go_right_after_the_marker():
    inputs = {
        "input_ids": torch.tensor([[1, 2, 7, 3], [1, 2, 3, 0]]),
        "attention_mask": torch.tensor([[1] * 4, [1, 1, 1, 0]]),
    }
    found = add_slots(inputs, torch.tensor([90, 91]))
    assert found["input_ids"].tolist() == [[1, 2, 90, 91, 7, 3], [1, 2, 90, 91, 3, 0]]
    assert found["attention_mask"].tolist() == [[1] * 6, [1] * 5 + [0]]


def test_loss_ignores_documents_that_really_say_it():
    scores = torch.tensor([[1.0, 5.0, 0.0]])
    own, says = torch.tensor([0]), torch.tensor([[True, True, False]])
    ignoring = finding_loss(scores, own, says, 1.0)
    assert ignoring == pytest.approx(np.log(1 + np.exp(-1.0)), abs=1e-5)  # only document 2 competes
    strict = finding_loss(scores, own, torch.tensor([[True, False, False]]), 1.0)
    assert strict > ignoring


class Stored:
    def __init__(self, documents):
        self.documents = documents

    def read(self, places):
        return [self.documents[place] for place in places]


def unit(rng, *shape):
    found = rng.normal(size=shape).astype(np.float32)
    return found / np.linalg.norm(found, axis=-1, keepdims=True)


def test_reading_both_equals_a_search_in_the_joined_vectors():
    rng = np.random.default_rng(0)
    documents = [unit(rng, n, SIZE).astype(np.float16) for n in rng.integers(1, 9, 30)]
    silent = unit(rng, 30, 3, SIZE).astype(np.float16)
    searches = [unit(rng, n, SIZE) for n in (3, 5, 2)]
    places = np.arange(4, 30)

    def by_search_words(arrays):
        doc = np.repeat(places, [len(a) for a in arrays])
        ids, scores = search_words(searches, np.concatenate(arrays), doc, 30, 1000, "cpu")
        whole = torch.full((3, 30), torch.nan)
        return whole.scatter_(1, ids, scores)[:, 4:]

    plain = by_search_words([documents[p] for p in places])
    joined = by_search_words([np.concatenate([documents[p], silent[p]]) for p in places])
    found = list(read_both(searches, Stored(documents), silent[places], places, "cpu", at_once=7, block=20))
    assert np.concatenate([part[0] for part in found]).tolist() == places.tolist()
    assert torch.allclose(torch.cat([part[1] for part in found], 1), plain, atol=1e-4)
    assert torch.allclose(torch.cat([part[2] for part in found], 1), joined, atol=1e-4)
    assert (joined >= plain - 1e-5).all() and (joined > plain + 1e-3).any()


LATEON = {"name": "lightonai/LateOn", "revision": "62911e105059585d244384c7d17826e35f669c17"}


@pytest.mark.models
def test_silent_vectors_of_the_real_model():
    embedder = SilentEmbedder(**LATEON, count=16, device="cuda", max_tokens=64)
    embedder.start_slots(0)
    texts = ["Lily\nA plant.", "Rose\n" + "A shrub from the hills of Kenya. " * 30]
    together = embedder.documents(texts, 2)
    assert [vectors.shape for vectors in together] == [(16, 128), (16, 128)]
    assert np.allclose(np.linalg.norm(together[0], axis=1), 1, atol=1e-3)
    alone = embedder.documents(texts[:1], 1)[0]
    assert (alone * together[0]).sum(1).min() > 0.99  # what is read with it hardly matters
    alike = (together[0] @ together[0].T)[~np.eye(16, dtype=bool)]
    assert 0.9 < alike.mean() < 0.999  # before training they are almost the same, but not quite


@pytest.mark.models
def test_training_teaches_a_document_its_deleted_word():
    texts = ["Lily\nA plant.", "Heron\nA bird.", "Trout\nA fish."]
    plain = WordEmbedder(**LATEON, device="cuda")
    embedder = SilentEmbedder(**LATEON, count=16, device="cuda", max_tokens=64, dtype=torch.float32)
    embedder.start_slots(0)
    trainer = SilentTrainer(embedder, 2e-5, 20, 0.001, 8192)
    asked = pad(plain.queries(["Kenya", "Norway", "Japan"]), "cuda")
    spoken = pad(plain.documents(texts, 64, 32), "cuda")
    own, says = torch.arange(3).cuda(), torch.eye(3, dtype=torch.bool).cuda()
    losses = [sum(trainer.step(texts, *spoken, *asked, *asked, own, says)) for _ in range(20)]
    assert losses[-1] < losses[0] / 4
