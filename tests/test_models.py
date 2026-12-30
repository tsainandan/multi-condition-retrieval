"""Checks with the real models on the GPU. They need the downloads: uv run pytest -m models"""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
import torch

from mcr.config import load_config
from mcr.models import Embedder, PairReranker, PairTrainer, Reranker, WordEmbedder, WordTrainer
from mcr.reader import JointTrainer, Reader

pytestmark = pytest.mark.models
CONFIG = load_config("configs/pilot.yaml")
SPAIN = "The film is set in Spain and was released in 1997."
PASTA = "Boil the pasta for nine minutes, then drain it."


@pytest.fixture(scope="module", params=["main", "check", "dense"])
def embedder(request):
    return Embedder(**CONFIG["models"][request.param], device="cuda")


def test_our_batching_matches_the_library(embedder):
    texts = [embedder.document("Title", text) for text in [SPAIN, PASTA, SPAIN * 60]]
    ours = embedder.encode(texts, max_tokens=512, token_budget=2048)
    embedder.model.max_seq_length = 512
    theirs = embedder.model.encode(texts, batch_size=1)
    assert np.linalg.norm(ours, axis=1) == pytest.approx(1, abs=1e-3)
    assert (ours * theirs).sum(axis=1).min() > 0.995


def test_the_matching_document_scores_higher(embedder):
    docs = embedder.encode(
        [embedder.document("A film", SPAIN), embedder.document("A recipe", PASTA)], 512, 2048
    )
    query = embedder.encode([embedder.query("1990s films set in Spain")], 512, 2048)[0]
    assert docs[0] @ query > docs[1] @ query


def test_reranker_prefers_the_matching_document():
    reranker = Reranker(**CONFIG["models"]["reranker"], device="cuda")
    good, bad = reranker.score(
        [("1990s films set in Spain", SPAIN), ("1990s films set in Spain", PASTA)], 512, 2048
    )
    assert good > 0.5 > bad


@pytest.fixture(scope="module")
def word_embedder():
    return WordEmbedder(**CONFIG["models"]["words"], device="cuda")


def test_word_vectors_give_the_scores_on_the_model_card(word_embedder):
    query = word_embedder.queries(["Which planet is known as the Red Planet?"])[0]
    documents = [
        "Venus is often called Earth's twin because of its similar size and proximity.",
        "Mars, known for its reddish appearance, is often referred to as the Red Planet.",
        "Jupiter, the largest planet in our solar system, has a prominent red spot.",
        "Saturn, famous for its rings, is sometimes mistaken for the Red Planet.",
    ]
    scores = [(query @ words.T).max(axis=1).sum() for words in word_embedder.documents(documents, 300, 2)]
    assert scores == pytest.approx(
        [10.7942, 11.1104, 10.9743, 11.0811], abs=0.01
    )  # printed in full precision


def test_word_vectors_do_not_depend_on_the_batch(word_embedder):
    texts = [SPAIN, PASTA, SPAIN * 60]
    alone = [word_embedder.documents([text], 512, 1)[0] for text in texts]
    for one, together in zip(alone, word_embedder.documents(texts, 512, 3)):
        assert one.shape == together.shape
        assert (one * together).sum(axis=1).mean() > 0.995


def test_long_queries_can_be_read_whole(word_embedder):
    long = "What " + "very " * 50 + "long question is this?"
    assert len(word_embedder.queries([long])[0]) == 32  # LateOn's own limit
    assert len(word_embedder.queries([long], max_tokens=128)[0]) > 50
    # The limit changes nothing for a short query, and only holds for one call.
    short, same = (word_embedder.queries(["a black cat"], max_tokens=n)[0] for n in (None, 128))
    assert np.allclose(short, same, atol=1e-3)
    assert len(word_embedder.queries([long])[0]) == 32


def test_every_vector_has_its_place_in_the_text(word_embedder):
    texts = ["Cats, dogs & birds!", "Zürich\n(naïve) 3.5 mL — 'ok'", "word " * 900]
    for text, vectors in zip(texts, word_embedder.documents(texts, 512, 4)):
        assert len(word_embedder.places(text, "document", 512)) == len(vectors)
    pieces = [texts[0][a:b].strip() for a, b in word_embedder.places(texts[0], "document", 512) if b]
    assert pieces == ["C", "ats", "dogs", "&", "birds"]  # the model leaves out other punctuation
    # Changing one word changes the vector at its place the most.
    changed = texts[0].replace("dogs", "cars")
    before, after = word_embedder.documents([texts[0], changed], 512, 4)
    start, end = word_embedder.places(changed, "document", 512)[int((before * after).sum(1).argmin())]
    assert changed[start:end].strip() == "cars"
    query = "cats that aren't black"
    assert len(word_embedder.places(query, "query", 128)) == len(word_embedder.queries([query], 128)[0])


def test_the_token_limit_is_respected(word_embedder):
    text = " ".join(["word"] * 2000)  # no punctuation, so every token up to the limit keeps its vector
    assert [len(word_embedder.documents([text], limit, 1)[0]) for limit in (300, 512)] == [300, 512]


@pytest.fixture
def trainer():
    limits = {"max_tokens": 512, "rate": 1e-5, "steps": 20, "temperature": 0.001, "token_budget": 1024}
    return WordTrainer(**CONFIG["models"]["words"], device="cuda", **limits)


def test_training_sees_the_same_vectors_as_searching(trainer, word_embedder):
    for task, encode in (
        ("query", word_embedder.queries),
        ("document", lambda t: word_embedder.documents(t, 512, 2)),
    ):
        texts = [SPAIN * 3, PASTA]
        vectors, real = trainer._vectors(texts, task)
        for mine, keep, theirs in zip(vectors.detach().cpu(), real.cpu(), encode(texts)):
            assert mine[keep].shape == theirs.shape
            assert (mine[keep].numpy() * theirs).sum(axis=1).mean() > 0.995


def test_training_lifts_the_documents_marked_correct(trainer, tmp_path):
    # The marks go against the model's own opinion, and the lengths are mixed: they must stay matched.
    queries, documents = (
        ["1990s films set in Spain", "how to cook pasta"],
        [PASTA, SPAIN * 9, "A blue car.", SPAIN],
    )
    correct = torch.tensor([[False, False, True, False], [False, True, False, False]], device="cuda")
    losses = [trainer.step(queries, documents, correct) for _ in range(20)]
    assert losses[-1] < losses[0] / 10
    trainer.model.save_pretrained(str(tmp_path / "trained"))
    trained = WordEmbedder(str(tmp_path / "trained"), device="cuda")  # saved and loaded again
    words = trained.documents(documents, 512, 4)
    best = [np.argmax([(q @ w.T).max(axis=1).sum() for w in words]) for q in trained.queries(queries)]
    assert best == [2, 1]


def test_pair_reranker_scores_like_the_library():
    from sentence_transformers import CrossEncoder

    query, docs = "1990s films set in Spain", [PASTA, SPAIN * 20, SPAIN]
    ours = PairReranker(**CONFIG["models"]["pairs"], device="cuda").score(query, docs, 512, 1024)
    theirs = CrossEncoder(CONFIG["models"]["pairs"]["name"], device="cuda").predict(
        [(query, d) for d in docs]
    )
    assert ours.dtype == np.float32
    assert ours == pytest.approx(theirs, abs=0.15)  # 16-bit inner layers against full precision
    assert ours[2] > ours[0]


def test_pair_reranker_reads_only_the_first_tokens_of_a_document():
    model = PairReranker(**CONFIG["models"]["pairs"], device="cuda")
    long, short = model.score("films", ["word " * 50 + SPAIN, "word " * 50], 50, 4096)
    assert long == pytest.approx(short, abs=1e-4)


@pytest.fixture
def disk_folder():
    Path("runs").mkdir(exist_ok=True)
    with TemporaryDirectory(dir="runs") as folder:  # /tmp is kept in memory on this machine
        yield Path(folder)


def test_pair_training_lifts_the_documents_marked_correct_and_can_continue(disk_folder):
    small = "cross-encoder/ettin-reranker-17m-v1"  # same design as the 400M model we use
    settings = {"max_doc_tokens": 512, "rate": 1e-4, "steps": 12, "token_budget": 2048}
    # The marks go against the model's own opinion.
    batch = [("1990s films set in Spain", [SPAIN, PASTA, "A blue car."], [False, True, False])]
    trainer = PairTrainer(small, device="cuda", **settings)
    losses = [trainer.step(batch) for _ in range(6)]
    trainer.save_state(disk_folder / "state.pt")
    expected = trainer.step(batch)
    del trainer
    torch.cuda.empty_cache()
    trainer = PairTrainer(small, device="cuda", **settings)
    trainer.load_state(disk_folder / "state.pt")
    assert trainer.step(batch) == pytest.approx(expected, abs=0.02)
    losses += [trainer.step(batch) for _ in range(5)]
    assert losses[-1] < losses[0] / 5
    trainer.model.save_pretrained(str(disk_folder / "trained"))
    trained = PairReranker(str(disk_folder / "trained"), device="cuda")
    assert trained.score(batch[0][0], batch[0][1], 512, 2048).argmax() == 1


def test_word_training_continues_where_it_stopped(tmp_path):
    """Two steps, a stop and two more must give the same as four in a row."""
    settings = {"max_tokens": 64, "rate": 1e-3, "steps": 4, "temperature": 0.01, "token_budget": 512}
    make = lambda: WordTrainer(**CONFIG["models"]["words"], device="cuda", **settings)
    queries, documents = ["novels set in Peru", "spy films"], ["A novel set in Lima.", "A film about a spy."]
    correct = torch.eye(2, dtype=torch.bool, device="cuda")
    whole = make()
    losses = [whole.step(queries, documents, correct) for _ in range(4)]
    first = make()
    [first.step(queries, documents, correct) for _ in range(2)]
    first.save_state(tmp_path / "state.pt", done=2)
    second = make()
    assert second.load_state(tmp_path / "state.pt")["done"] == 2
    (tmp_path / "state.pt").unlink()  # 1.8 GB, and /tmp is kept in memory
    assert [second.step(queries, documents, correct) for _ in range(2)] == pytest.approx(losses[2:], rel=1e-3)


def test_joint_training_starts_as_todays_training_and_then_moves_both():
    """With an untrained reader, the first loss is the one of WordTrainer. Then LateOn and the reader both change."""
    settings = {"device": "cuda", "max_tokens": 512, "rate": 1e-5, "token_budget": 1024} | CONFIG["models"][
        "words"
    ]
    queries = ["1990s films set in Spain", "how to cook pasta"]
    documents = [PASTA, SPAIN * 9, "A blue car.", SPAIN]
    correct = torch.tensor([[False, False, True, False], [False, True, False, False]], device="cuda")
    today = WordTrainer(**settings, steps=8, temperature=0.01).step(queries, documents, correct)
    torch.manual_seed(0)
    reader = Reader(2, scale=100, dropout=0).cuda()
    trainer = JointTrainer(reader, 1e-3, 8, **settings)
    before = [next(m.parameters()).detach().clone() for m in (trainer.model, reader.looks[0])]
    losses = [trainer.step(queries, documents, correct) for _ in range(8)]
    assert losses[0] == pytest.approx(today, rel=0.01)
    assert losses[-1] < losses[0]
    after = [next(m.parameters()).detach() for m in (trainer.model, reader.looks[0])]
    assert not any(torch.equal(old, new) for old, new in zip(before, after))
