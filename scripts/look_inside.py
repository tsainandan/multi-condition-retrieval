"""Look inside embedding models with sentences short enough to read. Nothing is trained here.

uv run python scripts/look_inside.py      (needs our trained models, about 4 minutes)

Every document is made up. Change the texts below and run it again to try your own.
"""

import json
from pathlib import Path

import numpy as np
from run import DEVICE

from mcr.config import load_config
from mcr.models import Embedder, PairReranker, WordEmbedder

MODELS, TOOL = load_config("configs/full.yaml")["models"], load_config("configs/tool.yaml")["tool"]
PLACES = ["Kenya", "Norway", "Japan", "Brazil", "Egypt", "Canada", "India", "Greece", "Peru", "Poland"]
CITIES = dict(
    zip(PLACES, ["Nairobi", "Oslo", "Tokyo", "Rio", "Cairo", "Toronto", "Mumbai", "Athens", "Lima", "Warsaw"])
)
KINDS = ["romance", "crime", "war", "horror", "fantasy", "spy"]
TITLES = ["The Salt Road", "Nine Lanterns", "A Quiet Harbour", "The Paper House", "Winter Glass", "Low Tide"]
AUTHORS = ["Alex Morgan", "Robin Hale", "Sam Carter", "Jamie Lind", "Kim Ellis", "Chris Vance"]
FILLER = [
    "The first edition had 312 pages and a blue cover.",
    "It was printed in a small town near the coast.",
    "The publisher moved to a new office in the same year.",
    "A second edition corrected a number of spelling mistakes.",
    "The audio version is nine hours long.",
    "Copies are kept in several university libraries.",
    "The typeface was chosen by the publisher's nephew.",
    "It was sold in shops, at markets and by post.",
]
LENGTHS = [0, 1, 2, 4, 8, 16, 32]  # sentences of filler


def book(title, author, place, woman, kind):
    who = "a woman" if woman else "a man"
    return f"{title} is a {kind} novel by {author}, {who} from London. The story is set in {place}."


def indirect(n, seed=5):
    """A book that meets both conditions in its own words, and books that repeat the search but break one."""
    rng, found = np.random.default_rng(seed), []
    for _ in range(n):
        place, other = rng.choice(PLACES, 2, replace=False)
        title, author = rng.choice(TITLES), rng.choice(AUTHORS)
        found.append(
            {
                "search": f"novels set in {place}, written by women",
                "meets all, indirectly": f"{title} is the first book by {author}. "
                f"She tells the story of two families in {CITIES[place]}.",
                "wrong place": f"{title} is a novel set in {other}, written by {author}, a woman from London.",
                "written by a man": f"{title} is a novel set in {place}, written by {author}, a man from London.",
            }
        )
    return found


def cases(n, seed=0):
    """Searches with three conditions, one book that meets them all, and books that each break one."""
    rng, found = np.random.default_rng(seed), []
    for _ in range(n):
        place, other = rng.choice(PLACES, 2, replace=False)
        unwanted, kind = rng.choice(KINDS, 2, replace=False)
        title, author = rng.choice(TITLES), rng.choice(AUTHORS)
        found.append(
            {
                "search": f"novels set in {place}, written by women, that are not {unwanted} novels",
                "meets all": book(title, author, place, True, kind),
                "wrong place": book(title, author, other, True, kind),
                "written by a man": book(title, author, place, False, kind),
                "the unwanted kind": book(title, author, place, True, unwanted),
            }
        )
    return found


class OneVector:
    def __init__(self):
        self.model = Embedder(**MODELS["main"], device=DEVICE)

    def documents(self, texts):
        return self.model.encode([self.model.document("none", text) for text in texts], 2048, 4096)

    def scores(self, searches, lists):
        """The score of each text in each search's own list."""
        queries = self.model.encode([self.model.query(search) for search in searches], 2048, 4096)
        texts = self.documents([text for texts in lists for text in texts])
        return (texts.reshape(len(lists), -1, texts.shape[1]) @ queries[:, :, None])[:, :, 0]


class WordVectors:
    def __init__(self, name, revision=None):
        self.model = WordEmbedder(name, DEVICE, revision)

    def documents(self, texts):
        return self.model.documents(texts, 512, 32)

    def scores(self, searches, lists):
        texts = iter(self.documents([text for texts in lists for text in texts]))
        queries = self.model.queries(searches)
        return np.array(
            [[(query @ next(texts).T).max(1).sum() for _ in own] for query, own in zip(queries, lists)]
        )

    def word(self, text, word, task):
        """The vector of one word inside a text."""
        if task == "query":
            vectors = self.model.queries([text], 128)[0]
        else:
            vectors = self.documents([text])[0]
        places = self.model.places(text, task, 128)
        start = text.index(word)
        return vectors[next(i for i, (a, b) in enumerate(places) if a <= start < b)]


class Reader:
    def __init__(self, name, revision=None):
        self.model = PairReranker(name, DEVICE, revision)

    def scores(self, searches, lists):
        return np.array([self.model.score(search, own, 512, 4096) for search, own in zip(searches, lists)])


def alike(a, b):
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


def main():
    out = {}
    one = OneVector()
    plain = WordVectors(MODELS["words"]["name"], MODELS["words"]["revision"])
    trained = WordVectors(TOOL["search_model"])
    models = {
        "one vector per document": one,
        "one vector per word": plain,
        "one vector per word, trained by us": trained,
        "reranker": Reader(MODELS["pairs"]["name"], MODELS["pairs"]["revision"]),
        "reranker, trained by us": Reader(TOOL["reranker"]),
    }

    print("\n1. Close meanings get close vectors (1 = the same direction)")
    texts = [
        "A novel set in Kenya.",
        "A story that takes place in Nairobi.",
        "A novel set in Norway.",
        "How to repair a bicycle tyre.",
    ]
    vectors = one.documents(texts)
    print(f"   a vector has {vectors.shape[1]} numbers, and begins {np.round(vectors[0][:5], 3).tolist()}")
    out["close meanings"] = {text: alike(vectors[0], v) for text, v in zip(texts, vectors)}
    for text, value in out["close meanings"].items():
        print(f"   {value:.2f}  {text}")

    print("\n2. Does a document's vector change when other documents are added?")
    many = [case[key] for case in cases(300, seed=9) for key in case if key != "search"]
    alone, among = one.documents(texts[:1])[0], one.documents(texts[:1] + many)[0]
    out["the same document alone and among 1,200 others"] = alike(alone, among)
    print(f"   alone against among {len(many)} others: {alike(alone, among):.4f}")

    print("\n3. The same word in different sentences (one vector per word, as published)")
    pairs = {
        "'bank' of a river / with money": (
            ("They sat on the bank of the river.", "bank"),
            ("The bank lent them money.", "bank"),
        ),
        "'bank' with money, twice": (
            ("The bank lent them money.", "bank"),
            ("He works at a bank that gives loans.", "bank"),
        ),
        "'romance' wanted / not wanted": (
            ("novels that are romance novels", "romance"),
            ("novels that are not romance novels", "romance"),
        ),
        "'romance' / 'crime'": (
            ("novels that are romance novels", "romance"),
            ("novels that are crime novels", "crime"),
        ),
    }
    out["same word"] = {}
    for name, sides in pairs.items():
        task = "query" if "novels" in sides[0][0] else "document"
        values = [
            alike(*(model.word(text, word, task) for text, word in sides)) for model in (plain, trained)
        ]
        out["same word"][name] = values
        print(f"   {values[0]:.2f}  (trained by us: {values[1]:.2f})  {name}")

    tests = cases(300)
    print(
        "\n4. How often does the book that meets every condition beat one that breaks one? (50% = coin toss)"
    )
    print("  ", tests[0]["search"])
    for name in list(tests[0])[1:]:
        print(f"     {name}: {tests[0][name]}")
    wrong = ["wrong place", "written by a man", "the unwanted kind"]
    out["beats"] = {}
    for name, model in models.items():
        rows = model.scores(
            [case["search"] for case in tests],
            [[case["meets all"], *(case[w] for w in wrong)] for case in tests],
        )
        wins = (rows[:, :1] > rows[:, 1:]).mean(0) + 0.5 * (rows[:, :1] == rows[:, 1:]).mean(0)
        out["beats"][name] = dict(zip(wrong, wins.tolist())) | {
            "all three": float((rows[:, :1] > rows[:, 1:]).all(1).mean())
        }
        print(
            f"   {name:36s} " + "  ".join(f"{key}: {value:4.0%}" for key, value in out["beats"][name].items())
        )

    print("\n   The same searches in other words. How often does the right book beat the unwanted kind?")
    out["other words for not"] = {}
    for words in ("that are not", "other than", "excluding", "that are"):
        searches = [case["search"].replace("that are not", words) for case in tests[:100]]
        lists = [[case["meets all"], case["the unwanted kind"]] for case in tests[:100]]
        won = {}
        for name, model in models.items():
            rows = model.scores(searches, lists)
            won[name] = float((rows[:, 0] > rows[:, 1]).mean())
        out["other words for not"][words] = won
        print(f"   '{words} X novels'".ljust(39) + "  ".join(f"{value:4.0%}" for value in won.values()))

    quiet = indirect(100)
    print("\n   Facts said indirectly. How often does the right book beat one that repeats the search?")
    for name, text in quiet[0].items():
        print(f"     {name}: {text}")
    out["indirect"] = {}
    for name, model in models.items():
        rows = model.scores([case["search"] for case in quiet], [list(case.values())[1:] for case in quiet])
        won = dict(zip(list(quiet[0])[2:], (rows[:, :1] > rows[:, 1:]).mean(0).tolist()))
        out["indirect"][name] = won
        print(f"   {name:36s} " + "  ".join(f"{key}: {value:4.0%}" for key, value in won.items()))

    print(
        "\n5. The right book gets longer; the wrong one (wrong place) stays short. How often does it still win?"
    )
    out["longer"] = {}
    rng, lists = np.random.default_rng(1), []
    for case in tests[:100]:
        filler = rng.choice(FILLER, LENGTHS[-1])
        longer = [" ".join([case["meets all"], *filler[:length]]) for length in LENGTHS]
        lists.append([case["wrong place"], *longer])
    for name, model in models.items():
        rows = model.scores([case["search"] for case in tests[:100]], lists)
        won = (rows[:, 1:] > rows[:, :1]).mean(0).tolist()
        out["longer"][name] = dict(zip(map(str, LENGTHS), won))
        print(
            f"   {name:36s} " + "  ".join(f"+{length}: {value:4.0%}" for length, value in zip(LENGTHS, won)),
            flush=True,
        )

    print("\n6. How far did our training on QUEST move the same word? (1 = not at all)")
    texts = [case["meets all"] for case in tests[:40]]
    searches = [case["search"] for case in tests[:40]]
    sides = {
        "in documents": (plain.documents(texts), trained.documents(texts)),
        "in searches": (plain.model.queries(searches), trained.model.queries(searches)),
    }
    out["before and after training"] = {
        side: float(np.mean([alike(a, b) for old, new in zip(*both) for a, b in zip(old, new)]))
        for side, both in sides.items()
    }
    for side, value in out["before and after training"].items():
        print(f"   {value:.3f}  {side}")
    Path("results/look-inside.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
