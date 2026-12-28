"""The two datasets of PLAN-6.md: ProSearch, and LIMIT+ made from LIMIT's documents."""

import json
import random
from dataclasses import dataclass, replace
from pathlib import Path

# Ranges for the number of correct documents. LIMIT+ spreads its questions over them.
SIZES = ((1, 40), (41, 80), (81, 120), (121, 160), (161, 200))
ATTEMPTS = 20_000  # draws per question type; some types can't fill every range
# Question type: its wording, how many things it names, and who is a correct answer.
TEMPLATES = {
    "OR-2": ("Who likes {} or {}?", 2, lambda a, b: a | b),
    "OR-3": ("Who likes {} or {} or {}?", 3, lambda a, b, c: a | b | c),
    "AND-2": ("Who likes {} and also {}?", 2, lambda a, b: a & b),
    "AND-3": ("Who likes {} and also both {} and {}?", 3, lambda a, b, c: a & b & c),
    "NOT": ("Who likes {} but not {}?", 2, lambda a, b: a - b),
    "AND-NOT": ("Who likes {} and also {} but not {}?", 3, lambda a, b, c: (a & b) - c),
}


@dataclass(frozen=True)
class Question:
    id: str
    text: str
    type: str
    gold: frozenset  # numbers of the correct documents
    pool: str  # the part of the collection it searches
    groups: tuple = ()  # further labels to report it under


@dataclass(frozen=True)
class Collection:
    texts: list
    questions: list
    pools: dict  # name: (first document, one past the last)


def load_prosearch(folder):
    """All fields one after the other. Paragraph numbers repeat between fields, so each is its own pool."""
    texts, questions, pools = [], [], {}
    for part in sorted(path.parent for path in Path(folder).glob("*/paragraphs.json")):
        rows = json.loads((part / "paragraphs.json").read_text())
        number = {row["id"]: len(texts) + i for i, row in enumerate(rows)}
        pools[part.name] = len(texts), len(texts) + len(rows)
        texts += [row["paragraph"] for row in rows]
        correct = json.loads((part / "qrels_stage1.json").read_text())
        for id, row in json.loads((part / "queries_raw.json").read_text()).items():
            groups = [
                f"{row['constraint_count']} conditions",
                "find" if row["type"] == "reproduction" else "ask",
            ]
            groups += ["excludes something"] if row["has_negation"] else []
            gold = frozenset(number[doc] for doc, mark in correct[id].items() if mark > 0)
            questions.append(Question(id, row["query"], part.name, gold, part.name, tuple(groups)))
    return Collection(texts, questions, pools)


def load_limit(folder, per_type, seed):
    """LIMIT's people as documents, with our own LIMIT+ questions about them."""
    folder = Path(folder)
    rows = [json.loads(line) for line in (folder / "corpus.jsonl").open()]
    likes = {person: set(likes_of(row["_id"], row["text"])) for person, row in enumerate(rows)}
    asked = [json.loads(line)["text"] for line in (folder / "queries.jsonl").open()]
    asked = [text.removeprefix("Who likes ").removesuffix("?") for text in asked]
    texts = [row["text"] for row in rows]
    return Collection(texts, limit_plus(likes, asked, per_type, seed), {"all": (0, len(texts))})


def likes_of(person, text):
    """What a person likes, from "Ann likes Tea, Chess and Jazz."."""
    start = f"{person} likes "
    if not text.startswith(start) or not text.endswith("."):
        raise ValueError(f"not a list of what {person} likes: {text[:80]}")
    items, _, last = text[len(start) : -1].rpartition(" and ")
    return [*items.split(", "), last] if items else [last]


def limit_plus(likes, asked, per_type, seed):
    """Up to `per_type` questions of each type, with exact answers.

    `likes` maps a person to a set of things. `asked` lists the things of LIMIT's own questions.
    """
    fans = {}
    for person, things in likes.items():
        for thing in things:
            fans.setdefault(thing, set()).add(person)
    rng = random.Random(seed)
    single = rng.sample(asked, min(per_type, len(asked)))
    chosen = [("ONE", f"Who likes {thing}?", fans[thing]) for thing in single]
    things = sorted(fans)
    for type, (wording, count, answer) in TEMPLATES.items():
        for names in _spread(things, fans, count, answer, per_type, rng):
            chosen.append((type, wording.format(*names), answer(*(fans[name] for name in names))))
    return [
        Question(f"limit-{i}", text, type, frozenset(gold), "all")
        for i, (type, text, gold) in enumerate(chosen)
    ]


def _spread(things, fans, count, answer, wanted, rng):
    """Draw sets of things. Fill every range of SIZES equally, then top up with the others drawn."""
    ranges = {size: [] for size in SIZES}
    others, seen = [], set()
    for _ in range(ATTEMPTS):
        if len(things) < count or all(len(found) == wanted // len(SIZES) for found in ranges.values()):
            break
        names = rng.sample(things, count)
        size = len(answer(*(fans[name] for name in names)))
        key = tuple(sorted(names))
        if key in seen or not SIZES[0][0] <= size <= SIZES[-1][1]:
            continue
        seen.add(key)
        found = next(found for (low, high), found in ranges.items() if low <= size <= high)
        (found if len(found) < wanted // len(SIZES) else others).append(names)
    chosen = [names for found in ranges.values() for names in found]
    return chosen + others[: wanted - len(chosen)]


def sample(collection, n_questions, n_docs, seed):
    """A small collection for the pilot: some questions, their correct documents, and random others."""
    rng = random.Random(seed)
    few = [q for q in collection.questions if len(q.gold) <= n_docs // n_questions]
    questions = rng.sample(few, n_questions)
    keep = {doc for q in questions for doc in q.gold}
    others = [doc for doc in range(len(collection.texts)) if doc not in keep]
    keep = sorted(keep | set(rng.sample(others, n_docs - len(keep))))
    number = {doc: i for i, doc in enumerate(keep)}
    pools = {
        name: (sum(doc < first for doc in keep), sum(doc < end for doc in keep))
        for name, (first, end) in collection.pools.items()
    }
    questions = [replace(q, gold=frozenset(number[doc] for doc in q.gold)) for q in questions]
    return Collection([collection.texts[doc] for doc in keep], questions, pools)
