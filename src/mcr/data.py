"""Read QUEST. Documents stay on disk; only their titles are kept in memory."""

import hashlib
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

MARKED = re.compile(r"<mark>(.*?)</mark>")
TYPES = {
    "_": "ONE",
    "_ that are also _": "AND-2",
    "_ that are also both _ and _": "AND-3",
    "_ or _": "OR",
    "_ or _ or _": "OR",
    "_ that are not _": "NOT",
    "_ that are also _ but not _": "NOT",
}


class Documents:
    """Documents by number. Documents that share a title are merged, because labels use titles."""

    def __init__(self, path):
        self._file = open(path, "rb")
        places = {}
        start = 0
        for line in self._file:
            places.setdefault(json.loads(line)["title"], []).append(start)
            start += len(line)
        self.titles = list(places)
        self._places = list(places.values())

    def __len__(self):
        return len(self.titles)

    def text(self, doc):
        return "\n".join(dict.fromkeys(self._read(place) for place in self._places[doc]))

    def subset(self, keep):
        part = object.__new__(Documents)
        part._file = self._file
        part.titles = [self.titles[doc] for doc in keep]
        part._places = [self._places[doc] for doc in keep]
        return part

    def _read(self, place):
        self._file.seek(place)
        return json.loads(self._file.readline())["text"]


@dataclass(frozen=True)
class Query:
    id: str
    text: str  # as reworded by annotators
    original: str  # QUEST's original wording
    conditions: tuple
    type: str
    gold: tuple  # titles of the correct documents
    gold_complete: tuple  # those whose text has complete evidence, by majority of annotators


def load_queries(folder, split, final=False):
    """Load "train", "val", "dev" (train + val) or, only with final=True, "test".

    Queries that QUEST lists without any correct document are dropped: they can't be scored.
    """
    if split == "dev":
        return load_queries(folder, "train") + load_queries(folder, "val")
    if split == "test" and not final:
        raise PermissionError("the test set is for finished methods only; pass --final to use it")
    with open(Path(folder) / f"{split}.jsonl") as lines:
        queries = [_query(f"{split}-{i}", json.loads(line)) for i, line in enumerate(lines)]
    return [query for query in queries if query.gold]


def load_conditions(folder, split):
    """Only the names of the conditions, also of the test queries, to keep them out of training."""
    with open(Path(folder) / f"{split}.jsonl") as lines:
        return {name for line in lines for name in MARKED.findall(json.loads(line)["original_query"])}


def load_extra(folder):
    """QUEST's extra training searches: one Wikipedia category each. Its file repeats the training queries."""
    with open(Path(folder) / "train.jsonl") as lines:
        known = {json.loads(line)["query"] for line in lines}
    with open(Path(folder) / "train_aug.jsonl") as lines:
        rows = [(i, json.loads(line)) for i, line in enumerate(lines)]
    return [
        Query(f"extra-{i}", row["query"], row["query"], (row["query"],), "ONE", tuple(row["docs"]), ())
        for i, row in rows
        if row["query"] not in known
    ]


def _query(id, row):
    ratings = row["metadata"].get("evidence_ratings") or {}
    complete = {title for title, votes in ratings.items() if votes.count("Complete") > len(votes) / 2}
    return Query(
        id=id,
        text=row["query"],
        original=MARKED.sub(r"\1", row["original_query"]),
        conditions=tuple(MARKED.findall(row["original_query"])),
        type=TYPES[row["metadata"]["template"]],
        gold=tuple(row["docs"]),
        gold_complete=tuple(title for title in row["docs"] if title in complete),
    )


def gold_numbers(titles, number):
    """Document numbers of the correct titles.

    A title missing from the collection gets a negative number: it still counts as a miss.
    """
    return {number.get(title, -1 - i) for i, title in enumerate(titles)}


def pilot_sample(documents, queries, n_queries, n_docs, seed):
    """Pick AND queries, all their correct documents, and random others up to n_docs."""
    rng = random.Random(seed)
    chosen = rng.sample([q for q in queries if q.type.startswith("AND")], n_queries)
    number = {title: doc for doc, title in enumerate(documents.titles)}
    keep = {number[title] for q in chosen for title in q.gold if title in number}
    others = [doc for doc in range(len(documents)) if doc not in keep]
    keep.update(rng.sample(others, n_docs - len(keep)))
    return chosen, sorted(keep)


def sha256_of(path):
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()
