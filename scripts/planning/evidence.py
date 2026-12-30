"""Can a reader work out what a document leaves unsaid, and how well do today's models do it? (PLAN-17.md)

uv run python scripts/planning/evidence.py      (about a minute, no GPU, after reranker.py)

Only the 484 development searches that join conditions with "and". "Unsaid" uses the word check that knows more
endings (unsaid.py --lenient).

1. QUEST asked people whether a document's text is evidence that it fits the search: complete, partial or none. Here
   their answers are split by whether the document says every condition.
2. How often a correct document that leaves a condition unsaid is ranked above a wrong one, by today's search and by
   today's reranker. The wrong documents are a random draw from the first 300 results, the ones the reranker reads.
   The searches and documents are those that PLAN-17.md would ask a language model about.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, "scripts/planning")

import unsaid

from mcr.data import Documents, gold_numbers, load_queries
from mcr.metrics import bootstrap_ci
from mcr.runs import load_run
from mcr.silent import root

OUT, SEED, SEARCHES, WRONG, READ = Path("results/plan17-evidence.json"), 0, 120, 20, 300


def wins(place, correct, wrong):
    """How often a correct document stands above a wrong one."""
    return float(np.mean([place[c] < place[w] for c in correct for w in wrong]))


def people(split_folder="data/quest"):
    """What people said about the evidence in each correct document: search -> title -> answers."""
    ratings = {}
    for split in ("train", "val"):
        with open(f"{split_folder}/{split}.jsonl") as lines:
            for i, line in enumerate(lines):
                ratings[f"{split}-{i}"] = json.loads(line)["metadata"].get("evidence_ratings") or {}
    return ratings


def kind_of(votes):
    if not votes:
        return "not rated"
    return "complete" if votes.count("Complete") > len(votes) / 2 else "partial or none"


def draw(documents, first):
    """Every AND search with a correct document that leaves something unsaid, among the documents the reranker reads:
    (search, those documents, random wrong ones). Then which of them PLAN-17.md asks about, and all unsaid pairs."""
    unsaid.stem = root
    rng, number = np.random.default_rng(SEED), {title: i for i, title in enumerate(documents.titles)}
    words, tasks, gaps_of = {}, [], {}

    def silent_on(doc, needs):
        if doc not in words:
            words[doc] = unsaid.said(unsaid.full_text(documents, doc))
        return any(not need <= words[doc] for need in needs)

    for q in load_queries("data/quest", "dev"):
        if not q.type.startswith("AND"):
            continue
        needs = [unsaid.telling(c) for c in q.conditions]
        gold = {doc for doc in gold_numbers(q.gold, number) if doc >= 0}
        gaps_of[q.id] = {doc for doc in gold if silent_on(doc, needs)}
        read = first[q.id][:READ]
        correct = [doc for doc in read if doc in gaps_of[q.id]]
        if correct:
            wrong = rng.permutation([doc for doc in read if doc not in gold])[:WRONG].tolist()
            tasks.append((q, correct, wrong))
    return tasks, sorted(rng.permutation(len(tasks))[:SEARCHES].tolist()), gaps_of


def main():
    assert wins({1: 0, 2: 1, 3: 2}, [2], [1, 3]) == 0.5
    documents = Documents("data/quest/documents.jsonl")
    number = {title: i for i, title in enumerate(documents.titles)}
    first, last = load_run("runs/full/J-trained.npz"), load_run("runs/full/M-reranked.npz")
    tasks, drawn, gaps_of = draw(documents, first)
    ratings, rated = people(), defaultdict(list)
    for q in load_queries("data/quest", "dev"):
        if q.id in gaps_of:
            best = set(last[q.id][:100])
            for title in q.gold:
                if title in number:
                    group = "unsaid" if number[title] in gaps_of[q.id] else "says all"
                    rated[group, kind_of(ratings[q.id].get(title))].append(number[title] in best)

    out = {"correct documents by what people said about the evidence in the text": {}}
    for group in ("says all", "unsaid"):
        some = {kind: rows for (g, kind), rows in rated.items() if g == group}
        with_rating = sum(len(rows) for kind, rows in some.items() if kind != "not rated")
        out["correct documents by what people said about the evidence in the text"][group] = {
            kind: {
                "documents": len(rows),
                "share of the rated": None
                if kind == "not rated"
                else round(100 * len(rows) / with_rating, 1),
                "in the first 100 of today's best search": round(100 * float(np.mean(rows)), 1),
            }
            for kind, rows in sorted(some.items())
        }
    tables = {f"all {len(tasks)} searches": tasks}
    tables[f"the {SEARCHES} drawn for PLAN-17.md"] = [tasks[i] for i in drawn]
    out["a correct document with something unsaid stands above a wrong one"] = {}
    for name, own in tables.items():
        lines, questions, docs = defaultdict(list), 0, 0
        for q, correct, some in own:
            questions += (len(correct) + len(some)) * len(q.conditions)
            docs += len(correct) + len(some)
            for which, run in (("search", first), ("reranker", last)):
                lines[which].append(wins({doc: i for i, doc in enumerate(run[q.id])}, correct, some))
        out["a correct document with something unsaid stands above a wrong one"][name] = {
            which: [round(100 * float(x), 1) for x in bootstrap_ci(values, SEED)]
            for which, values in lines.items()
        } | {"documents to read": docs, "questions": questions}
    print(json.dumps(out, indent=1))
    OUT.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
