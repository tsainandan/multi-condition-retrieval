"""Why learning from 5,000 more searches didn't help LateOn (PLAN-13.md).

uv run python scripts/planning/more_why.py      (after more.py, about a minute)

Looked up after the results were known, so these are explanations, not tests.
"""

import json
from pathlib import Path

import numpy as np

from mcr.data import Documents, gold_numbers, load_extra, load_queries
from mcr.metrics import bootstrap_ci, recall_at_k
from mcr.runs import load_run
from mcr.train import split_by_condition

FOLDER, TYPES = "data/quest", ("AND", "ONE", "OR", "NOT")
SEARCHES_KEPT_ASIDE = 200  # about as many as in the early check


def only(docs, allowed):
    return [doc for doc in docs if doc in allowed]


def main():
    assert only([5, 3, 9], {9, 5}) == [5, 9]
    number = {title: i for i, title in enumerate(Documents(f"{FOLDER}/documents.jsonl").titles)}
    queries = load_queries(FOLDER, "dev")
    gold = {q.id: gold_numbers(q.gold, number) for q in queries}
    extra = set().union(*(gold_numbers(q.gold, number) for q in load_extra(FOLDER)))
    plain = {id: docs[:300] for id, docs in load_run("runs/full/D-words.npz").items()}
    today, new = load_run("runs/full/J-trained.npz"), {}
    for part in range(3):
        new |= load_run(f"runs/full/R-part-{part}.npz")
    runs = {"untrained": load_run("runs/full/D-words.npz"), "today": today, "new": new}
    parts = split_by_condition(queries, 3, 0)
    kinds = {t: [q for q in queries if q.type.split("-")[0] == t] for t in TYPES} | {"ALL": queries}
    out = {"depth of the lists": min(len(docs) for docs in new.values())}

    def gain(chosen, right=gold, keep=lambda docs, q: docs):
        """Average gain in recall@100, over the searches that have a document to find."""
        rows = [
            recall_at_k(right[q.id], keep(new[q.id], q), 100)
            - recall_at_k(right[q.id], keep(today[q.id], q), 100)
            for q in chosen
            if right[q.id]
        ]
        return [len(rows), *bootstrap_ci(rows, 0)]

    # 1. Did the model get better at the documents it was shown, and worse at the others?
    shown = {id: docs & extra for id, docs in gold.items()}
    others = {id: docs - extra for id, docs in gold.items()}
    for kind, chosen in kinds.items():
        out[f"{kind}, documents in the extra lists"] = gain(chosen, shown)
        out[f"{kind}, other documents"] = gain(chosen, others)

    # 2. Does it push up documents it was shown as correct, even where they are wrong?
    def share(run):
        wrong = [[doc in extra for doc in run[q.id][:100] if doc not in gold[q.id]] for q in queries]
        return float(np.mean([np.mean(row) for row in wrong]))

    out["share of the wrong documents in the first 100 that are in the extra lists"] = [
        share(today),
        share(new),
    ]

    # 3. Why did the early check see a gain? It searched a pool: what plain LateOn found, and the correct documents.
    pool, rng = {}, np.random.default_rng(0)

    def in_pool(docs, q):
        return only(docs, pool[q.id])

    for part in range(3):
        own = [q for q, p in zip(queries, parts) if p == part]
        own = [own[i] for i in rng.permutation(len(own))]
        for group in np.array_split(np.arange(len(own)), round(len(own) / SEARCHES_KEPT_ASIDE)):
            docs = {doc for i in group for doc in [*plain[own[i].id], *gold[own[i].id]]}
            pool.update({own[i].id: docs for i in group})
        out[f"part {part}, all documents"] = gain(own)
        out[f"part {part}, pool only"] = gain(own, keep=in_pool)
    within = {way: {id: only(docs, pool[id]) for id, docs in run.items()} for way, run in runs.items()}
    for kind in ("AND", "ALL"):
        chosen = kinds[kind]
        out[f"{kind}, pool only"] = gain(chosen, keep=in_pool)
        for way, run in runs.items():
            for where, lists in (("all documents", run), ("pool only", within[way])):
                found = [recall_at_k(gold[q.id], lists[q.id], 100) for q in chosen]
                out[f"{kind}, {way}, {where}"] = float(np.mean(found))
    left = [len(docs) for docs in within["new"].values()]
    out["documents left in a list, pool only: fewest, median, lists under 100"] = [
        min(left),
        float(np.median(left)),
        sum(n < 100 for n in left),
    ]

    # 4. Wrong documents in the first 100 that untrained LateOn didn't have in its first 300 for the same search.
    # The training never showed them as wrong, unless they were drawn for another search in the same step.
    for kind, chosen in kinds.items():
        for way, run in runs.items():
            unseen = [
                sum(doc not in gold[q.id] and doc not in set(plain[q.id]) for doc in run[q.id][:100])
                for q in chosen
            ]
            out[f"{kind}, {way}, wrong documents of a new kind in the first 100"] = float(np.mean(unseen))

    # 5. Deeper down the lists: recall@1000, today, new and the gain.
    for kind, chosen in kinds.items():
        old, now = ([recall_at_k(gold[q.id], run[q.id], 1000) for q in chosen] for run in (today, new))
        change = bootstrap_ci(np.subtract(now, old), 0)
        out[f"{kind}, first 1,000"] = [float(np.mean(old)), float(np.mean(now)), *change]

    # 6. How well did it learn its training searches? The average loss of the last 100 steps, before and now.
    facts = json.loads(Path("results/more.json").read_text())
    before = [
        json.loads(Path(f"results/full-train-part-{p}.json").read_text())["loss"]["2e-05"] for p in range(3)
    ]
    after = [facts[f"loss of part {p}"] for p in range(3)]
    out["loss at the end"] = [float(np.mean([row[-4:] for row in rows])) for rows in (before, after)]
    for name, found in out.items():
        print(name, np.round(found, 4))
    Path("results/more-why.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
