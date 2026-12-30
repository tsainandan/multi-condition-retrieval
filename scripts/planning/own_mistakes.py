"""Facts for PLAN-14.md: training LateOn on its own mistakes.

uv run python scripts/planning/own_mistakes.py      (after more.py, about a minute, no GPU)

A new mistake is a wrong document in the first 100 that untrained LateOn didn't have in its first 300 for the same
search. All wrong examples of test J came from those 300. Uses saved results of the development searches only.
"""

import json
from pathlib import Path

import numpy as np

from mcr.data import Documents, gold_numbers, load_queries
from mcr.metrics import recall_at_k
from mcr.runs import load_run

FOLDER, RUNS = "data/quest", Path("runs/full")
SHARE = 8  # the fair check searches one in 8 documents


def estimated_recall(right, docs, sample, k=100, share=SHARE):
    """Recall@k in all documents, guessed from a random sample of them.

    A correct document counts as found if fewer than k / share wrong documents of the sample are above it.
    """
    above, found = 0, 0
    for doc in docs:
        if doc in right:
            found += above < k / share
        elif doc in sample:
            above += 1
    return found / len(right)


def main():
    # One wrong document of the sample is above 7, two are above 9. With k / share = 2, only 7 is found.
    assert estimated_recall({7, 9}, [1, 7, 2, 3, 9], {1, 3}, k=4, share=2) == 0.5
    number = {title: i for i, title in enumerate(Documents(f"{FOLDER}/documents.jsonl").titles)}
    queries = load_queries(FOLDER, "dev")
    gold = {q.id: gold_numbers(q.gold, number) for q in queries}
    plain = {id: set(docs[:300]) for id, docs in load_run(RUNS / "D-words.npz").items()}
    today, new, reader = load_run(RUNS / "J-trained.npz"), {}, {}
    for part in range(3):
        new |= load_run(RUNS / f"R-part-{part}.npz")
        for line in (RUNS / f"M-scored-{part}_partial.jsonl").read_text().splitlines():
            row = json.loads(line)
            reader[row["query"]] = dict(zip(row["docs"], row["scores"]))
    ands = [q.id for q in queries if q.type.startswith("AND")]
    everything = [q.id for q in queries]
    out = {}

    # 1. If training removed a share of the new mistakes and changed nothing else, how much more would be found?
    rng = np.random.default_rng(0)
    for name, ids in (("AND", ands), ("ALL", everything)):
        for share in (0, 0.1, 0.2, 0.3, 0.5):
            found = []
            for id in ids:
                gone = rng.random(len(today[id])) < share
                left = [
                    doc
                    for doc, out_ in zip(today[id], gone)
                    if doc in gold[id] or doc in plain[id] or not out_
                ]
                found.append(recall_at_k(gold[id], left, 100))
            out[f"{name}, recall@100 without {share:.0%} of the new mistakes"] = float(np.mean(found))

    # 2. Are the new mistakes really wrong? How often does the trained reranker, which never saw the search, put a
    # wrong document above the middle one of the correct documents?
    above = {"old": [], "new": []}
    for id in everything:
        scores = reader[id]
        right = [scores[doc] for doc in today[id][:100] if doc in gold[id] and doc in scores]
        if not right:
            continue
        for kind, values in above.items():
            wrong = [
                scores[doc]
                for doc in today[id][:100]
                if doc not in gold[id] and doc in scores and (doc in plain[id]) == (kind == "old")
            ]
            if wrong:
                values.append(np.mean(np.array(wrong) > np.median(right)))
    for kind, values in above.items():
        out[f"{kind} mistakes that the reranker puts above the middle correct document"] = float(
            np.mean(values)
        )

    # 3. Would a check on a random sample have seen that the training of PLAN-13 found no more?
    real = [recall_at_k(gold[id], new[id], 100) - recall_at_k(gold[id], today[id], 100) for id in everything]
    out["PLAN-13, real gain"] = float(np.mean(real))
    gains, levels = [], []
    for seed in range(20):
        sample = set(np.flatnonzero(np.random.default_rng(seed).random(len(number)) < 1 / SHARE).tolist())
        old, now = (
            np.array([estimated_recall(gold[i], r[i], sample) for i in everything]) for r in (today, new)
        )
        gains.append(float((now - old).mean()))
        levels.append(float(old.mean()))
    out["today, real recall@100"] = float(np.mean([recall_at_k(gold[i], today[i], 100) for i in everything]))
    out["today, guessed from a sample: average of 20 samples"] = float(np.mean(levels))
    out["PLAN-13, gain guessed from a sample: average, lowest, highest of 20 samples"] = [
        float(np.mean(gains)),
        min(gains),
        max(gains),
    ]
    for name, found in out.items():
        print(name, np.round(found, 4))
    Path("results/plan14-own-mistakes.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
