"""Why subtracting the unwanted part helps so little (PLAN-12.md).

uv run python scripts/planning/unwanted_why.py      (after unwanted.py, a few seconds)

Take one correct and one wrong document from the first 1,000 of a search. How often does the correct one match
better? 50% means that the match says nothing. For the unwanted part, below 50% is what subtracting needs.
"""

import json
from pathlib import Path

import numpy as np

from mcr.data import Documents, gold_numbers, load_queries
from mcr.metrics import bootstrap_ci
from mcr.runs import load_run

TEXTS = ["whole", "original", "wanted", "unwanted", "cut wanted", "cut unwanted"]


def correct_wins(right, wrong):
    """The share of pairs in which the right one has the higher score. Ties count half."""
    wrong = np.sort(wrong)
    below, up_to = np.searchsorted(wrong, right, "left"), np.searchsorted(wrong, right, "right")
    return float((below + up_to).mean() / 2 / len(wrong))


def main():
    assert (
        correct_wins(np.array([3, 1]), np.array([2, 1])) == 0.625
    )  # 3 beats both, 1 ties once and loses once
    number = {title: i for i, title in enumerate(Documents("data/quest/documents.jsonl").titles)}
    first = load_run("runs/full/J-trained.npz")
    saved = {}
    for part in range(3):
        saved |= dict(np.load(f"runs/full/Q-match-{part}.npz"))
    wins = {text: [] for text in ["whole", "wanted", "unwanted", "unwanted, equally good on wanted"]}
    for q in load_queries("data/quest", "dev"):
        if q.type != "NOT":
            continue
        gold = gold_numbers(q.gold, number)
        right = np.array([doc in gold for doc in first[q.id]])
        if not right.any():
            continue
        own = dict(zip(TEXTS, saved[q.id]))
        for text in ("whole", "wanted", "unwanted"):
            wins[text].append(correct_wins(own[text][right], own[text][~right]))
        # Compare each correct document only with the 20 wrong ones whose match with the wanted part is closest.
        near = []
        for doc in np.flatnonzero(right):
            others = np.flatnonzero(~right)
            close = others[np.argsort(np.abs(own["wanted"][others] - own["wanted"][doc]))[:20]]
            near.append(correct_wins(own["unwanted"][[doc]], own["unwanted"][close]))
        wins["unwanted, equally good on wanted"].append(np.mean(near))
    out = {"searches": len(wins["whole"])} | {text: bootstrap_ci(values, 0) for text, values in wins.items()}
    for text, found in out.items():
        print(text, found)
    Path("results/unwanted-why.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
