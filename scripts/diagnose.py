"""Apply the stop rule from PLAN.md and draw the manual-review sample.

uv run python scripts/diagnose.py runs/pilot
"""

import csv
import json
import random
import sys
from pathlib import Path

from mcr.data import Documents, gold_numbers, load_queries
from mcr.diagnose import recoverable_recall, review_sample
from mcr.metrics import bootstrap_ci, recall_at_k
from mcr.runs import load_run

SOLVED = 0.85  # rule 1: stop if any baseline reaches this recall@100
RECOVERABLE = 0.10  # rule 2: stop if recoverable misses add up to less than this
SAMPLE = 25
TEXT_LIMIT = 3000  # characters of each document shown in the review file


def main():
    folder = Path(sys.argv[1])
    setup = json.loads((folder / "setup.json").read_text())
    seed = setup["config"]["seed"]
    number = {title: i for i, title in enumerate(setup["titles"])}
    wanted = set(setup["queries"])
    queries = {
        q.id: q
        for q in load_queries(setup["config"]["quest_dir"], "dev")
        if q.id in wanted and q.type.startswith("AND")
    }
    gold = {id: gold_numbers(q.gold, number) for id, q in queries.items()}

    recall = {}
    for path in sorted(folder.glob("[BX]*.npz")):
        run = load_run(path)
        recall[path.stem] = bootstrap_ci([recall_at_k(gold[id], run[id], 100) for id in queries], seed)
    strongest = max(recall, key=lambda name: recall[name][0])
    baseline = {id: ranked for id, ranked in load_run(folder / f"{strongest}.npz").items() if id in queries}

    recoverable = {}
    for path in sorted(folder.glob("conditions-*.npz")):
        alone = load_run(path)
        shares = [
            recoverable_recall(
                gold[id], baseline[id][:100], [alone[f"{id}|{i}"] for i in range(len(q.conditions))]
            )
            for id, q in queries.items()
        ]
        recoverable[path.stem.removeprefix("conditions-")] = bootstrap_ci(shares, seed)
    best_split = max(recoverable, key=lambda name: recoverable[name][0])

    report = {
        "strongest baseline": strongest,
        "recall@100": recall[strongest],
        "recoverable recall": recoverable,
        "rule 1 (mostly solved)": verdict(recall[strongest], SOLVED, stop_if_above=True),
        "rule 2 (splitting can't fix it)": verdict(recoverable[best_split], RECOVERABLE, stop_if_above=False),
    }
    if setup["config"]["pilot"]:  # so few documents make every method look good
        report |= {rule: "not valid on the pilot" for rule in report if rule.startswith("rule")}
    print(json.dumps(report, indent=2))
    (Path("results") / f"{folder.name}-stop-rule.json").write_text(json.dumps(report, indent=2))
    write_review(folder, setup, queries, gold, baseline, seed)


def verdict(estimate, threshold, stop_if_above):
    value, low, high = estimate
    if low < threshold < high:
        return "unclear: the interval crosses the threshold, so the owner decides"
    return "STOP" if (value >= threshold) == stop_if_above else "continue"


def write_review(folder, setup, queries, gold, baseline, seed):
    """The review file doesn't say which items are misses, so it can't sway the reviewer."""
    documents = Documents(Path(setup["config"]["quest_dir"]) / "documents.jsonl")
    place = {title: i for i, title in enumerate(documents.titles)}
    misses, wrong = review_sample(gold, baseline, cutoff=100, wrong_cutoff=10, n=SAMPLE, seed=seed)
    items = [("miss", *item) for item in misses] + [("false positive", *item) for item in wrong]
    random.Random(seed).shuffle(items)
    with open(folder / "review.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["item", "query", "conditions", "title", "text", "meets all? (yes / no / not stated)"]
        )
        for i, (_, id, doc) in enumerate(items):
            title, q = setup["titles"][doc], queries[id]
            text = documents.text(place[title])[:TEXT_LIMIT]
            writer.writerow([i, q.text, " AND ".join(q.conditions), title, text, ""])
    (folder / "review_key.json").write_text(json.dumps([kind for kind, *_ in items]))
    print(f"{len(items)} items to review in {folder / 'review.csv'}")


if __name__ == "__main__":
    main()
