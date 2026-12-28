"""Why links between documents help or hurt (test C): what they bring in, and how good they are.

uv run python scripts/links.py runs/full
"""

import json
import sys
from pathlib import Path
from statistics import mean

import numpy as np

from mcr.data import gold_numbers, load_queries
from mcr.diagnose import link_quality
from mcr.runs import load_run


def main():
    folder = Path(sys.argv[1])
    setup = json.loads((folder / "setup.json").read_text())
    config = setup["config"]
    number = {title: i for i, title in enumerate(setup["titles"])}
    wanted = set(setup["queries"])
    queries = [
        q for q in load_queries(config["quest_dir"], "dev") if q.id in wanted and q.type.startswith("AND")
    ]
    gold = {q.id: gold_numbers(q.gold, number) for q in queries}
    links = np.load(
        Path("indexes") / config["name"] / "whole" / f"links-{config['links']['per_document']}.npy"
    )
    first_search, usual = load_run(folder / "B8.npz"), load_run(folder / "B10.npz")

    quality = [link_quality(gold[q.id], links) for q in queries]
    unseen = {id: {doc for doc in gold[id] if doc >= 0} - set(first_search[id]) for id in gold}
    report = {
        "queries": len(queries),
        "share of links from a correct document that are correct": mean(q[0] for q in quality),
        "share of correct documents linked from another correct one": mean(q[1] for q in quality),
        "correct documents outside the first search's list": sum(map(len, unseen.values())),
        "share of correct documents among those scored": {"B10": share(gold, usual)},
    }
    for run in ("C-links", "C-random"):
        scored = load_run(folder / f"{run}.npz")
        added = {id: set(scored[id]) - set(usual[id]) for id in gold}
        dropped = {id: set(usual[id]) - set(scored[id]) for id in gold}
        report["share of correct documents among those scored"][run] = share(gold, scored)
        report[run] = {
            "documents swapped per query": mean(map(len, added.values())),
            "correct documents brought in": sum(len(added[id] & gold[id]) for id in gold),
            "correct documents pushed out": sum(len(dropped[id] & gold[id]) for id in gold),
            "unseen correct documents scored": sum(len(unseen[id] & set(scored[id])) for id in gold),
            "unseen correct documents in the top 100": sum(
                len(unseen[id] & set(scored[id][:100])) for id in gold
            ),
        }
    print(json.dumps(report, indent=2))
    (Path("results") / f"{folder.name}-links.json").write_text(json.dumps(report, indent=2))


def share(gold, run):
    return mean(len(docs & set(run[id])) / len(docs) for id, docs in gold.items())


if __name__ == "__main__":
    main()
