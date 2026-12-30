"""How good are the first 20 results today, and how much better could a perfect order make them? (for PLAN-18.md)

uv run python scripts/planning/first_page.py      (after knows.py, no GPU, less than a minute)

All from saved results of the development searches. A perfect order puts every correct document that is among the
first 20, 50, 100 or 300 results at the top. It needs the correct answers, so it is an upper limit and not a method.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")

from knows import KnowsExperiment, percent

from mcr.config import load_config
from mcr.metrics import bootstrap_ci, paired_diff_ci, recall_at_k
from mcr.runs import load_run

OUT, FIRST, DEPTHS = Path("results/plan18-first-page.json"), 20, (20, 50, 100, 300)


def perfect(ranked, gold, depth):
    """The same results, with the correct ones among the first `depth` at the top."""
    head = ranked[:depth]
    return [d for d in head if d in gold] + [d for d in head if d not in gold] + ranked[depth:]


def main():
    assert perfect([1, 2, 3, 4], {3, 4}, 3) == [3, 1, 2, 4]
    e = KnowsExperiment(load_config("configs/knows.yaml"))
    today, before = load_run(e.path("M-reranked")), load_run(e.path("J-trained"))
    asked = {t["query"] for t in e._tasks()["know"]}
    written = {t["query"] for t in e._tasks()["write"]}
    out = {}
    for group in ("AND", "ONE", "OR", "NOT", "ALL"):
        some = [q for q in e.queries if group == "ALL" or q.type.startswith(group)]
        gold = {q.id: set(e.numbers(q)) for q in some}
        now = [recall_at_k(gold[q.id], today[q.id], FIRST) for q in some]
        old = [recall_at_k(gold[q.id], before[q.id], FIRST) for q in some]
        best = {
            n: [recall_at_k(gold[q.id], perfect(today[q.id], gold[q.id], n), FIRST) for q in some]
            for n in DEPTHS
        }
        right = [len(gold[q.id] & set(today[q.id][:FIRST])) for q in some]
        gain = np.array(now) - np.array(old)
        out[group] = {
            "searches": len(some),
            "correct documents per search, median": float(np.median([len(g) for g in gold.values()])),
            "correct ones in the first 20": round(float(np.mean(right)), 1),
            "searches with none in the first 20": round(100 * float(np.mean([r == 0 for r in right])), 1),
            "recall@20": {
                "the search alone": percent(bootstrap_ci(old, 0)),
                "today": percent(bootstrap_ci(now, 0)),
                "what the reranker brought": percent(paired_diff_ci(now, old, 0)),
            }
            | {f"perfect order of the first {n}": round(100 * float(np.mean(v)), 1) for n, v in best.items()},
            # How exactly a change like the reranker's can be measured with this many searches
            "half of the interval, points": {
                n: round(100 * 1.96 * float(gain.std()) / n**0.5, 1) for n in (50, 100, 150, 200, 300)
            },
        }
        if group == "AND":
            ids = {q.id for q in some}
            out[group]["not asked about in PLAN-17"] = len(ids - asked)
            out[group]["in neither stage of PLAN-17"] = len(ids - asked - written)
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
