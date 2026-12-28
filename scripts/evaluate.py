"""Score every saved run and compare split queries with whole ones.

uv run python scripts/evaluate.py runs/pilot        (the test set also needs --final)
"""

import json
import sys
from pathlib import Path

from mcr.data import gold_numbers, load_queries
from mcr.metrics import bootstrap_ci, mrecall_at_k, paired_diff_ci, recall_at_k
from mcr.report import GROUPS, query_scores
from mcr.runs import load_run

CUTOFFS = (20, 50, 100, 300, 1000)
# The fair test of splitting the query: same documents, same wording.
COMPARISONS = [
    (f"{split}-{how}", f"{whole}c")
    for whole, split in (("B2", "B5"), ("B3", "B6"), ("B4", "B7"))
    for how in ("average", "minimum")
]
# Does splitting the documents help, and do the strongest methods really differ?
COMPARISONS += [("B3", "B2"), ("B4", "B2"), ("B4", "B3"), ("B9", "B8"), ("B10", "B8"), ("B10", "B9")]
# Revised plan, stage 1: attention and links against their matching baselines, then against random links.
COMPARISONS += [
    (run, "B4c") for run in ("A-attention", "A-soft-only", "A-mix-only", "B-links", "B-neighbours-only")
]
COMPARISONS += [("B-document-only", "B4c"), ("B-links", "A-attention"), ("B-links", "B-random")]
COMPARISONS += [("B-neighbours-only", "B-random-neighbours-only"), ("B-links", "B9"), ("B-links", "B9c")]
COMPARISONS += [("C-links", "B10"), ("C-random", "B10"), ("C-links", "C-random")]
# Test D: one vector per word piece against one per text, then for context against earlier methods.
WORD_COMPARISONS = [("D-words", "D-one-vector"), ("D-words-300", "D-one-vector-300")]
COMPARISONS += WORD_COMPARISONS + [("D-words", "D-words-300"), ("D-one-vector", "D-one-vector-300")]
COMPARISONS += [("D-words", "B2"), ("D-words", "B3"), ("D-words", "B10")]
# Added after seeing the result: how much comes from the model alone, with one vector per document.
COMPARISONS += [("D-one-vector", "B2")]
# Test E: the same reranker on a better first search, then against that first search alone.
RERANK_COMPARISONS = [("E-reranked", "B10"), ("E-reranked", "D-words")]
COMPARISONS += RERANK_COMPARISONS
# Round 1 of PLAN-3.md, against LateOn reranked (E), a control with shuffled marks, and LateOn alone.
ROUND_1 = [("F-learned", "E-reranked"), ("F-learned", "F-shuffled"), ("F-shuffled", "E-reranked")]
ROUND_1 += [("G-conditions", "E-reranked"), ("H-all-types", "D-words")]
COMPARISONS += ROUND_1
# Test J: LateOn trained on QUEST against plain LateOn. Each part is scored by a model that never saw it.
TRAINED = [(run, "D-words") for run in ("J-part-0", "J-part-1", "J-part-2", "J-trained")]
# Then reranked, against plain LateOn reranked (rule 4 of test J), against no reranking, and against B10.
TRAINED_RERANKED = [("J-reranked", other) for other in ("E-reranked", "J-trained", "B10")]
TRAINED_RERANKED += [("J-trained", "B10")]
# Added after seeing the result: the trained model alone against plain LateOn reranked.
TRAINED += [("J-trained", "H-all-types")]
COMPARISONS += TRAINED + TRAINED_RERANKED
EVERY_TYPE = [*WORD_COMPARISONS, ("H-all-types", "D-words"), *TRAINED]


def main():
    folder = Path(sys.argv[1])
    setup = json.loads((folder / "setup.json").read_text())
    seed = setup["config"]["seed"]
    number = {title: i for i, title in enumerate(setup["titles"])}
    wanted = set(setup["queries"])
    split = setup["config"].get("queries", "dev")
    loaded = load_queries(setup["config"]["quest_dir"], split, final="--final" in sys.argv)
    queries = [q for q in loaded if q.id in wanted]
    gold = {q.id: gold_numbers(q.gold, number) for q in queries}
    complete = {q.id: gold_numbers(q.gold_complete, number) for q in queries}
    runs = {p.stem: load_run(p) for p in sorted(folder.glob("*.npz")) if not p.stem.startswith("conditions")}

    def scores(run, group, k=100, gold=gold, metric=recall_at_k):
        return list(query_scores(runs[run], queries, gold, group, lambda g, r: metric(g, r, k)).values())

    def difference(first, second, group, k=100):
        """Compares the two runs on the queries that both of them cover."""
        shared = [q for q in queries if q.id in runs[first] and q.id in runs[second]]
        ours, theirs = (
            list(query_scores(runs[run], shared, gold, group, lambda g, r: recall_at_k(g, r, k)).values())
            for run in (first, second)
        )
        return paired_diff_ci(ours, theirs, seed)

    report = {"config": setup["config"], "runs": {}, "comparisons": {}}
    for run, found in runs.items():
        report["runs"][run] = {}
        for group in GROUPS:
            if not scores(run, group) or (group == "ALL" and len(found) < len(queries)):
                continue
            entry = {"queries": len(scores(run, group))}
            entry |= {f"recall@{k}": sum(v) / len(v) for k in CUTOFFS for v in [scores(run, group, k)]}
            entry["recall@100 95% interval"] = bootstrap_ci(scores(run, group), seed)[1:]
            entry["mrecall@100"] = bootstrap_ci(scores(run, group, metric=mrecall_at_k), seed)[0]
            rated = scores(run, group, gold=complete)
            if rated:
                entry["complete-evidence recall@100"] = sum(rated) / len(rated)
                entry["complete-evidence queries"] = len(rated)
            report["runs"][run][group] = entry
    for first, second in COMPARISONS:
        if first in runs and second in runs:
            # Tests D and H also cover the other query types.
            groups = GROUPS if (first, second) in EVERY_TYPE else ("AND", "AND-2", "AND-3")
            report["comparisons"][f"{first} minus {second}"] = {
                group: difference(first, second, group) for group in groups if scores(first, group)
            }

    for first, second in WORD_COMPARISONS + RERANK_COMPARISONS + ROUND_1 + TRAINED + TRAINED_RERANKED:
        if first in runs and second in runs:
            report.setdefault("comparisons at other cutoffs", {})[f"{first} minus {second}"] = {
                f"recall@{k}": difference(first, second, "AND", k) for k in CUTOFFS
            }

    out = Path("results") / f"{folder.name}.json"
    out.write_text(json.dumps(report, indent=2))
    print_tables(report)
    print(f"\nsaved to {out}")


def print_tables(report):
    print("Recall@100 (95% interval) on AND queries\n")
    print("| Run | AND | 2 conditions | 3 conditions | All correct found | Complete evidence |")
    print("|---|---|---|---|---|---|")
    for run, groups in report["runs"].items():
        main = groups["AND"]
        low, high = main["recall@100 95% interval"]
        cells = [f"{main['recall@100']:.3f} ({low:.3f}-{high:.3f})"]
        cells += [f"{groups[g]['recall@100']:.3f}" if g in groups else "-" for g in ("AND-2", "AND-3")]
        cells += [
            f"{main['mrecall@100']:.3f}",
            f"{main.get('complete-evidence recall@100', float('nan')):.3f}",
        ]
        print(f"| {run} | " + " | ".join(cells) + " |")
    print("\nDifferences in recall@100 (95% interval)\n")
    for name, parts in [
        *report["comparisons"].items(),
        *report.get("comparisons at other cutoffs", {}).items(),
    ]:
        print(
            f"- {name}: "
            + "; ".join(f"{part} {m:+.3f} ({l:+.3f} to {h:+.3f})" for part, (m, l, h) in parts.items())
        )


if __name__ == "__main__":
    main()
