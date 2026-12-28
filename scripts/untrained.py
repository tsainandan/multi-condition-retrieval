"""How much of the gain comes from training? The published models on the development queries (PLAN-10.md, section 3).

uv run python scripts/untrained.py --config configs/pilot.yaml     (after reranker.py)
uv run python scripts/untrained.py --config configs/full.yaml

The published reranker reads the best 300 documents of the published LateOn, then those of the trained one.
Scored queries are kept, so a stopped run can continue.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from reranker import RerankerExperiment

from mcr.config import load_config
from mcr.metrics import bootstrap_ci, paired_diff_ci, recall_at_k
from mcr.process import in_own_process
from mcr.report import GROUPS, query_scores
from mcr.runs import load_run, load_scores

FIRST = {"published": "D-words", "trained": "J-trained"}  # each LateOn's own results


class UntrainedExperiment(RerankerExperiment):
    def read(self, which):
        """Score this LateOn's results. A pair that the other list already needed isn't scored again."""
        known = {}
        for other in FIRST:
            path = self._partial(f"U-scored-{other}")
            for row in map(json.loads, path.read_text().splitlines()) if path.exists() else ():
                known[row["query"]] = known.get(row["query"], {}) | dict(zip(row["docs"], row["scores"]))
        found = load_run(self.path(FIRST[which]))
        self._score_lists(f"U-scored-{which}", self.pair_model, self.queries, found, known)

    def at(self, which, weight):
        """Both scores combined, with the reranker counting for `weight` everywhere."""
        first = load_scores(self.path(FIRST[which]))
        mixed = self._mixed(f"U-scored-{which}", first, self.queries, weight)
        return {id: docs for id, (docs, _) in mixed.items()}

    def ordered(self, which):
        """Both scores combined. As for the trained reranker, each part's weight is chosen on the queries
        kept aside there, which share no condition with those it is used for."""
        first, name = load_scores(self.path(FIRST[which])), f"U-scored-{which}"
        result, weights = {}, []
        for part in range(self.settings["parts"]):
            _, aside, scored = self.split(part)
            found = {}
            for weight in self.how["weights"]:  # a lower weight wins ties
                mixed = self._mixed(name, first, aside, weight)
                found[weight] = self._recall({id: docs for id, (docs, _) in mixed.items()})
            weights.append(max(found, key=found.get))
            mixed = self._mixed(name, first, scored, weights[-1])
            result |= {id: docs for id, (docs, _) in mixed.items()}
        return result, weights

    def report(self):
        seed = self.config["seed"]
        runs, weights = {f"{which} LateOn": load_run(self.path(run)) for which, run in FIRST.items()}, {}
        for which in FIRST:
            name = f"{which} LateOn + published reranker"
            runs[name], weights[name] = self.ordered(which)
            fixed = self.how["final_weight"]  # what the tool uses
            runs[f"{name}, {fixed:.0%}"] = self.at(which, fixed)
        everything = "trained LateOn + trained reranker"
        runs[everything] = load_run(self.path("M-reranked"))
        questions = {
            "all training": (everything, "published LateOn + published reranker"),
            "training the reranker": (everything, "trained LateOn + published reranker"),
            "training the reranker, both at 75%": (everything, "trained LateOn + published reranker, 75%"),
            "the published reranker on the published LateOn": (
                "published LateOn + published reranker",
                "published LateOn",
            ),
            "the published reranker on the trained LateOn": (
                "trained LateOn + published reranker",
                "trained LateOn",
            ),
        }
        result = {}
        for group in GROUPS:
            scores = {
                (name, k): list(
                    query_scores(
                        run, self.queries, self.gold, group, lambda g, r, k=k: recall_at_k(g, r, k)
                    ).values()
                )
                for name, run in runs.items()
                for k in (100, 20)
            }
            if not scores[everything, 100]:
                continue
            result[group] = {"queries": len(scores[everything, 100])}
            for k in (100, 20):
                result[group][f"recall@{k}"] = {name: bootstrap_ci(scores[name, k], seed) for name in runs}
                result[group][f"gain at {k} from"] = {
                    question: paired_diff_ci(scores[new, k], scores[old, k], seed)
                    for question, (new, old) in questions.items()
                }
        out = Path("results") / f"{self.config['name']}-untrained.json"
        out.write_text(json.dumps({"weights of each part": weights, "groups": result}, indent=1))
        print(f"weights: {weights}")
        for group, entry in result.items():
            print(f"{group} ({entry['queries']})")
            for name, (average, low, high) in entry["recall@100"].items():
                print(f"  {name}: {average:.3f} ({low:.3f} to {high:.3f})")
            for question, gain in entry["gain at 100 from"].items():
                average, low, high = 100 * np.array(gain)
                print(f"  from {question}: {average:+.1f} ({low:+.1f} to {high:+.1f})")


def stage(config, name, *args):
    getattr(UntrainedExperiment(config), name)(*args)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", required=True)
    config = load_config(parser.parse_args().config)
    for which in FIRST:
        in_own_process(stage, config, "read", which)
    in_own_process(stage, config, "report")


if __name__ == "__main__":
    main()
