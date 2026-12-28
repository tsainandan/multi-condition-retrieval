"""The test-set run of the reranker trained on QUEST (PLAN-5.md, section 11), after final_trained.py.

uv run python scripts/final_reranker.py --config configs/pilot.yaml                                    (rehearsal)
uv run python scripts/final_reranker.py --config configs/full.yaml --test configs/test.yaml --final

It trains on QUEST's training queries, then reranks the validation queries. The test set is only opened
if reranking beats the trained LateOn there. Training and scored queries are kept, so a stopped run can continue.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from reranker import BEFORE, PairScoring, RerankerExperiment
from words import WordExperiment

from mcr.config import load_config
from mcr.data import gold_numbers, load_queries
from mcr.metrics import bootstrap_ci, paired_diff_ci, recall_at_k
from mcr.process import in_own_process
from mcr.report import GROUPS, gain_is_real, query_scores
from mcr.runs import load_run, load_scores
from mcr.train import shares_condition

RUN = "M-reranked"
PUBLISHED = 0.495  # recall@100 over all queries, https://arxiv.org/abs/2503.01753


def last_part(config):
    """A number that no part of test M used, for the model that learns from every training query."""
    return config["train"]["parts"]


class FinalTraining(RerankerExperiment):
    def split(self, part):
        """Learn from the training queries only. Nothing is chosen anymore."""
        return [q for q in self.queries if q.id.startswith("train")], [], []

    def _searcher(self, part):
        """LateOn as trained for the last test-set run, on the same queries."""
        s = self.settings
        return {"name": self._models("final", s["final_rate"])[-1]}, self.index_folder("trained-final")


class RerankedSearch(PairScoring, WordExperiment):
    def rerank(self, model):
        """Rerank what the trained LateOn found for every query of this split."""
        if self.path(RUN).exists():
            return
        self._score_lists("M-scored", model, self.queries, load_run(self.path(BEFORE)))
        weight = self.config["train_reranker"]["final_weight"]
        self.save(RUN, self._mixed("M-scored", load_scores(self.path(BEFORE)), self.queries, weight))


def train_stage(config, stage):
    getattr(FinalTraining(config), stage)(last_part(config))


def rerank(config, final, model):
    RerankedSearch(config, final=final).rerank(model)


def compare(config, queries):
    """Both searches on these queries: recall for each query type, and what reranking adds."""
    runs, seed = Path("runs") / config["name"], config["seed"]
    titles = json.loads((runs / "setup.json").read_text())["titles"]
    number = {title: i for i, title in enumerate(titles)}
    gold = {q.id: gold_numbers(q.gold, number) for q in queries}
    after, before = (load_run(runs / f"{run}.npz") for run in (RUN, BEFORE))
    result = {}
    for group in GROUPS:
        entry = {}
        for k in (20, 50, 100):
            new, old = (
                list(query_scores(run, queries, gold, group, lambda g, r, k=k: recall_at_k(g, r, k)).values())
                for run in (after, before)
            )
            if not new:
                break
            entry |= {"queries": len(new), f"gain at {k}": paired_diff_ci(new, old, seed)}
            entry |= {f"reranked at {k}": float(np.mean(new)), f"trained LateOn at {k}": float(np.mean(old))}
        if entry:
            result[group] = entry | {"reranked at 100, 95% interval": bootstrap_ci(new, seed)[1:]}
    return result


def save_report(name, **facts):
    path = Path("results") / f"{name}-final-reranker.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps(old | facts, indent=1))


def show(title, result):
    print(title)
    for group, entry in result.items():
        gain = "{:+.1f} ({:+.1f} to {:+.1f})".format(*(100 * v for v in entry["gain at 100"]))
        old, new = entry["trained LateOn at 100"], entry["reranked at 100"]
        print(f"  {group} ({entry['queries']}): {old:.3f} -> {new:.3f}, {gain} points", flush=True)


def passes_validation(config, checked):
    """Whether reranking beats the trained LateOn on the validation queries, for certain."""
    ids = set(json.loads((Path("runs") / checked["name"] / "setup.json").read_text())["queries"])
    result = compare(checked, [q for q in load_queries(config["quest_dir"], "dev") if q.id in ids])
    save_report(config["name"], validation=result)
    show("validation", result)
    return result["ALL"]["gain at 100"][1] > 0


def report_test(config):
    """Apply the rules to the test queries, and split them by whether training had one of their conditions."""
    queries = load_queries(config["quest_dir"], config["queries"], final=True)
    seen = shares_condition(queries, load_queries(config["quest_dir"], "train"))
    everything = compare(config, queries)
    margin = config["train_reranker"]["margin"]
    rules = {
        "the gain is real": gain_is_real(
            everything["AND"]["gain at 100"], everything["ALL"]["gain at 100"], margin
        ),
        "beats the best published result": everything["ALL"]["reranked at 100, 95% interval"][0] > PUBLISHED,
    }
    parts = {
        "all test queries": everything,
        "shares a condition with training": compare(config, [q for q, s in zip(queries, seen) if s]),
        "shares no condition with training": compare(config, [q for q, s in zip(queries, seen) if not s]),
    }
    save_report(config["name"], rules=rules, **parts)
    for title, result in parts.items():
        show(title, result)
    print(f"rules: {rules}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--test", help="config of the test-set run")
    parser.add_argument("--final", action="store_true", help="needed to open the test set")
    args = parser.parse_args()
    if bool(args.test) != args.final:
        parser.error("--test and --final belong together")
    config = load_config(args.config)
    check = config["train_reranker"]["checks"]
    model = f"runs/{config['name']}/models/reranker-part-{last_part(config)}-check-{check}"
    checked = config | {
        "name": f"{config['name']}-validation",
        "queries": "val",
        "vectors_of": config["name"],
    }
    in_own_process(train_stage, config, "lists")
    in_own_process(train_stage, config, "train_pairs")
    in_own_process(rerank, checked, False, model)
    if not passes_validation(config, checked):
        print("reranking doesn't beat the trained LateOn for certain, so the test set stays closed")
    elif args.test:
        test = load_config(args.test)
        in_own_process(rerank, test, args.final, model)
        report_test(test)


if __name__ == "__main__":
    main()
