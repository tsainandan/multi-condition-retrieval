"""The test-set run of LateOn trained on QUEST (PLAN-3.md, section 15).

uv run python scripts/final_trained.py --config configs/pilot.yaml                                    (rehearsal)
uv run python scripts/final_trained.py --config configs/full.yaml --test configs/test.yaml --final

It trains on QUEST's training queries, then searches the validation queries. The test set is only opened
if the trained model beats plain LateOn there. Stopped runs can continue.
"""

import argparse
import json
from pathlib import Path

from train import BEFORE, TrainExperiment
from words import WordExperiment

from mcr.config import load_config
from mcr.data import gold_numbers, load_queries
from mcr.metrics import bootstrap_ci, paired_diff_ci, recall_at_k
from mcr.process import in_own_process
from mcr.runs import load_run
from mcr.train import shares_condition

RUN = "J-trained"
INDEX = "trained-final"


class FinalTraining(TrainExperiment):
    def train_final(self):
        """Train on the training queries only, with the settings that every part of test J chose."""
        rate = self.settings["final_rate"]
        folders = self._models("final", rate)
        if not Path(folders[-1]).exists():
            queries = [q for q in self.queries if q.id.startswith("train")]
            part = self.settings["parts"]  # a number that no part of test J used, for drawing documents
            losses = self._train(part, queries, rate, folders)
            save_report(self.config, queries=len(queries), loss=losses)


class TrainedSearch(WordExperiment):
    def search(self, model):
        if not self.path(RUN).exists():
            folder, limits = self.index_folder(INDEX), self.config["indexes"]["words"]
            self.index_and_search(INDEX, {"name": model}, folder, limits, self.queries, RUN)


def train_final(config):
    FinalTraining(config).train_final()


def search(config, final, model):
    TrainedSearch(config, final=final).search(model)


def report_path(config):
    return Path("results") / f"{config['name']}-final.json"


def save_report(config, **facts):
    path = report_path(config)
    old = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps(old | facts, indent=1))


def scores(run, queries, setup):
    """Recall@100 of a saved run for each query."""
    number = {title: i for i, title in enumerate(json.loads(setup.read_text())["titles"])}
    found = load_run(run)
    return [recall_at_k(gold_numbers(q.gold, number), found[q.id], 100) for q in queries]


def compare(trained, plain, seed):
    return {
        "queries": len(trained),
        "trained": bootstrap_ci(trained, seed),
        "plain": bootstrap_ci(plain, seed),
        "gain": paired_diff_ci(trained, plain, seed),
    }


def passes_validation(config, checked):
    """Whether the trained model beats plain LateOn on the validation queries, for certain."""
    before, after = Path("runs") / config["name"], Path("runs") / checked["name"]
    setup = after / "setup.json"
    ids = set(json.loads(setup.read_text())["queries"])
    queries = [q for q in load_queries(config["quest_dir"], "dev") if q.id in ids]
    result = compare(
        scores(after / f"{RUN}.npz", queries, setup),
        scores(before / f"{BEFORE}.npz", queries, setup),
        config["seed"],
    )
    save_report(config, validation=result)
    print(f"validation: {result}", flush=True)
    return result["gain"][1] > 0


def report_test(config):
    """The test queries together, and apart by whether training had one of their conditions."""
    runs = Path("runs") / config["name"]
    queries = load_queries(config["quest_dir"], config["queries"], final=True)
    trained, plain = (scores(runs / f"{run}.npz", queries, runs / "setup.json") for run in (RUN, BEFORE))
    seen = shares_condition(queries, load_queries(config["quest_dir"], "train"))
    groups = {
        "all": [True] * len(queries),
        "shares a condition with training": seen,
        "shares no condition with training": [not s for s in seen],
    }
    for name, wanted in groups.items():
        pick = [[score for score, w in zip(run, wanted) if w] for run in (trained, plain)]
        result = compare(*pick, config["seed"])
        save_report(config, **{name: result})
        print(f"{name}: {result}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--test", help="config of the test-set run")
    parser.add_argument("--final", action="store_true", help="needed to open the test set")
    args = parser.parse_args()
    if bool(args.test) != args.final:
        parser.error("--test and --final belong together")
    config = load_config(args.config)
    checks, rate = config["train"]["checks"], config["train"]["final_rate"]
    model = f"runs/{config['name']}/models/part-final-rate-{rate}-check-{checks}"
    checked = config | {
        "name": f"{config['name']}-validation",
        "queries": "val",
        "vectors_of": config["name"],
    }
    in_own_process(train_final, config)
    in_own_process(search, checked, False, model)
    if not passes_validation(config, checked):
        print("the trained model doesn't beat plain LateOn for certain, so the test set stays closed")
    elif args.test:
        test = load_config(args.test)
        in_own_process(search, test, args.final, model)
        report_test(test)


if __name__ == "__main__":
    main()
