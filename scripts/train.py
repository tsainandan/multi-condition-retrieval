"""Test J in PLAN-3.md: train LateOn on QUEST, scored only on queries whose conditions it never saw.

uv run python scripts/train.py --config configs/pilot.yaml [--part 0]
uv run python scripts/train.py --config configs/pilot.yaml --rerank     (after every part, if training helped)

Finished models, blocks of documents and parts are kept, so a stopped run can continue.
"""

import argparse
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from run import DEVICE
from words import WordExperiment

from mcr.config import load_config
from mcr.data import gold_numbers
from mcr.metrics import recall_at_k
from mcr.models import WordEmbedder, WordTrainer
from mcr.process import in_own_process
from mcr.runs import load_run, load_scores
from mcr.train import draw, order_of_queries, split_by_condition

BEFORE = "D-words"  # plain LateOn
KEPT_ASIDE = "recall@100 on the queries kept aside"


class TrainExperiment(WordExperiment):
    def __init__(self, config):
        super().__init__(config)
        self.settings = config["train"]
        self.limits = config["indexes"]["words"]
        self.plain = config["models"]["words"]
        number = {title: i for i, title in enumerate(self.documents.titles)}
        self.gold = {q.id: gold_numbers(q.gold, number) for q in self.queries}
        self.found = {
            id: docs[: config["rerank"]["candidates"]] for id, docs in load_run(self.path(BEFORE)).items()
        }

    def split(self, part):
        """Queries to learn from, to choose settings with, and to score. They share no conditions."""
        seed = self.config["seed"]
        own = split_by_condition(self.queries, self.settings["parts"], seed) == part
        rest = [q for q, scored in zip(self.queries, own) if not scored]
        inner = split_by_condition(rest, self.settings["inner_parts"], seed) == 0
        return (
            [q for q, check in zip(rest, inner) if not check],
            [q for q, check in zip(rest, inner) if check],
            [q for q, scored in zip(self.queries, own) if scored],
        )

    def train(self, part, rate):
        """Train on the other parts at one learning rate."""
        folders = self._models(part, rate)
        if self.path(f"J-part-{part}").exists() or all(Path(folder).exists() for folder in folders):
            return
        losses = self._train(part, self.split(part)[0], rate, folders)
        report = self._report(part)
        report.setdefault("loss", {})[str(rate)] = losses
        self._save_report(part, report)

    def try_model(self, part, rate, check):
        """How much a trained model finds for the queries kept aside."""
        folder = self._models(part, rate)[check]
        report = self._report(part)
        found = report.setdefault(KEPT_ASIDE, {})
        if self.path(f"J-part-{part}").exists() or folder in found:
            return
        found[folder] = self._recall(self._search_pool(folder, self.split(part)[1]))
        self._save_report(part, report)

    def choose(self, part):
        """The model that finds most for the queries kept aside, among the trained ones and plain LateOn."""
        if self.path(f"J-part-{part}").exists():
            return
        learn_from, choose_with, _ = self.split(part)
        report = self._report(part) | {"queries": [len(learn_from), len(choose_with)]}
        ranked = load_run(self.path(BEFORE))
        # Plain LateOn comes first, so it wins ties.
        found = {"untrained": self._recall({q.id: ranked[q.id] for q in choose_with})} | report[KEPT_ASIDE]
        report |= {KEPT_ASIDE: found, "chosen": max(found, key=found.get)}
        self._save_report(part, report)
        print(f"part {part}: {found}", flush=True)

    def search(self, part):
        """Search all documents for this part's queries with the chosen model."""
        run = f"J-part-{part}"
        if self.path(run).exists():
            return
        best, scored = self._report(part)["chosen"], self.split(part)[2]
        if best == "untrained":
            results = load_scores(self.path(BEFORE))
            self.save(run, {q.id: (list(results[q.id]), list(results[q.id].values())) for q in scored})
        else:
            folder = self.index_folder(f"trained-{part}")
            self.index_and_search(f"trained-{part}", {"name": best}, folder, self.limits, scored, run)

    def _models(self, part, rate):
        """Where the model is saved at each check."""
        checks = range(1, self.settings["checks"] + 1)
        return [str(self.runs / "models" / f"part-{part}-rate-{rate}-check-{check}") for check in checks]

    def _report_path(self, part):
        return Path("results") / f"{self.config['name']}-train-part-{part}.json"

    def _report(self, part):
        path = self._report_path(part)
        return json.loads(path.read_text()) if path.exists() else {}

    def _save_report(self, part, report):
        self._report_path(part).write_text(json.dumps(report, indent=1))

    def _recall(self, results):
        return float(np.mean([recall_at_k(self.gold[id], docs, 100) for id, docs in results.items()]))

    def _train(self, part, queries, rate, folders):
        """Train for the set number of steps, saving the model at each check. Returns the average losses."""
        order = self._order(len(queries), self.settings["steps"])
        batches = [[queries[i] for i in picked] for picked in order]
        # The same documents for every rate.
        return self._learn(f"part {part} rate {rate}", f"train-{part}-{rate}", batches, rate, folders, part)

    def _order(self, n, steps):
        return order_of_queries(n, min(self.settings["per_step"], n), steps, self.config["seed"])

    def _learn(self, label, log, batches, rate, folders, draws, model=None, found=None, save_every=None):
        """One training step per batch of queries, starting from `model` (plain LateOn if not given).

        `folders` get the model at equal distances. `draws` sets which documents are drawn, the wrong ones from
        `found`. With `save_every`, a stopped training continues from its last saved step.
        """
        s, found, steps = self.settings, found or self.found, len(batches)
        rng = np.random.default_rng([self.config["seed"], draws])
        trainer = WordTrainer(
            **(model or self.plain),
            device=DEVICE,
            max_tokens=self.limits["max_tokens"],
            rate=rate,
            steps=steps,
            temperature=s["temperature"],
            token_budget=s["token_budget"],
        )
        state, done, losses = self.runs / "models" / f"{log}-state.pt", 0, []
        state.parent.mkdir(exist_ok=True)
        if save_every and state.exists():
            saved = trainer.load_state(state)
            done, losses, rng.bit_generator.state = saved["done"], saved["losses"], saved["random"]
        start, every = time.time(), steps // len(folders)
        for step, batch in enumerate(batches[done:], done + 1):
            drawn = [
                draw({d for d in self.gold[q.id] if d >= 0}, found[q.id], s["correct"], s["wrong"], rng)
                for q in batch
            ]
            docs = sorted({doc for correct, wrong in drawn for doc in correct + wrong})
            # A document drawn for one query can be correct for another.
            correct = torch.tensor([[doc in self.gold[q.id] for doc in docs] for q in batch], device=DEVICE)
            losses.append(trainer.step([q.text for q in batch], [self.text(doc) for doc in docs], correct))
            if step % 25 == 0 or step == steps:
                print(f"{label} step {step}: loss {np.mean(losses[-25:]):.3f}", flush=True)
            if step % every == 0:
                trainer.model.save_pretrained(folders[step // every - 1])
            if save_every and step % save_every == 0 and step < steps:
                trainer.save_state(state, done=step, losses=losses, random=rng.bit_generator.state)
                self.log(log, seconds=time.time() - start)
                start = time.time()
        self.log(log, seconds=time.time() - start)
        state.unlink(missing_ok=True)
        return [round(float(np.mean(losses[max(0, i - 25) : i])), 3) for i in [*range(25, steps, 25), steps]]

    def _search_pool(self, model, queries):
        """Search only what plain LateOn found for these queries, plus their correct documents."""
        pool = {doc for q in queries for doc in [*self.found[q.id], *self.gold[q.id]] if doc >= 0}
        pool = sorted(pool)
        embedder = WordEmbedder(model, device=DEVICE)
        self.index_folder("pool").parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self.index_folder("pool").parent) as folder:
            self.embed_words(embedder, folder, {"name": model}, self.limits, pool)
            ids, _ = self.search_words(embedder, folder, queries)
        return {q.id: [pool[i] for i in row] for q, row in zip(queries, ids.tolist())}

    def join(self):
        """One run with every part, once all are finished."""
        paths = [self.path(f"J-part-{part}") for part in range(self.settings["parts"])]
        if all(path.exists() for path in paths) and not self.path("J-trained").exists():
            joined = {id: scores for path in paths for id, scores in load_scores(path).items()}
            self.save("J-trained", {id: (list(s), list(s.values())) for id, s in joined.items()})

    def rerank_trained(self):
        """The trained models' results, reranked for the AND queries as in test E."""
        reuse = ["B10", "C-links", "C-random", "H-all-types"]
        self.rerank_run("rerank-trained", "J-trained", "J-reranked", reuse)


def run_stage(config, stage, *args):
    getattr(TrainExperiment(config), stage)(*args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--part", nargs="+", type=int)
    parser.add_argument("--rerank", action="store_true", help="only rerank the finished parts")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.rerank:
        in_own_process(run_stage, config, "rerank_trained")
        return
    settings = config["train"]
    for part in args.part if args.part is not None else range(settings["parts"]):
        for rate in settings["rates"]:
            in_own_process(run_stage, config, "train", part, rate)
            for check in range(settings["checks"]):
                in_own_process(run_stage, config, "try_model", part, rate, check)
        in_own_process(run_stage, config, "choose", part)
        in_own_process(run_stage, config, "search", part)
    in_own_process(run_stage, config, "join")


if __name__ == "__main__":
    main()
