"""Test M in PLAN-5.md: train a reranker on QUEST, scored only on queries whose conditions it never saw.

uv run python scripts/reranker.py --config configs/pilot.yaml [--part 0]     (after train.py)
uv run python scripts/reranker.py --config configs/full.yaml --report        (only score finished parts)

Finished stages, steps of training and scored queries are kept, so a stopped run can continue.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from run import DEVICE
from train import TrainExperiment

from mcr.config import load_config
from mcr.metrics import bootstrap_ci, paired_diff_ci, recall_at_k
from mcr.models import PairReranker, PairTrainer, WordEmbedder
from mcr.process import in_own_process
from mcr.report import GROUPS, query_scores
from mcr.rerank import best_first, each_query, mix, only_new
from mcr.runs import load_run, load_scores
from mcr.train import draw, order_of_queries

BEFORE = "J-trained"


class PairScoring:
    """Reranking with a trained reranker, for any experiment that searches."""

    def _score_lists(self, name, model, queries, found, known=None, depth=None):
        """Score the top documents of each query, saving after every query. `known` scores are reused.

        `model` is a folder, or the name and revision of a published model. `depth` is how many documents
        of each list to score, if not as many as the config says.
        """
        model = model if isinstance(model, dict) else {"name": str(model)}
        model, text = PairReranker(**model, device=DEVICE), {q.id: q.text for q in queries}
        limits, budget = self.config["rerank"], self.config["train_reranker"]["token_budget"]

        def read(id, docs):
            texts = [self.text(doc) for doc in docs]
            return model.score(text[id], texts, limits["max_doc_tokens"], budget).tolist()

        score = only_new(read, known or {})

        def work(id):
            docs = found[id][: depth or limits["candidates"]]
            return docs, score(id, docs)

        start = time.time()
        try:
            each_query(list(text), work, self._partial(name))
        finally:
            self.log(name, seconds=time.time() - start)

    def _mixed(self, name, first, queries, weight):
        """The scored lists in their new order, followed by the documents nobody reranked."""
        scored = {}
        for line in self._partial(name).read_text().splitlines():
            row = json.loads(line)
            scored[row["query"]] = row["docs"], row["scores"]
        results = {}
        for q in queries:
            docs, scores = scored[q.id]
            ranked, values = best_first(docs, mix([first[q.id][doc] for doc in docs], scores, weight))
            results[q.id] = ranked, values
        return results

    def _partial(self, name):
        return self.runs / f"{name}_partial.jsonl"


class RerankerExperiment(PairScoring, TrainExperiment):
    mark = "M"  # the start of this test's file names
    folder = "reranker"

    def __init__(self, config):
        super().__init__(config)
        self.how = config["train_reranker"]
        self.pair_model = config["models"]["pairs"]
        self.candidates = config["rerank"]["candidates"]
        self.max_doc_tokens = config["rerank"]["max_doc_tokens"]

    def lists(self, part):
        """This part's trained LateOn searches for the queries it learned from and those kept aside."""
        run = f"M-lists-{part}"
        if self.path(run).exists():
            return
        learn_from, choose_with, _ = self.split(part)
        model, folder = self._searcher(part)
        embedder = WordEmbedder(**model, device=DEVICE)
        start, queries = time.time(), learn_from + choose_with
        ids, scores = self.search_words(embedder, folder, queries)
        rows = zip(queries, ids.tolist(), scores.tolist())
        self.save(run, {q.id: (docs, values) for q, docs, values in rows})
        self.log(run, seconds=time.time() - start)

    def _searcher(self, part):
        """This part's LateOn, and the folder with its vectors."""
        chosen = self._report(part)["chosen"]
        if chosen == "untrained":
            return self.plain, self.index_folder("words")
        return {"name": chosen}, self.index_folder(f"trained-{part}")

    def train_pairs(self, part):
        """Train on this part's learning queries, saving the model at each check."""
        folders = [self._model(part, check) for check in range(1, self.how["checks"] + 1)]
        if all(folder.exists() for folder in folders):
            return
        queries, found = self.split(part)[0], load_run(self.path(f"M-lists-{part}"))
        losses = self._train_pairs(
            f"{self.mark}-train-{part}", self.pair_model, queries, found, folders, self.how, part
        )
        self._save_report_m(part, self._report_m(part) | {"loss": losses})

    def _train_pairs(self, name, model, queries, found, folders, s, draws):
        """Train `model` on these queries and their lists, for the steps in `s`, saving it in `folders` at
        equal distances. `draws` sets which documents are drawn. Returns the average losses."""
        rng = np.random.default_rng([self.config["seed"], draws])
        trainer = PairTrainer(
            **model,
            device=DEVICE,
            max_doc_tokens=self.max_doc_tokens,
            rate=s["rate"],
            steps=s["steps"],
            token_budget=s["token_budget"],
        )
        state = self.runs / "models" / f"{name}-state.pt"
        state.parent.mkdir(exist_ok=True)
        done, losses = 0, []
        if state.exists():
            saved = trainer.load_state(state)
            done, losses, rng.bit_generator.state = saved["done"], saved["losses"], saved["random"]
        order = order_of_queries(
            len(queries), min(s["per_step"], len(queries)), s["steps"], self.config["seed"]
        )
        start, every = time.time(), s["steps"] // len(folders)
        for step, picked in enumerate(order[done:], done + 1):
            batch = []
            for q in (queries[i] for i in picked):
                gold = {doc for doc in self.gold[q.id] if doc >= 0}
                correct, wrong = draw(gold, found[q.id][: self.candidates], s["correct"], s["wrong"], rng)
                docs = correct + wrong
                batch.append((q.text, [self.text(doc) for doc in docs], [doc in gold for doc in docs]))
            losses.append(trainer.step(batch))
            if step % 25 == 0 or step == s["steps"]:
                print(
                    f"{name} step {step}: loss {np.mean(losses[-25:]):.3f}, "
                    f"{time.time() - start:.0f} seconds",
                    flush=True,
                )
            if step % every == 0:
                trainer.model.save_pretrained(str(folders[step // every - 1]))
            if step % s["save_every"] == 0 and step < s["steps"]:
                trainer.save_state(state, done=step, losses=losses, random=rng.bit_generator.state)
                self.log(name, seconds=time.time() - start)
                start = time.time()
        self.log(name, seconds=time.time() - start)
        state.unlink(missing_ok=True)
        return [round(float(np.mean(losses[i : i + 25])), 3) for i in range(0, len(losses), 25)]

    def try_check(self, part, check):
        """Score the lists of the queries kept aside with one of the trained models."""
        found = load_run(self.path(f"M-lists-{part}"))
        self._score_lists(
            f"{self.mark}-aside-{part}-check-{check}", self._model(part, check), self.split(part)[1], found
        )

    def choose_mix(self, part):
        """Pick the check and the weight that find most for the queries kept aside."""
        aside = self.split(part)[1]
        first = load_scores(self.path(f"M-lists-{part}"))
        found = {}
        for weight in self.how["weights"]:  # a lower weight, then an earlier check, wins ties
            for check in range(1, self.how["checks"] + 1):
                results = self._mixed(f"{self.mark}-aside-{part}-check-{check}", first, aside, weight)
                found[f"{check}|{weight}"] = self._recall({id: docs for id, (docs, _) in results.items()})
        best = max(found, key=found.get)
        check, weight = best.split("|")
        report = self._report_m(part) | {"recall@100 on the queries kept aside (check|weight)": found}
        self._save_report_m(part, report | {"check": int(check), "weight": float(weight)})
        print(f"part {part}: chose check {check}, weight {weight}: {found}", flush=True)

    def score_part(self, part):
        """Rerank J-trained for this part's queries, AND queries first."""
        queries = sorted(self.split(part)[2], key=lambda q: not q.type.startswith("AND"))
        report = self._report_m(part)
        name = f"M-scored-{part}"
        self._score_lists(name, self._model(part, report["check"]), queries, load_run(self.path(BEFORE)))
        self.save(
            f"M-part-{part}", self._mixed(name, load_scores(self.path(BEFORE)), queries, report["weight"])
        )

    def _model(self, part, check):
        return self.runs / "models" / f"{self.folder}-part-{part}-check-{check}"

    def _report_m(self, part):
        path = self._report_path_m(part)
        return json.loads(path.read_text()) if path.exists() else {}

    def _save_report_m(self, part, report):
        self._report_path_m(part).write_text(json.dumps(report, indent=1))

    def _report_path_m(self, part):
        return Path("results") / f"{self.config['name']}-{self.folder}-part-{part}.json"

    def report(self):
        """Compare the finished parts with J-trained on the same queries."""
        parts = [p for p in range(self.settings["parts"]) if self.path(f"M-part-{p}").exists()]
        after, alone = {}, {}
        for part in parts:
            after |= load_run(self.path(f"M-part-{part}"))
            queries = self.split(part)[2]
            only = self._mixed(f"M-scored-{part}", load_scores(self.path(BEFORE)), queries, 1)
            alone |= {id: docs for id, (docs, _) in only.items()}
        if len(parts) == self.settings["parts"]:
            joined = {}
            for part in parts:
                joined |= {
                    id: (list(s), list(s.values()))
                    for id, s in load_scores(self.path(f"M-part-{part}")).items()
                }
            self.save("M-reranked", joined)
        before = {id: docs for id, docs in load_run(self.path(BEFORE)).items() if id in after}
        seed, result = self.config["seed"], {}
        runs = {"J-trained": before, "M-reranked": after, "reranker alone": alone}
        for group in GROUPS:
            entry = {}
            for name, run in runs.items():
                scores = {
                    k: list(
                        query_scores(
                            run, self.queries, self.gold, group, lambda g, r, k=k: recall_at_k(g, r, k)
                        ).values()
                    )
                    for k in (20, 50, 100)
                }
                if not scores[100]:
                    break
                entry[name] = {f"recall@{k}": float(np.mean(v)) for k, v in scores.items()}
                entry[name]["recall@100 95% interval"] = bootstrap_ci(scores[100], seed)[1:]
                if name == "J-trained":
                    base = scores
                else:
                    entry[name] |= {
                        f"gain at {k}": paired_diff_ci(scores[k], base[k], seed) for k in (20, 50, 100)
                    }
            else:
                result[group] = {"queries": len(base[100])} | entry
        average, low, _ = result["AND"]["M-reranked"]["gain at 100"]
        passes = len(parts) == self.settings["parts"] and average >= self.how["margin"] and low > 0
        out = Path("results") / f"{self.config['name']}-reranker.json"
        out.write_text(
            json.dumps({"settings": self.how, "parts": parts, "passes": passes, "groups": result}, indent=1)
        )
        for group, entry in result.items():
            cells = []
            for name in ("M-reranked", "reranker alone"):
                gain = "{:+.1f} ({:+.1f} to {:+.1f})".format(*(100 * v for v in entry[name]["gain at 100"]))
                cells.append(f"{name} {entry[name]['recall@100']:.3f}, {gain}")
            print(
                f"{group} ({entry['queries']}): J {entry['J-trained']['recall@100']:.3f}; " + "; ".join(cells)
            )
        print(f"parts {parts}, passes: {passes}; saved to {out}")
        return result["ALL"]["M-reranked"]["gain at 100"][0]


def run_stage(config, stage, *args):
    return getattr(RerankerExperiment(config), stage)(*args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--part", nargs="+", type=int)
    parser.add_argument("--report", action="store_true", help="only score finished parts")
    args = parser.parse_args()
    config = load_config(args.config)
    if not args.report:
        parts = args.part if args.part is not None else range(config["train"]["parts"])
        for part in parts:
            in_own_process(run_stage, config, "lists", part)
            in_own_process(run_stage, config, "train_pairs", part)
            for check in range(1, config["train_reranker"]["checks"] + 1):
                in_own_process(run_stage, config, "try_check", part, check)
            in_own_process(run_stage, config, "choose_mix", part)
            in_own_process(run_stage, config, "score_part", part)
            gain = in_own_process(run_stage, config, "report")
            if part == 0 and gain <= 0 and config["pilot"] is None:
                print("stopped: no gain on the first part (PLAN-5.md, section 2)")
                return
    in_own_process(run_stage, config, "report")


if __name__ == "__main__":
    main()
