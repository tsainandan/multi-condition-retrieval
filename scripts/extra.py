"""Does the reranker order documents better if it also learns from QUEST's 5,000 extra searches? (PLAN-9.md)

uv run python scripts/extra.py --config configs/extra.yaml --small     a few searches and steps, to check the code
uv run python scripts/extra.py --config configs/extra.yaml             everything, stopping where a rule says so

It needs the lists and scores of deeper.py. Finished steps and queries are kept, so a stopped run can continue.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from deeper import DeeperExperiment
from run import DEVICE

from mcr.config import load_config
from mcr.data import gold_numbers, load_conditions, load_extra
from mcr.metrics import bootstrap_ci, paired_diff_ci, recall_at_k
from mcr.models import WordEmbedder
from mcr.process import in_own_process
from mcr.report import GROUPS, finds_more, first_page_stays, holds_in_general, query_scores
from mcr.rerank import reread
from mcr.runs import load_run, load_scores
from mcr.train import and_searches, without_conditions

KEPT_ASIDE = "recall@100 on the queries kept aside (check|weight)"


class ExtraExperiment(DeeperExperiment):
    """Two trainings: first on the extra searches, the same for every part, then on the part's own queries."""

    def __init__(self, config):
        super().__init__(config)
        self.extra = config["extra"]
        self.mark, self.folder = self.extra["mark"], self.extra["folder"]
        self.first_model = self.runs / "models" / f"{self.folder}-first"
        self.pair_model = {"name": str(self.first_model)}

    # The queries of each step. The small run takes a few of each kind.

    def split(self, part):
        if part == self.settings["parts"]:  # the tool's version, which learns from every training query
            return [q for q in self.queries if q.id.startswith("train")], [], []
        learn_from, choose_with, score = super().split(part)
        return learn_from, choose_with[: self.extra["limit"]], score

    def of_stage(self, part, stage):
        queries, limit = super().of_stage(part, stage), self.extra["limit"]
        if limit is None:
            return queries
        types = sorted({q.type for q in queries})
        return [q for type in types for q in [q for q in queries if q.type == type][:limit]]

    def extra_searches(self):
        """The published ones, without any condition of QUEST's own searches, and AND searches made of them."""
        folder = self.config["quest_dir"]
        known = set().union(*(load_conditions(folder, split) for split in ("train", "val", "test")))
        singles = without_conditions(load_extra(folder), known)
        return singles, and_searches(singles, self.extra["least"], self.extra["most"])

    # First training

    def lists_of_extra(self):
        """Plain LateOn searches for the extra searches, to draw wrong documents from."""
        singles, made = self.extra_searches()
        self._save_facts(extra_searches=len(singles), made_and_searches=len(made))
        queries, at_once = (
            [*singles[: self.extra["limit"]], *made[: self.extra["limit"]]],
            self.extra["search_at_once"],
        )
        embedder = None
        for start in range(0, len(queries), at_once):
            run, batch = f"{self.mark}-lists-{start // at_once}", queries[start : start + at_once]
            if self.path(run).exists():
                continue
            embedder = embedder or WordEmbedder(**self.plain, device=DEVICE)
            ids, scores = self.search_words(embedder, self.index_folder("words"), batch)
            rows = zip(batch, ids.tolist(), scores.tolist())
            self.save(run, {q.id: (docs, values) for q, docs, values in rows})
            print(f"{run}: {len(batch)} searches", flush=True)

    def first_training(self):
        if self.first_model.exists():
            return
        singles, made = self.extra_searches()
        queries, found = [*singles[: self.extra["limit"]], *made[: self.extra["limit"]]], {}
        for path in sorted(self.runs.glob(f"{self.mark}-lists-*.npz")):
            found |= load_run(path)
        number = {title: i for i, title in enumerate(self.documents.titles)}
        self.gold |= {q.id: gold_numbers(q.gold, number) for q in queries}
        name, how = f"{self.mark}-train-first", self.how | {"steps": self.extra["steps"]}
        published = self.config["models"]["pairs"]
        losses = self._train_pairs(name, published, queries, found, [self.first_model], how, draws=100)
        self._save_facts(loss_of_first_training=losses)

    # Second training: train_pairs, try_check and choose_mix of test M, starting from the first model

    def early_check(self):
        """The first part's best choice against test M's, on the same queries kept aside."""
        before = json.loads(Path(f"results/{self.config['name']}-reranker-part-0.json").read_text())[
            KEPT_ASIDE
        ]
        after = self._report_m(0)[KEPT_ASIDE]
        facts = {"before": max(before.values()), "after": max(after.values())}
        self._save_facts(early_check=facts | {"goes on": facts["after"] > facts["before"]})
        print(f"early check: {facts}", flush=True)

    # Scores

    def read(self, part, stage):
        """Score the 1,000 documents that the deeper search reads today."""
        found = {id: list(s) for id, s in load_scores(self.path(f"Q-first-{stage}-{part}")).items()}
        name, model = f"{self.mark}-scored-{stage}-{part}", self._model(part, self._report_m(part)["check"])
        self._score_lists(name, model, self.of_stage(part, stage), found, depth=self.extra["deep"])

    def both_lists(self, parts, stages, weight=None):
        """Every query's list for each depth, with today's reranker and with the new one.

        `weight` replaces the one chosen for the new reranker in each part."""
        result = {
            (who, depth): {} for who in ("today", "new") for depth in (self.extra["now"], self.extra["deep"])
        }
        for part in parts:
            weights = {"today": self.tool["weight"], "new": self._report_m(part)["weight"]}
            if weight is not None:
                weights["new"] = weight
            for stage in stages:
                first = load_scores(self.path(f"Q-first-{stage}-{part}"))
                scored = {
                    "today": self._scored(f"Q-scored-{stage}-{part}"),
                    "new": self._scored(f"{self.mark}-scored-{stage}-{part}"),
                }
                for who, rows in scored.items():
                    for q in self.of_stage(part, stage):
                        docs, values = list(first[q.id]), list(first[q.id].values())
                        scored_docs, read = rows[q.id]
                        if scored_docs != docs[: len(scored_docs)] or len(read) < min(
                            self.extra["deep"], len(docs)
                        ):
                            raise ValueError(f"{q.id}: the scores belong to other documents")
                        for depth in (self.extra["now"], self.extra["deep"]):
                            result[who, depth][q.id] = reread(docs, values, read, depth, weights[who])
        return result

    def judge(self, stages):
        now, deep, seed = self.extra["now"], self.extra["deep"], self.config["seed"]
        lists = self.both_lists(range(self.settings["parts"]), stages)
        number = {title: i for i, title in enumerate(self.documents.titles)}
        taught = {number[title] for q in self.extra_searches()[0] for title in q.gold if title in number}
        golds = {"all": self.gold, "not taught": {id: gold - taught for id, gold in self.gold.items()}}

        def scores(who, depth, group, k, gold="all"):
            run = lists[who, depth]
            found = query_scores(
                run, self.queries, golds[gold], group, lambda g, docs: recall_at_k(g, docs, k)
            )
            return list(found.values())

        table, gains = {}, {}
        for group in ("AND", "AND-2", "AND-3") if stages == ["and"] else tuple(GROUPS):
            table[group] = {"queries": len(scores("new", deep, group, 100))}
            for depth in (now, deep):
                for k in (100, 20):
                    new, today = (scores(who, depth, group, k) for who in ("new", "today"))
                    gains[group, depth, k] = paired_diff_ci(new, today, seed)
                    table[group][f"reading {depth}, recall@{k}"] = {
                        "today": bootstrap_ci(today, seed),
                        "new": bootstrap_ci(new, seed),
                        "gain": gains[group, depth, k],
                    }
            new, today = (scores(who, deep, group, 100, "not taught") for who in ("new", "today"))
            table[group]["gain on documents not taught"] = paired_diff_ci(new, today, seed) if new else None
        rules = {"1. finds more on AND": finds_more(gains["AND", deep, 100], self.extra["gain"])}
        if "ALL" in table:
            types = [gains[group, deep, 100] for group in ("AND", "ONE", "OR", "NOT")]
            rules["2. holds in general"] = holds_in_general(gains["ALL", deep, 100], types)
            stays = [gains[group, *what] for group in ("AND", "ALL") for what in ((now, 100), (deep, 20))]
            rules["3. the normal search and the first page stay"] = first_page_stays(stays, 0)
        self._save_facts(rules=rules, groups=table)
        print(json.dumps(rules, indent=1))
        for (group, depth, k), gain in gains.items():
            low, high = (100 * v for v in gain[1:])
            print(
                f"{group}, reading {depth}, @{k}: {100 * gain[0]:+.1f} ({low:+.1f} to {high:+.1f})",
                flush=True,
            )

    def same_balance(self):
        """Added after the result: AND queries with both rerankers at today's weight. It decides nothing."""
        lists, found = self.both_lists(range(self.settings["parts"]), ["and"], self.tool["weight"]), {}
        for depth in (self.extra["now"], self.extra["deep"]):
            new, today = (
                [recall_at_k(self.gold[id], docs, 100) for id, docs in sorted(lists[who, depth].items())]
                for who in ("new", "today")
            )
            gain = paired_diff_ci(new, today, self.config["seed"])
            found[f"reading {depth}, recall@100"] = {
                "today": bootstrap_ci(today, self.config["seed"]),
                "new": bootstrap_ci(new, self.config["seed"]),
                "gain": gain,
            }
            print(f"same balance, reading {depth}: " + " ".join(f"{100 * v:+.1f}" for v in gain), flush=True)
        self._save_facts(**{"after the fact, AND queries at today's weight": found})

    # The tool's version

    def final_check(self):
        """The tool's new version against today's, on validation queries that neither learned from."""
        reports = [self._report_m(part) for part in range(self.settings["parts"])]
        check, weight = (
            int(np.median([r["check"] for r in reports])),
            np.median([r["weight"] for r in reports]),
        )
        folder, last = Path("runs/full-validation"), self.settings["parts"]
        queries = [q for q in self.queries if q.id.startswith("val")][: self.extra["limit"]]
        name = f"{self.mark}-validation"
        self._score_lists(name, self._model(last, check), queries, load_run(folder / "J-trained.npz"))
        new = self._mixed(name, load_scores(folder / "J-trained.npz"), queries, weight)
        runs = {
            "new": {id: docs for id, (docs, _) in new.items()},
            "today": load_run(folder / "M-reranked.npz"),
        }
        found = {
            who: [recall_at_k(self.gold[q.id], run[q.id], 100) for q in queries] for who, run in runs.items()
        }
        gain = paired_diff_ci(found["new"], found["today"], self.config["seed"])
        facts = {who: float(np.mean(values)) for who, values in found.items()} | {"gain": gain}
        model = {"model": str(self._model(last, check)), "weight": float(weight)}
        self._save_facts(final_check=model | facts | {"replaces today's": gain[0] > 0})
        print(f"final check: {facts}", flush=True)

    def _save_facts(self, **facts):
        path = results_path(self.config)
        old = json.loads(path.read_text()) if path.exists() else {}
        path.write_text(json.dumps(old | facts, indent=1))


def results_path(config):
    return Path("results") / f"{config['extra']['folder']}.json"


def small(config):
    """The same steps on a few searches, under other names."""
    few = {
        "mark": "X-small",
        "folder": "extra-small",
        "steps": 6,
        "limit": 1,
        "search_at_once": 1,
        "deep": 320,
    }
    return config | {
        "extra": config["extra"] | few,
        "train_reranker": config["train_reranker"] | {"steps": 4, "save_every": 2},
    }


def stage(config, name, *args):
    getattr(ExtraExperiment(config), name)(*args)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--small", action="store_true", help="only a small run, to check the code")
    parser.add_argument(
        "--balance", action="store_true", help="after a run: both rerankers at the same weight"
    )
    args = parser.parse_args()
    config = load_config(args.config)
    if args.small:
        config = small(config)

    def do(*what):
        in_own_process(stage, config, *what)

    def facts():
        return json.loads(results_path(config).read_text())

    if args.balance:
        do("same_balance")
        return
    parts, checks = range(config["train"]["parts"]), range(1, config["train_reranker"]["checks"] + 1)
    do("lists_of_extra")
    do("first_training")
    for part in parts:
        do("train_pairs", part)
        for check in checks:
            do("try_check", part, check)
        do("choose_mix", part)
        if part == 0:
            do("early_check")
            if not facts()["early_check"]["goes on"] and not args.small:
                print("stopped: no gain on the first part's queries kept aside (PLAN-9.md, section 4)")
                return
    done = []
    for queries in ("and", "rest"):
        for part in parts:
            do("read", part, queries)
        done.append(queries)
        do("judge", done)
        if not facts()["rules"]["1. finds more on AND"] and not args.small:
            print("rule 1 fails, so the other queries are not run")
            return
    if all(facts()["rules"].values()) or args.small:
        do("train_pairs", len(parts))
        do("final_check")


if __name__ == "__main__":
    main()
