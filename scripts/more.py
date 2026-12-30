"""PLAN-13.md: does LateOn find more if it first learns from QUEST's 5,000 extra searches?

uv run python scripts/more.py --small     a few steps, and the check that today's lists give today's scores
uv run python scripts/more.py             everything, stopping where a rule says so (about 6 hours)

It needs the results of train.py, reranker.py, extra.py and deeper.py. Finished steps, blocks of documents and queries
are kept, so a stopped run can continue.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from reranker import RerankerExperiment
from train import KEPT_ASIDE

from mcr.config import load_config
from mcr.data import gold_numbers, load_conditions, load_extra
from mcr.metrics import bootstrap_ci, paired_diff_ci, recall_at_k
from mcr.process import in_own_process
from mcr.report import GROUPS, finds_more, query_scores
from mcr.runs import load_run, load_scores
from mcr.train import and_searches, grouped_order, without_conditions

TODAY, TODAY_RERANKED = "J-trained", "M-reranked"
TYPES = ("AND", "ONE", "OR", "NOT")


class MoreExperiment(RerankerExperiment):
    rule_names = (
        "1. LateOn alone finds more on AND",
        "2. so does the full search",
        "3. no type of search surely loses",
    )

    def __init__(self, config, small=False):
        super().__init__(config)
        self.more, self.small = config["more"], small
        self.tag = "R-small" if small else "R"
        self.models = self.runs / "models"
        self.first_model = self.models / f"{self.tag}-first"
        self.facts_path = Path("results") / f"more{'-small' if small else ''}.json"

    def facts(self, **new):
        """Everything written down so far, with the new facts added."""
        known = json.loads(self.facts_path.read_text()) if self.facts_path.exists() else {}
        if new:
            known |= new
            self.facts_path.write_text(json.dumps(known, indent=1))
        return known

    def extra_searches(self):
        """The published ones, without any condition of QUEST's own searches, and AND searches made of them."""
        folder = self.config["quest_dir"]
        known = set().union(*(load_conditions(folder, split) for split in ("train", "val", "test")))
        singles = without_conditions(load_extra(folder), known)
        return singles, and_searches(singles, self.more["least"], self.more["most"])

    def first_training(self):
        if self.first_model.exists():
            return
        singles, made = self.extra_searches()
        queries, place = [*singles, *made], {q.id: i for i, q in enumerate(singles)}
        found = {}
        for path in sorted(self.runs.glob("X-lists-*.npz")):  # plain LateOn's results, from PLAN-9.md
            found |= load_run(path)
        found = {id: docs[: self.candidates] for id, docs in found.items()}
        number = {title: i for i, title in enumerate(self.documents.titles)}
        self.gold |= {q.id: gold_numbers(q.gold, number) for q in queries}
        order = grouped_order(
            len(singles),
            [[place[id] for id in q.id.split("+")] for q in made],
            self.more["per_step"],
            self.more["together"],
            self.more["small"]["steps"] if self.small else self.more["steps"],
            self.config["seed"],
        )
        losses = self._learn(
            f"{self.tag} first",
            f"{self.tag}-train-first",
            [[queries[i] for i in step] for step in order],
            self.more["rate"],
            [str(self.first_model)],
            draws=100,
            found=found,
            save_every=3 if self.small else self.more["save_every"],
        )
        self.facts(extra_searches=len(singles), made_and_searches=len(made), loss_of_first_training=losses)

    def checks(self, part):
        return [self.models / f"{self.tag}-part-{part}-check-{n + 1}" for n in range(self.settings["checks"])]

    def second_training(self, part):
        """The training of test J on this part's queries, but starting from the first model."""
        folders = self.checks(part)
        if all(folder.exists() for folder in folders):
            return
        queries, steps = self.split(part)[0], self.settings["steps"]
        order = self._order(len(queries), steps)[: self.more["small"]["steps"] if self.small else None]
        batches = [[queries[i] for i in picked] for picked in order]
        name, model = f"{self.tag}-train-{part}", {"name": str(self.first_model)}
        losses = self._learn(
            f"{self.tag} part {part}",
            name,
            batches,
            self.more["rate"],
            [str(folder) for folder in folders],
            draws=part,
            model=model,
            save_every=None if self.small else self.more["save_every"],
        )
        self.facts(**{f"loss of part {part}": losses})

    def try_check(self, part, check):
        """How much one of the trained models finds for the queries kept aside, as in test J."""
        key = f"part {part}, check {check + 1}"
        known = self.facts().get("kept aside", {})
        if key in known:
            return
        queries = self.split(part)[1][: self.more["small"]["aside"] if self.small else None]
        found = self._recall(self._search_pool(str(self.checks(part)[check]), queries))
        self.facts(**{"kept aside": known | {key: found}})
        print(f"{key}: {found:.4f} on {len(queries)} queries kept aside", flush=True)

    def early_check(self):
        """Each part's best check against test J's best one, on the same queries kept aside."""
        found, rows = self.facts()["kept aside"], []
        for part in range(self.settings["parts"]):
            before = json.loads(self._report_path(part).read_text())[KEPT_ASIDE]
            values = [found[f"part {part}, check {n + 1}"] for n in range(self.settings["checks"])]
            best = int(np.argmax(values))  # the earlier one wins ties
            rows.append([len(self.split(part)[1]), max(before.values()), values[best], best])
        sizes, before, after, best = map(np.array, zip(*rows))
        gain = float(np.average(after - before, weights=sizes))
        goes_on = self.small or gain >= self.more["goes_on"]
        self.facts(
            early_check={
                "before": before.tolist(),
                "after": after.tolist(),
                "gain": gain,
                "goes on": goes_on,
            },
            checks_chosen=best.tolist(),
        )
        print(f"early check: before {before}, after {after}, gain {100 * gain:+.1f}, goes on: {goes_on}")

    def search(self, part):
        """Search all documents for this part's queries. The small run takes today's results instead."""
        run = f"{self.tag}-part-{part}"
        if self.path(run).exists():
            return
        scored = self.split(part)[2]
        if self.small:
            today = load_scores(self.path(TODAY))
            self.save(run, {q.id: (list(today[q.id]), list(today[q.id].values())) for q in scored})
            return
        model = {"name": str(self.checks(part)[self.facts()["checks_chosen"][part]])}
        folder, limits = self.index_folder(f"more-{part}"), self.config["indexes"]["words"]
        self.index_and_search(f"more-{part}", model, folder, limits, scored, run)

    def rerank(self, part):
        """Today's reranker reads the first 300 of the new lists. Pairs it has read before keep their scores."""
        run = f"{self.tag}-reranked-{part}"
        if self.path(run).exists():
            return
        queries, how = self.split(part)[2], self._report_m(part)
        known = {}
        for name in (f"M-scored-{part}", f"T-scored-{part}", f"Q-scored-and-{part}", f"Q-scored-rest-{part}"):
            path = self._partial(name)
            for line in path.read_text().splitlines() if path.exists() else ():
                row = json.loads(line)
                old = known.setdefault(row["query"], {})
                known[row["query"]] = dict(zip(row["docs"], row["scores"])) | old  # test M's own come first
        name, first = f"{self.tag}-scored-{part}", self.path(f"{self.tag}-part-{part}")
        self._score_lists(name, self._model(part, how["check"]), queries, load_run(first), known)
        self.save(run, self._mixed(name, load_scores(first), queries, how["weight"]))

    def judge(self):
        parts = range(self.settings["parts"])
        runs = {"alone": {}, "with the reranker": {}}
        for part in parts:
            runs["alone"] |= load_run(self.path(f"{self.tag}-part-{part}"))
            runs["with the reranker"] |= load_run(self.path(f"{self.tag}-reranked-{part}"))
        today = {
            "alone": load_run(self.path(TODAY)),
            "with the reranker": load_run(self.path(TODAY_RERANKED)),
        }
        number = {title: i for i, title in enumerate(self.documents.titles)}
        in_extra = set().union(*(gold_numbers(q.gold, number) for q in self.extra_searches()[0]))
        not_in_extra = {id: gold - in_extra for id, gold in self.gold.items()}
        seed, groups = self.config["seed"], {}

        def compare(way, group, k, gold):
            metric = lambda right, docs: recall_at_k(right, docs, k)
            old, new = (query_scores(run[way], self.queries, gold, group, metric) for run in (today, runs))
            pair = list(new.values()), [old[id] for id in new]
            return {
                "today": bootstrap_ci(pair[1], seed),
                "new": bootstrap_ci(pair[0], seed),
                "gain": paired_diff_ci(*pair, seed),
            }

        for way in runs:
            for group in GROUPS:
                own = {f"recall@{k}": compare(way, group, k, self.gold) for k in (20, 50, 100, 300)}
                own["recall@100, not in the extra lists"] = compare(way, group, 100, not_in_extra)
                groups[f"{way}, {group}"] = own
                row = own["recall@100"]
                print(
                    f"{way:18s} {group:6s} today {row['today'][0]:.1%}  new {row['new'][0]:.1%}  "
                    "gain {:+.1f} ({:+.1f} to {:+.1f})".format(*(100 * x for x in row["gain"])),
                    " elsewhere {:+.1f}".format(100 * own["recall@100, not in the extra lists"]["gain"][0]),
                    " at 20 {:+.1f}".format(100 * own["recall@20"]["gain"][0]),
                )

        def gain(way, group):
            return groups[f"{way}, {group}"]["recall@100"]["gain"]

        passed = (
            finds_more(gain("alone", "AND"), self.more["gain"]),
            finds_more(gain("with the reranker", "AND"), self.more["gain_reranked"]),
            all(gain(way, t)[2] >= 0 for way in runs for t in TYPES),
        )
        rules = {name: bool(own) for name, own in zip(self.rule_names, passed)}
        self.facts(groups=groups, rules=rules)
        print(rules)


def stage(config, name, small, *args):
    getattr(MoreExperiment(config, small), name)(*args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/more.yaml")
    parser.add_argument("--small", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    parts, checks = range(config["train"]["parts"]), range(config["train"]["checks"])

    def do(name, *more):
        in_own_process(stage, config, name, args.small, *more)

    do("first_training")
    for part in parts:
        do("second_training", part)
        for check in checks:
            do("try_check", part, check)
    do("early_check")
    facts = Path("results") / f"more{'-small' if args.small else ''}.json"
    if not json.loads(facts.read_text())["early_check"]["goes on"]:
        print("stopped early: too little gain on the searches kept aside")
        return
    for part in parts:
        do("search", part)
    for part in parts:
        do("rerank", part)
    do("judge")


if __name__ == "__main__":
    main()
