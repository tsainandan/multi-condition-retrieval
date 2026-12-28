"""Does the tool find more if its reranker reads 1,000 documents instead of 300? (PLAN-8.md)

uv run python scripts/deeper.py --config configs/deeper.yaml --small     20 AND queries: does it run, and how fast
uv run python scripts/deeper.py --config configs/deeper.yaml             AND queries, then the others if rule 1 passes
uv run python scripts/deeper.py --config configs/deeper.yaml --speed     the finished step in the tool, about 15 minutes

Finished queries are kept, so a stopped run can continue.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from tool_check import QualityExperiment

from mcr.config import load_config
from mcr.data import load_queries
from mcr.library import Library
from mcr.metrics import bootstrap_ci, paired_diff_ci, recall_at_k
from mcr.process import in_own_process
from mcr.report import GROUPS, depth_to_build, finds_more, first_page_stays, holds_in_general, query_scores
from mcr.rerank import reread
from mcr.runs import load_run, load_scores

RESULTS = Path("results/deeper.json")
SPEED = Path("results/deeper-speed.json")


class DeeperExperiment(QualityExperiment):
    """Development queries, each searched by the models of its own part, which never saw its conditions."""

    def __init__(self, config):
        super().__init__(config)
        self.rules = config["deeper"]
        self.tool = self.tool | {"steps": self.rules["depths"][-1:]}  # how many documents the fast steps keep

    def of_stage(self, part, stage):
        queries = self.split(part)[2]
        on_and = [q for q in queries if q.type in GROUPS["AND"]]
        if stage == "small":
            return on_and[: self.rules["small"]]
        return on_and if stage == "and" else [q for q in queries if q.type not in GROUPS["AND"]]

    def first(self, part, stage):
        self._first(f"Q-first-{stage}-{part}", part, self.of_stage(part, stage))

    def read(self, part, stage):
        """Rerank them. The scores of the first 300 are known from the tool's own check."""
        known = {}
        for run in (f"M-scored-{part}", f"T-scored-{part}", f"Q-scored-small-{part}"):
            for id, (docs, scores) in self._scored(run).items():
                known[id] = known.get(id, {}) | dict(zip(docs, scores))
        first = load_scores(self.path(f"Q-first-{stage}-{part}"))
        found = {id: list(scores) for id, scores in first.items()}
        model = self._model(part, self._report_m(part)["check"])
        self._score_lists(f"Q-scored-{stage}-{part}", model, self.of_stage(part, stage), found, known)

    def _scored(self, run):
        path = self._partial(run)
        rows = map(json.loads, path.read_text().splitlines()) if path.exists() else ()
        return {row["query"]: (row["docs"], row["scores"]) for row in rows}

    def lists(self, parts, stages):
        """Every query's list for each depth, and the list before the reranker."""
        now, depths = self.rules["now"], self.rules["depths"]
        result = {depth: {} for depth in (0, now, *depths)}
        for part in parts:
            for stage in stages:
                first = load_scores(self.path(f"Q-first-{stage}-{part}"))
                scored = self._scored(f"Q-scored-{stage}-{part}")
                for id, scores in first.items():
                    docs, read = scored[id]
                    if docs != list(scores):
                        raise ValueError(f"{id}: the scores belong to other documents")
                    result[0][id] = docs
                    for depth in (now, *depths):
                        values = list(scores.values())
                        result[depth][id] = reread(docs, values, read, depth, self.tool["weight"])
        return result

    def small(self):
        """Reading 300 must give the list the tool gave in its own check."""
        lists, before = self.lists([0], ["small"]), load_run(self.path("T-part-0"))
        same = sum(set(docs[:100]) == set(before[id][:100]) for id, docs in lists[self.rules["now"]].items())
        print(
            f"reading {self.rules['now']}: the same top 100 as before for {same} of {len(lists[0])} queries"
        )

    def judge(self, stages):
        parts, seed, rules = range(self.settings["parts"]), self.config["seed"], self.rules
        lists, now = self.lists(parts, stages), rules["now"]
        before = {}
        for part in parts:
            before |= load_run(self.path(f"T-part-{part}"))
        same = np.mean([set(docs[:100]) == set(before[id][:100]) for id, docs in lists[now].items()])

        def scores(depth, group, k):
            found = query_scores(
                lists[depth], self.queries, self.gold, group, lambda gold, docs: recall_at_k(gold, docs, k)
            )
            return list(found.values())

        groups = ("AND", "AND-2", "AND-3") if stages == ["and"] else tuple(GROUPS)
        table, gains = {}, {}
        for group in groups:
            table[group] = {"queries": len(scores(now, group, 100))}
            for depth in (now, *rules["depths"]):
                own = {"held by the documents read": float(np.mean(scores(0, group, depth)))}
                for k in (100, 20):
                    own[f"recall@{k}"] = bootstrap_ci(scores(depth, group, k), seed)
                    if depth != now:
                        gains[group, depth, k] = paired_diff_ci(
                            scores(depth, group, k), scores(now, group, k), seed
                        )
                        own[f"gain at {k}"] = gains[group, depth, k]
                table[group][f"reading {depth}"] = own
        most = rules["depths"][-1]
        verdicts = {"1. finds more on AND": finds_more(gains["AND", most, 100], rules["gain"])}
        if "ALL" in groups:
            types = [gains[group, most, 100] for group in ("AND", "ONE", "OR", "NOT")]
            verdicts["2. holds in general"] = holds_in_general(gains["ALL", most, 100], types)
            pages = [gains[group, most, 20] for group in ("AND", "ALL")]
            verdicts["3. the first page stays"] = first_page_stays(pages, rules["first_page_loss"])
        build = depth_to_build({d: gains["AND", d, 100][0] for d in rules["depths"]}, rules["keeps"])
        facts = {
            "rules": verdicts,
            "depth to build if all pass": build,
            "same top 100 as before at 300": same,
        }
        RESULTS.write_text(json.dumps(facts | {"groups": table}, indent=1))

        print(json.dumps(facts, indent=1))
        for group in groups:
            for depth in rules["depths"]:
                texts = [
                    f"@{k} {100 * gains[group, depth, k][0]:+.1f} "
                    f"({100 * gains[group, depth, k][1]:+.1f} to {100 * gains[group, depth, k][2]:+.1f})"
                    for k in (100, 20)
                ]
                print(f"{group} ({table[group]['queries']}), reading {depth}: {', '.join(texts)}")


def speed(config):
    """How long the finished tool takes: a search and "Search deeper" after it, as on the page, then
    some of the same searches with --deep at once, as in the terminal. Both must give the same list."""
    library, queries = Library(config), load_queries(config["quest_dir"], "dev")
    picked = np.random.default_rng(config["seed"]).permutation(len(queries))
    texts = [queries[i].text for i in picked[: config["deeper"]["speed_queries"]]]
    for _ in library.search("quest", "warm up", 20):
        pass
    seconds, lists = {"page, normal": [], "page, deeper": [], "terminal, --deep": []}, {}

    def search(way, text, show, deep):
        start = time.perf_counter()
        steps = list(library.search("quest", text, show, deep))
        seconds[way].append(time.perf_counter() - start)
        return [(r["title"], r["pieces"]) for r in steps[-1]["results"]]

    for text in texts:
        search("page, normal", text, 20, False)
        lists[text] = search("page, deeper", text, 100, True)
        print(f"{len(lists)} of {len(texts)}", flush=True)
    half = texts[: len(texts) // 2]
    same = [search("terminal, --deep", text, 100, True) == lists[text] for text in half]
    table = {
        way: dict(zip(("half", "9 in 10", "slowest"), np.percentile(v, [50, 90, 100]).round(1).tolist()))
        for way, v in seconds.items()
    }
    facts = {"queries": len(texts), "seconds": table, "same list both ways": f"{sum(same)} of {len(same)}"}
    SPEED.write_text(json.dumps(facts, indent=1))
    print(json.dumps(facts, indent=1))


def stage(config, name, *args):
    getattr(DeeperExperiment(config), name)(*args)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--small", action="store_true", help="only a small run, to check the code and the speed"
    )
    parser.add_argument("--speed", action="store_true", help="time the finished step in the tool")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.speed:
        speed(config)
        return
    if args.small:
        for name in ("first", "read"):
            in_own_process(stage, config, name, 0, "small")
        in_own_process(stage, config, "small")
        return
    done = []
    for queries in ("and", "rest"):
        for part in range(config["train"]["parts"]):
            in_own_process(stage, config, "first", part, queries)
            in_own_process(stage, config, "read", part, queries)
        done.append(queries)
        in_own_process(stage, config, "judge", done)
        if not json.loads(RESULTS.read_text())["rules"]["1. finds more on AND"]:
            print("rule 1 fails, so the other queries are not run")
            return


if __name__ == "__main__":
    main()
