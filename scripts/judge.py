"""Do the first 20 results get better if a language model reads the first 100? (PLAN-18.md)

uv run python scripts/judge.py --practice      (made-up searches, to read the answers)
uv run python scripts/judge.py                 (after knows.py, about 2 hours, resumable)

Step 1 chooses between one question about the whole search and one about each condition, on the documents of PLAN-17.
Step 2 lets the model read the first 100 results of searches that PLAN-17 didn't use, and mixes its order with
today's. All time on the graphics card is counted in runs/full/Z-seconds.json, and the script stops at the limit.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, "scripts/planning")

from knows import KnowsExperiment, percent

from mcr.config import load_config
from mcr.judge import Clock, OutOfTime, draw, new_order, whole
from mcr.knows import question, wins
from mcr.metrics import bootstrap_ci, paired_diff_ci, recall_at_k
from mcr.process import in_own_process
from mcr.rerank import each_query
from mcr.runs import load_run

OUT = Path("results/judge.json")
MADE_UP = {  # title: (searches it fits, searches it doesn't fit)
    "Pinocchio (1940 film)": (
        ["American animated films from the 1940s", "Films based on Italian novels or set in Kenya"],
        ["Animated films that are not from the United States", "Films from the 1940s but not musicals"],
    ),
    "Delosperma cooperi": (
        ["Succulent plants of South Africa", "Garden plants of Africa that are not trees"],
        ["Succulent plants not found in Africa", "Trees of South Africa with pink flowers"],
    ),
    "The Law (novel)": (
        ["French novels set in Italy", "Novels from the 1950s that are not in English"],
        ["Novels set in Italy but not by French authors", "French novels from the 19th century set in Italy"],
    ),
    "Humpbacked limia": (
        ["Freshwater fish of the Caribbean", "Animals of Haiti that are not birds"],
        ["Fish of Haiti that live only in the sea", "Freshwater fish not found in the Americas"],
    ),
    "Otomo (film)": (
        ["German films from the 1990s about racism", "Films set in Germany that are not comedies"],
        ["German films about racism, but not from the 1990s", "Films from the 1990s set in Japan"],
    ),
}


class JudgeExperiment(KnowsExperiment):
    def __init__(self, config):
        super().__init__(config)
        self.j = config["judge"]
        self.facts_path = OUT
        self.searches_path = self.runs / "Z-tasks.json"
        self.clock_path = self.runs / "Z-seconds.json"

    def _reader(self):
        """The clock starts before the model is loaded."""
        clock = Clock(self.clock_path, self.j["limit"])
        clock.check(60)
        return clock, self._model(self.j["model"])

    def _answers(self, model, query, docs, way):
        """How sure the model is that each document fits the search."""
        own = [self._article(model, doc, "full", ()) for doc in docs]
        q, budget = self.by_id[query], self.k["ask_budget"][self.j["model"]]
        if way == "whole":
            return model.sure([whole(q.text, *a) for a in own], budget)
        sure, in_format = model.sure([question(c, *a) for a in own for c in q.conditions], budget)
        shape = (len(docs), len(q.conditions))
        return sure.reshape(shape).sum(1), in_format.reshape(shape).mean(1)

    def _ask(self, tasks, way, path):
        """Ask about the documents of each search, as long as there is time. Says whether all were done."""
        done = len(path.read_text().splitlines()) if path.exists() else 0
        if done == len(tasks):
            return True
        clock, model = self._reader()
        slowest = 0

        def work(query):
            nonlocal slowest
            clock.check(1.2 * slowest)
            start = time.time()
            sure, in_format = self._answers(model, query, tasks[query], way)
            took = time.time() - start
            slowest = max(slowest, took)
            row = {
                "sure": sure.tolist(),
                "in format": round(float(in_format.mean()), 4),
                "seconds": round(took, 2),
            }
            return tasks[query], row

        try:
            each_query(tasks, work, path)
        except OutOfTime as stop:
            print("stopped at the limit:", stop, flush=True)
            return False
        clock.check(0)
        return True

    @staticmethod
    def _saved(path):
        rows = map(json.loads, path.read_text().splitlines())
        return {row["query"]: row | {"sure": dict(zip(row["docs"], row["scores"]["sure"]))} for row in rows}

    def practice(self):
        """Made-up searches for a few documents. No search of QUEST is used."""
        clock, model = self._reader()
        number = {title: i for i, title in enumerate(self.documents.titles)}
        right = 0
        for title, (fits, doesnt) in MADE_UP.items():
            own = self._article(model, number[title], "full", ())
            asked = [*fits, *doesnt]
            sure, in_format = model.sure([whole(text, *own) for text in asked], 2048)
            for text, yes, form in zip(asked, np.exp(sure), in_format):
                right += (yes > 0.5) == (text in fits)
                print(
                    f"{yes:.2f} (should be {'yes' if text in fits else 'no'}; in form {form:.3f}) {title}: {text}"
                )
        print(f"{right} of {4 * len(MADE_UP)} right")
        clock.check(0)

    # Step 1

    def ask_whole(self):
        tasks = {t["query"]: t["correct"] + t["wrong"] for t in self._tasks()["know"]}
        return self._ask(tasks, "whole", self.runs / "Z-whole_partial.jsonl")

    def choose(self):
        tasks, new = self._tasks()["know"], self._saved(self.runs / "Z-whole_partial.jsonl")
        rows = map(json.loads, (self.runs / "Y-know-small-full_partial.jsonl").read_text().splitlines())
        old = {r["query"]: dict(zip(r["docs"], (sum(own["yes"]) for own in r["scores"]))) for r in rows}
        a = [wins(new[t["query"]]["sure"], t["correct"], t["wrong"]) for t in tasks]
        b = [wins(old[t["query"]], t["correct"], t["wrong"]) for t in tasks]
        change = paired_diff_ci(a, b, 0)
        out = {
            "searches": len(tasks),
            "correct above wrong, whole search": percent(bootstrap_ci(a, 0)),
            "correct above wrong, single conditions": percent(bootstrap_ci(b, 0)),
            "change": percent(change),
            "answers in the right form": round(
                float(np.mean([r["scores"]["in format"] for r in new.values()])), 4
            ),
            "chosen": "whole" if change[0] >= -self.j["loses"] else "conditions",
        }
        self.facts(**{"step 1": out})
        print(json.dumps(out, indent=1), flush=True)

    # Step 2

    def _drawn(self, way):
        """The searches of step 2, drawn once."""
        if not self.searches_path.exists():
            used = {t["query"] for stage in ("know", "write") for t in self._tasks()[stage]}
            types = {q.id: q.type.split("-")[0] for q in self.queries}
            drawn = {
                name: draw(types, sizes, used, np.random.default_rng([self.config["seed"], 18]))
                for name, sizes in self.j["sizes"].items()
            }
            self.searches_path.write_text(json.dumps(drawn))
        return json.loads(self.searches_path.read_text())[way]

    def read_first(self):
        way, today = self.facts()["step 1"]["chosen"], load_run(self.path("M-reranked"))
        tasks = {id: today[id][: self.j["depth"]] for id in self._drawn(way)}
        return self._ask(tasks, way, self.runs / "Z-read_partial.jsonl")

    def judge(self):
        j, today = self.j, load_run(self.path("M-reranked"))
        way = self.facts()["step 1"]["chosen"]
        rows, asked = self._saved(self.runs / "Z-read_partial.jsonl"), self._drawn(way)
        out = {"way": way, "searches planned": len(asked), "searches finished": len(rows)}
        out["seconds per search"] = round(float(np.mean([r["scores"]["seconds"] for r in rows.values()])), 1)
        out["answers in the right form"] = round(
            float(np.mean([r["scores"]["in format"] for r in rows.values()])), 4
        )
        orders = {
            "mixed": {},
            "the model alone": {"alone": True},
            "mixed, 50 read": {"depth": 50},
            "mixed, 20 read": {"depth": 20},
        }
        for kind in j["sizes"][way]:
            some = [id for id in asked if id in rows and self.by_id[id].type.split("-")[0] == kind]
            if not some:
                continue
            gold = {id: set(self.numbers(self.by_id[id])) for id in some}
            own = out[kind] = {"searches": len(some)}
            for k in (10, j["first"]):
                now = [recall_at_k(gold[id], today[id], k) for id in some]
                table = own[f"recall@{k}"] = {"today": percent(bootstrap_ci(now, 0))}
                for name, how in orders.items():
                    new = [
                        recall_at_k(gold[id], new_order(today[id], rows[id]["sure"], **how), k) for id in some
                    ]
                    gain = paired_diff_ci(new, now, 0)
                    table[name] = {"recall": percent(bootstrap_ci(new, 0)), "gain": percent(gain)}
                    if k == j["first"] and name == "mixed":
                        own["surely loses"] = bool(gain[2] < 0)
                        if kind == "AND":
                            out["rule 1. the first page is better"] = bool(
                                gain[0] >= j["gain"] and gain[1] > 0
                            )
        others = [out[kind]["surely loses"] for kind in ("NOT", "OR", "ONE") if kind in out]
        out["rule 2. no other type surely loses"] = not any(others) if others else None
        out["rule 3. fast enough"] = out["seconds per search"] <= j["seconds"]
        self.facts(**{"step 2": out, "seconds on the graphics card": json.loads(self.clock_path.read_text())})
        print(json.dumps(out, indent=1), flush=True)


def stage(config, name):
    return getattr(JudgeExperiment(config), name)()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--practice", action="store_true", help="only made-up searches, to read the answers")
    config, args = load_config("configs/judge.yaml"), parser.parse_args()
    if args.practice:
        in_own_process(stage, config, "practice")
        return
    if not in_own_process(stage, config, "ask_whole"):
        return
    in_own_process(stage, config, "choose")
    in_own_process(stage, config, "read_first")
    in_own_process(stage, config, "judge")


if __name__ == "__main__":
    main()
