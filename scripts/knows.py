"""Does a free language model know what documents leave out? (PLAN-17.md)

uv run python scripts/knows.py --small small     (a few answers to read, and the speed; or: --small large)
uv run python scripts/knows.py                   (after evidence.py and reranker.py, about 3 hours, resumable)

Stage 1 asks a model whether documents belong in the categories of a search, and stops if it knows less than today's
reranker. Stage 2 lets it write facts about documents without seeing a search, stores them as extra vectors, and sorts
the first 1,000 results of the search again.
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "scripts")
sys.path.insert(0, "scripts/planning")

import evidence
import unsaid
from reader import ReaderExperiment
from run import DEVICE

from mcr.config import load_config
from mcr.data import load_conditions, load_extra
from mcr.fast import Vectors
from mcr.knows import (
    LanguageModel,
    add_facts,
    clean,
    facts_of,
    hide_name,
    ordinary_words,
    question,
    request,
    shuffled,
    wins,
)
from mcr.metrics import bootstrap_ci, guessed_recall, paired_diff_ci
from mcr.models import WordEmbedder
from mcr.process import in_own_process
from mcr.reader import pad
from mcr.rerank import each_query
from mcr.runs import load_run
from mcr.silent import root

BLOCK = 64  # documents written about together
PRACTICE = 60  # documents of the small run


def percent(values):
    return [round(100 * float(v), 1) for v in values]


class KnowsExperiment(ReaderExperiment):
    def __init__(self, config):
        super().__init__(config)
        self.k = config["knows"]
        self.facts_path = Path("results/knows.json")
        self.tasks_path = self.runs / "Y-tasks.json"
        self.by_id = {q.id: q for q in self.queries}

    def _rng(self, *which):
        return np.random.default_rng([self.config["seed"], 17, *which])

    def _tasks(self):
        return json.loads(self.tasks_path.read_text())

    def prepare(self):
        """Which documents each stage looks at, and which words are ordinary ones."""
        if self.tasks_path.exists():
            return
        k, first = self.k, load_run(self.path("J-trained"))
        tasks, drawn, _ = evidence.draw(self.documents, first)
        know = [{"query": tasks[i][0].id, "correct": tasks[i][1], "wrong": tasks[i][2]} for i in drawn]
        write, rng = [], self._rng(1)
        for i in rng.permutation(len(self.and_queries))[: k["searches"]]:
            q = self.and_queries[i]
            read, gold = first[q.id][: k["first"]], self.numbers(q)
            wrong = np.array([doc for doc in read if doc not in gold])
            wrong = wrong[rng.random(len(wrong)) < 1 / k["share"]].tolist()
            write.append({"query": q.id, "correct": [doc for doc in read if doc in gold], "wrong": wrong})
        some = self._rng(2).permutation(len(self.documents))[: k["ordinary"]["texts"]]
        ordinary = ordinary_words((self.documents.text(int(doc)) for doc in some), k["ordinary"]["least"])
        saved = {"know": know, "write": write, "ordinary": sorted(ordinary)}
        self.tasks_path.write_text(json.dumps(saved))

    def _model(self, which):
        return LanguageModel(**self.config["language_models"][which], device=DEVICE)

    def _article(self, model, doc, way, ordinary):
        """The title and the text of a document, as this way of asking shows them."""
        title, text = self.documents.titles[doc], self.documents.text(doc)
        if way == "title":
            return title, None
        if way == "nameless":
            return None, model.cut(hide_name(title, text, ordinary), self.k["text"])
        return title, model.cut(clean(text), self.k["text"])

    # Small run

    def practice(self, which):
        """Answers to read, on documents of the extra searches, and the speed. No development search is used."""
        ordinary, start = set(self._tasks()["ordinary"]), time.time()
        model = self._model(which)
        print(f"loaded in {time.time() - start:.0f} s, {torch.cuda.memory_allocated() / 1e9:.1f} GB")
        known = set().union(*(load_conditions(self.config["quest_dir"], s) for s in ("train", "val", "test")))
        number = {title: i for i, title in enumerate(self.documents.titles)}
        extra = [q for q in load_extra(self.config["quest_dir"]) if q.text not in known]
        extra = [q for q in extra if any(title in number for title in q.gold)]
        some, rng = [extra[i] for i in self._rng(3).permutation(len(extra))[:PRACTICE]], self._rng(4)
        docs = [number[rng.choice([t for t in q.gold if t in number])] for q in some]
        for way in self.k["ways"][which]:
            asked = [self._article(model, doc, way, ordinary) for doc in docs]
            prompts = [question(q.text, *own) for q, own in zip(some, asked)]
            prompts += [question(q.text, *own) for q, own in zip(some[1:] + some[:1], asked)]
            pieces, start = sum(map(len, model._prompts(prompts))), time.time()
            sure, in_format = model.sure(prompts, self.k["ask_budget"][which])
            took, yes = time.time() - start, np.exp(sure)
            print(
                f"\n{way}: {len(prompts) / took:.1f} questions and {pieces / took:.0f} word pieces per second, "
                f"answers in the right form {in_format.mean():.3f} (lowest {in_format.min():.3f}), "
                f"most memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB"
            )
            for i in range(10):
                print(
                    f"  {yes[i]:.2f} {some[i].text} | {yes[i + PRACTICE]:.2f} {some[(i + 1) % PRACTICE].text}",
                    end="",
                )
                print(f" <- {self.documents.titles[docs[i]]}")
            if way != "title":
                print("  for example:", prompts[3][:900].replace("\n", "\n    "))
        asked = [self._article(model, doc, "full", ordinary) for doc in docs[:BLOCK]]
        prompts, start = [request(*own, self.k["facts"]) for own in asked], time.time()
        answers = model.write(prompts, self.k["answer"], *self.k["write_at_once"][which])
        took, facts = time.time() - start, [facts_of(a, self.k["facts"], done) for a, done in answers]
        print(
            f"\nwrote about {len(answers) / took:.2f} documents per second, {np.mean([len(f) for f in facts]):.1f} facts "
            f"each, {np.mean([done for _, done in answers]):.0%} finished, "
            f"most memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB"
        )
        for q, doc, own in list(zip(some, docs, facts))[:20]:
            print(f"\n{self.documents.titles[doc]} [{q.text}]: {clean(self.documents.text(doc))[:300]!r}")
            print("   ->", " | ".join(own))

    # Stage 1: does it know?

    def ask(self, which, way):
        path = self.runs / f"Y-know-{which}-{way}_partial.jsonl"
        saved, start = self._tasks(), time.time()
        tasks, ordinary = {task["query"]: task for task in saved["know"]}, set(saved["ordinary"])
        if path.exists() and len(path.read_text().splitlines()) == len(tasks):
            return
        model = self._model(which)

        def work(query):
            docs, conditions = tasks[query]["correct"] + tasks[query]["wrong"], self.by_id[query].conditions
            asked = [self._article(model, doc, way, ordinary) for doc in docs]
            prompts = [question(condition, *own) for own in asked for condition in conditions]
            sure, in_format = model.sure(prompts, self.k["ask_budget"][which])
            size = (len(docs), len(conditions))
            rows = zip(sure.reshape(size).tolist(), in_format.reshape(size).tolist())
            return docs, [{"yes": yes, "in format": right} for yes, right in rows]

        each_query(tasks, work, path)
        self.log(f"Y-know-{which}-{way}", seconds=time.time() - start)

    def judge_know(self):
        tasks = self._tasks()["know"]
        today = {
            name: load_run(self.path(run))
            for name, run in (("search", "J-trained"), ("reranker", "M-reranked"))
        }
        ratings, titles = evidence.people(), self.documents.titles
        won, by_people, in_format = defaultdict(list), defaultdict(lambda: defaultdict(list)), {}
        scores = {name: {} for name in today}
        for task in tasks:
            for name, run in today.items():
                place = {doc: -i for i, doc in enumerate(run[task["query"]])}
                scores[name][task["query"]] = {doc: place[doc] for doc in task["correct"] + task["wrong"]}
        for which, ways in self.k["ways"].items():
            for way in ways:
                name = f"{which}, {way}"
                rows = map(
                    json.loads, (self.runs / f"Y-know-{which}-{way}_partial.jsonl").read_text().splitlines()
                )
                rows = {row["query"]: row for row in rows}
                scores[name] = {
                    id: dict(zip(row["docs"], (sum(own["yes"]) for own in row["scores"])))
                    for id, row in rows.items()
                }
                every = [x for row in rows.values() for own in row["scores"] for x in own["in format"]]
                in_format[name] = round(float(np.mean(every)), 4)
        for which in self.k["ways"]:  # not a rule: would the two know more together?
            both = scores[f"{which}, full and the reranker"] = {}
            for id, own in scores[f"{which}, full"].items():
                order = [
                    {doc: i for i, doc in enumerate(sorted(s, key=s.get))}
                    for s in (own, scores["reranker"][id])
                ]
                both[id] = {doc: order[0][doc] + order[1][doc] for doc in own}
        for task in tasks:
            q = self.by_id[task["query"]]
            for name, own in scores.items():
                own = own[q.id]
                won[name].append(wins(own, task["correct"], task["wrong"]))
                for kind in ("complete", "partial or none", "not rated"):
                    some = [
                        d for d in task["correct"] if evidence.kind_of(ratings[q.id].get(titles[d])) == kind
                    ]
                    if some:
                        by_people[name][kind].append(wins(own, some, task["wrong"]))
        table = {name: percent(bootstrap_ci(values, 0)) for name, values in won.items()}
        against = {
            name: percent(paired_diff_ci(values, won["reranker"], 0))
            for name, values in won.items()
            if "," in name
        }
        hidden = paired_diff_ci(won["small, nameless"], won["small, full"], 0)
        passed = [w for w in self.k["ways"] if np.mean(won[f"{w}, full"]) >= np.mean(won["reranker"])]
        self.facts(
            **{
                "stage 1": {
                    "searches": len(tasks),
                    "a correct document stands above a wrong one": table,
                    "against the reranker": against,
                    "by what people said about the text": {
                        name: {kind: [round(100 * float(np.mean(v)), 1), len(v)] for kind, v in own.items()}
                        for name, own in by_people.items()
                    },
                    "answers in the right form": in_format,
                    "rule 1. it knows": passed,
                    "rule 3. it works without the name": bool(hidden[0] >= -self.k["loses"]),
                    "small model, name hidden against shown": percent(hidden),
                    "goes on": bool(passed),
                }
            }
        )
        print(json.dumps(self.facts()["stage 1"], indent=1))

    # Stage 2: does it say so by itself?

    def _writer(self):
        return "small" if "small" in self.facts()["stage 1"]["rule 1. it knows"] else "large"

    def _write_tasks(self):
        tasks = self._tasks()["write"]
        return tasks if self._writer() == "small" else tasks[: len(tasks) // 2]

    def write(self):
        """Facts about every document of stage 2, written without seeing a search."""
        path, start, which = self.runs / "Y-facts_partial.jsonl", time.time(), self._writer()
        docs = sorted({doc for task in self._write_tasks() for doc in task["correct"] + task["wrong"]})
        length = {doc: min(len(self.documents.text(doc)), 3000) for doc in docs}
        docs = sorted(docs, key=lambda doc: -length[doc])
        blocks = {str(i): docs[i : i + BLOCK] for i in range(0, len(docs), BLOCK)}
        if path.exists() and len(path.read_text().splitlines()) == len(blocks):
            return
        model = self._model(which)

        def work(block):
            prompts = [request(*self._article(model, d, "full", ()), self.k["facts"]) for d in blocks[block]]
            answers = model.write(prompts, self.k["answer"], *self.k["write_at_once"][which])
            if int(block) % (20 * BLOCK) == 0:
                print(f"{block} of {len(docs)} documents, {time.time() - start:.0f} s", flush=True)
            return blocks[block], [facts_of(answer, self.k["facts"], done) for answer, done in answers]

        each_query(blocks, work, path)
        self.log("Y-write", seconds=time.time() - start)

    def _written(self):
        rows = map(json.loads, (self.runs / "Y-facts_partial.jsonl").read_text().splitlines())
        return {doc: own for row in rows for doc, own in zip(row["docs"], row["scores"])}

    @torch.inference_mode()
    def sort_again(self, part):
        """Search again with the facts as extra vectors, and with those of another document."""
        path, start, k = self.runs / f"Y-sorted-{part}.json", time.time(), self.k
        if path.exists():
            return
        unsaid.stem = root
        model, folder = self._searcher(part)
        embedder, vectors, written = (
            WordEmbedder(**model, device=DEVICE),
            Vectors.of_index(folder),
            self._written(),
        )
        mine = {q.id for q in self.split(part)[2]}
        tasks = [task for task in self._write_tasks() if task["query"] in mine]
        texts = sorted({fact for t in tasks for doc in t["correct"] + t["wrong"] for fact in written[doc]})
        alone = embedder.documents([f"{fact}." for fact in texts], k["fact_tokens"], 256)
        alone, none = dict(zip(texts, alone)), np.zeros((0, vectors.dim), dtype=np.float32)
        rows = []
        for task, words in zip(tasks, embedder.queries([self.by_id[t["query"]].text for t in tasks])):
            q, docs = self.by_id[task["query"]], task["correct"] + task["wrong"]
            search, best = torch.from_numpy(words).to(DEVICE).float(), []
            for some in np.array_split(np.array(docs), max(1, len(docs) // 100)):
                stored, real = pad(vectors.read(some), DEVICE)
                best.append(
                    (search @ stored.float().transpose(1, 2)).masked_fill(~real[:, None], -9).amax(-1)
                )
            best = torch.cat(best)
            facts = [np.concatenate([alone[f] for f in written[doc]] or [none]) for doc in docs]
            other = [facts[i] for i in shuffled(len(docs), self._rng(5, int(q.id.split("-")[1])))]
            ways = {
                "as it is": best.sum(1),
                "with facts": add_facts(best, search, facts),
                "with the facts of another document": add_facts(best, search, other),
            }
            row = {"query": q.id, "type": q.type, "vectors added": [len(f) for f in facts]}
            for name, scores in ways.items():
                ranked = [docs[i] for i in scores.argsort(descending=True, stable=True).tolist()]
                row[name] = {n: guessed_recall(self.gold[q.id], ranked, n, k["share"]) for n in (100, 300)}
            needs = [unsaid.telling(c) for c in q.conditions]
            row[
                "unsaid"
            ] = []  # (correct document?, does a fact say it?) for each condition a document doesn't say
            for doc in docs:
                text = unsaid.said(unsaid.full_text(self.documents, doc))
                lines = [unsaid.said(fact) for fact in written[doc]]
                for need in needs:
                    if need and not need <= text:
                        row["unsaid"].append((doc in task["correct"], any(need <= line for line in lines)))
            rows.append(row)
        path.write_text(json.dumps(rows))
        self.log("Y-sort", seconds=time.time() - start)

    def judge_facts(self):
        rows = [r for p in range(3) for r in json.loads((self.runs / f"Y-sorted-{p}.json").read_text())]
        ways = ("as it is", "with facts", "with the facts of another document")
        out = {"searches": len(rows), "writer": self._writer()}
        for n in ("100", "300"):
            value = {way: [row[way][n] for row in rows] for way in ways}
            out[f"recall@{n}, guessed"] = {way: percent(bootstrap_ci(v, 0)) for way, v in value.items()}
            gain = {way: paired_diff_ci(value[way], value["as it is"], 0) for way in ways[1:]}
            out[f"gain at {n}"] = {way: percent(own) for way, own in gain.items()}
            if n == "100":
                own = gain["with facts"]
                out["rule 2. it says so by itself"] = bool(own[0] >= self.k["gain"] and own[1] > 0)
        said = [pair for row in rows for pair in row["unsaid"]]
        out["an unsaid condition is written down"] = {
            name: [
                round(100 * float(np.mean([w for c, w in said if c == right])), 1),
                sum(c == right for c, _ in said),
            ]
            for name, right in (("correct documents", True), ("wrong documents", False))
        }
        written = self._written()
        out["facts per document"] = round(float(np.mean([len(f) for f in written.values()])), 1)
        out["vectors added per document"] = round(
            float(np.mean([n for r in rows for n in r["vectors added"]])), 1
        )
        out["documents written about"] = len(written)
        self.facts(**{"stage 2": out})
        print(json.dumps(out, indent=1))


def stage(config, name, *args):
    getattr(KnowsExperiment(config), name)(*args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--small", choices=("small", "large"), help="only a few answers to read, by this model"
    )
    parser.add_argument("--large-writes", action="store_true", help="let the large model write in stage 2")
    args = parser.parse_args()
    config = load_config("configs/knows.yaml")

    def do(name, *more):
        in_own_process(stage, config, name, *more)

    do("prepare")
    if args.small:
        do("practice", args.small)
        return
    for which, ways in config["knows"]["ways"].items():
        for way in ways:
            do("ask", which, way)
    do("judge_know")
    if not json.loads(Path("results/knows.json").read_text())["stage 1"]["goes on"]:
        print("stopped after stage 1: no model knows more than the reranker")
        return
    passed = json.loads(Path("results/knows.json").read_text())["stage 1"]["rule 1. it knows"]
    if "small" not in passed and not args.large_writes:
        print(
            "only the large model passed. It writes slowly: check the time that is left, then --large-writes"
        )
        return
    do("write")
    for part in range(3):
        do("sort_again", part)
    do("judge_facts")


if __name__ == "__main__":
    main()
