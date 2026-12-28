"""Round 1 of PLAN-3.md: learn while searching, check each condition, and rerank every query type.

uv run python scripts/round1.py --config configs/pilot.yaml [--only learn conditions]

Needs the runs of words.py. Stopped runs can continue.
"""

import argparse
import json
import time
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
import torch
from run import DEVICE, Experiment

from mcr.config import load_config
from mcr.data import gold_numbers
from mcr.embed import load_index
from mcr.learn import learn, next_to_read
from mcr.metrics import recall_at_k
from mcr.models import Embedder
from mcr.rerank import best_first
from mcr.runs import load_run, load_scores
from mcr.tune import choose_in_rotation

FIRST, WHOLE = ("D-words", "E-reranked")  # LateOn, and the reranker's scores of its top 300
SAME_RERANKER = [WHOLE, "B10", "C-links", "C-random"]


class SmarterExperiment(Experiment):
    def learn(self):
        """Test F: the reranker's scores of the first documents decide which ones it reads next."""
        self._learn("learn", "F-learned")

    def learn_shuffled(self):
        """Its control: the same, with the marks shuffled within each query."""
        self._learn("learn-shuffled", "F-shuffled", shuffle=True)

    def _learn(self, stage, run, shuffle=False):
        if self.path(run).exists():
            return
        grid, budget = self.config["learn"], self.config["rerank"]["candidates"]
        rng = np.random.default_rng(self.config["seed"])
        first_search, scores = load_run(self.path(FIRST)), load_scores(self.path(WHOLE))
        queries = self._query_vectors()
        vectors, numbers = load_index(self.index_folder("dense"))
        assert (numbers == np.arange(len(self.documents))).all()  # one vector per document, in order
        vectors = torch.from_numpy(np.array(vectors)).to(DEVICE).float()
        settings = list(product(grid["strength"], grid["start"], grid["merge"]))

        start = time.time()
        reads = {setting: {} for setting in settings}  # the documents read with each setting
        for q, query in zip(self.and_queries, queries):
            read = first_search[q.id][: grid["first_look"]]
            marks = np.array([scores[q.id][doc] for doc in read], dtype=np.float32)
            marks = torch.from_numpy(rng.permutation(marks) if shuffle else marks).to(DEVICE)
            for strength, weight in product(grid["strength"], grid["start"]):
                found = vectors @ learn(vectors[read], marks, query, weight, strength)
                learned = found.topk(min(self.depth, len(found))).indices.tolist()
                for merge in grid["merge"]:
                    more = next_to_read(learned, first_search[q.id], read, budget - len(read), merge)
                    reads[strength, weight, merge][q.id] = read + more
        self.log(f"{stage}-choose", seconds=time.time() - start)
        del vectors
        chosen = self._choose(stage, settings, reads)
        candidates = {q.id: reads[setting][q.id] for q, setting in zip(self.and_queries, chosen)}
        reuse = [*SAME_RERANKER, "F-learned"]
        self.rerank_lists(stage, candidates, run, reuse)

    def _query_vectors(self):
        limits = self.config["indexes"]["dense"]
        embedder = Embedder(**self.config["models"][limits["model"]], device=DEVICE)
        texts = [embedder.query(q.text) for q in self.and_queries]
        vectors = embedder.encode(texts, limits["max_tokens"], limits["token_budget"])
        return torch.from_numpy(np.asarray(vectors, dtype=np.float32)).to(DEVICE)

    def _choose(self, stage, settings, reads):
        """Pick settings by the share of correct documents read, always on other queries."""
        number = {title: i for i, title in enumerate(self.documents.titles)}
        gold = {q.id: gold_numbers(q.gold, number) for q in self.and_queries}
        table = np.array(
            [[recall_at_k(gold[q.id], reads[s][q.id], None) for q in self.and_queries] for s in settings]
        )
        folds = np.random.default_rng(self.config["seed"]).permutation(len(gold))
        folds %= self.config["learn"]["folds"]
        picks = choose_in_rotation(table, folds)
        first = load_run(self.path(FIRST))
        budget = self.config["rerank"]["candidates"]
        plain = [recall_at_k(gold[q.id], first[q.id], budget) for q in self.and_queries]
        report = {
            "setting": ["strength", "start", "merge"],
            "share of correct documents read": {
                "with the settings chosen on other queries": float(table[picks, range(len(gold))].mean()),
                "by reading the first search's list instead": float(np.mean(plain)),
                "every setting": [[*s, round(float(r), 4)] for s, r in zip(settings, table.mean(axis=1))],
            },
            "chosen in each fold": Counter(str(settings[picks[folds == fold][0]]) for fold in set(folds)),
        }
        out = Path("results") / f"{self.config['name']}-{stage}-settings.json"
        out.write_text(json.dumps(report, indent=1))
        return [settings[i] for i in picks]

    def conditions(self):
        """Test G: the reranker also scores each condition alone."""
        if self.path("G-conditions").exists():
            return
        first_search, whole = load_run(self.path(FIRST)), load_scores(self.path(WHOLE))
        budget = self.config["rerank"]["candidates"]
        texts = {f"{q.id}|{i}": text for q in self.and_queries for i, text in enumerate(q.conditions)}
        alone = "conditions-reranked"
        if not self.path(alone).exists():
            candidates = {id: first_search[id.split("|")[0]][:budget] for id in texts}
            self.rerank_lists("conditions", candidates, alone, texts=texts)
        each = load_scores(self.path(alone))
        results = {}
        for q in self.and_queries:
            docs = first_search[q.id][:budget]
            parts = [[each[f"{q.id}|{i}"][doc] for doc in docs] for i in range(len(q.conditions))]
            own = np.array([whole[q.id][doc] for doc in docs])
            results[q.id] = best_first(docs, (own + np.mean(parts, axis=0)) / 2)
        self.save("G-conditions", results)

    def all_types(self):
        """Test H: LateOn's results reranked for every query type, not only AND."""
        if self.path("H-all-types").exists():
            return
        first_search = load_run(self.path(FIRST))
        candidates = {q.id: first_search[q.id][: self.config["rerank"]["candidates"]] for q in self.queries}
        self.rerank_lists("all-types", candidates, "H-all-types", reuse=[WHOLE])


STAGES = ["learn", "learn_shuffled", "conditions", "all_types"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--only", nargs="+", choices=STAGES, default=STAGES)
    args = parser.parse_args()
    experiment = SmarterExperiment(load_config(args.config))
    for stage in STAGES:
        if stage in args.only:
            getattr(experiment, stage)()


if __name__ == "__main__":
    main()
