"""Revised plan, stage 1 (PLAN-2.md): softer attention, and links inside and between documents.

uv run python scripts/attention.py --config configs/pilot.yaml [--only inside ...]

Needs the finished baselines from run.py. Finished stages are skipped, so a stopped run can continue.
"""

import argparse
import json
import time
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
from run import DEVICE, Experiment

from mcr.attention import search, shuffle_inside
from mcr.config import load_config
from mcr.data import gold_numbers
from mcr.embed import load_index
from mcr.fuse import rrf
from mcr.links import nearest, random_links, rerank_with_links
from mcr.metrics import recall_at_k
from mcr.models import Embedder
from mcr.rerank import each_query
from mcr.runs import load_run, load_scores
from mcr.tune import choose_in_rotation

# Which settings each method may choose from: (temperature, whole_query, neighbours, document).
METHODS = {
    "A-attention": lambda t, w, n, d: n == d == 0,
    "A-soft-only": lambda t, w, n, d: n == d == 0 and w == 1,
    "A-mix-only": lambda t, w, n, d: n == d == 0 and t == 0,
    "B-links": lambda t, w, n, d: True,
    "B-neighbours-only": lambda t, w, n, d: d == 0,
    "B-document-only": lambda t, w, n, d: n == 0,
}
RANDOM_METHODS = {"B-random": METHODS["B-links"], "B-random-neighbours-only": METHODS["B-neighbours-only"]}


class LinkedExperiment(Experiment):
    def merged(self):
        """B9 with the wording of B4c: does linking a document's scores beat merging its ranked lists?"""
        runs = [load_run(self.path(run)) for run in ("B2c", "B4c", "B7-average")]
        self.save("B9c", {q.id: rrf([run[q.id] for run in runs], self.depth) for q in self.and_queries})

    def inside(self):
        self._inside("inside", METHODS)

    def inside_random(self):
        """The same search, with random sentences as neighbours and a random document as the whole."""
        self._inside("inside_random", RANDOM_METHODS, random=True)

    def _inside(self, stage, methods, random=False):
        if all(self.path(method).exists() for method in methods):
            return
        grid, seed = self.config["attention"], self.config["seed"]
        limits = self.config["indexes"]["sentences"]
        embedder = Embedder(**self.config["models"][limits["model"]], device=DEVICE)
        texts, parts = [], []
        for q in self.and_queries:  # the wording of B4c, which matches the conditions
            parts.append(list(range(len(texts), len(texts) + 1 + len(q.conditions))))
            texts += [q.original, *q.conditions]
        texts = [embedder.query(text) for text in texts]
        queries = embedder.encode(texts, limits["max_tokens"], limits["token_budget"])
        del embedder

        start = time.time()
        vectors, doc_of_piece = load_index(self.index_folder("sentences"))
        whole, numbers = load_index(self.index_folder("whole"))
        assert (numbers == np.arange(len(self.documents))).all()
        links = {}
        if random:
            links["order"] = shuffle_inside(doc_of_piece, seed)
            links["document_link"] = random_links(len(whole), 1, seed)[:, 0]
        settings = [
            (t, w, n, d)
            for n, d, w, t in product(
                grid["neighbours"], grid["document"], grid["whole_query"], grid["temperatures"]
            )
        ]
        found = search(
            queries, parts, vectors, doc_of_piece, whole, settings, self.depth,
            grid["block"], DEVICE, **links,
        )  # fmt: skip
        # Compact arrays: as Python lists, 240 settings would need about 8 GB.
        found = {s: (ids.int().cpu().numpy(), values.cpu().numpy()) for s, (ids, values) in found.items()}
        self.log(stage, seconds=time.time() - start)
        self._choose(stage, methods, settings, found)

    def _choose(self, stage, methods, settings, found):
        """Pick each method's settings on four fifths of the queries and use them on the rest."""
        number = {title: i for i, title in enumerate(self.documents.titles)}
        gold = [gold_numbers(q.gold, number) for q in self.and_queries]
        table = np.array(
            [
                [recall_at_k(g, docs[:100].tolist(), 100) for g, docs in zip(gold, found[s][0])]
                for s in settings
            ]
        )
        n_folds = self.config["attention"]["folds"]
        folds = np.random.default_rng(self.config["seed"]).permutation(len(gold)) % n_folds
        report = {
            "setting": ["temperature", "whole_query", "neighbours", "document"],
            "recall@100 of every setting": [
                [*s, round(float(r), 4)] for s, r in zip(settings, table.mean(axis=1))
            ],
            "chosen in each fold": {},
        }
        for method, allowed in methods.items():
            rows = [i for i, setting in enumerate(settings) if allowed(*setting)]
            chosen = [settings[rows[i]] for i in choose_in_rotation(table[rows], folds)]
            by_fold = Counter(dict(zip(folds.tolist(), chosen)).values())
            report["chosen in each fold"][method] = [
                [*setting, count] for setting, count in by_fold.most_common()
            ]
            results = {
                q.id: (found[setting][0][i], found[setting][1][i])
                for i, (q, setting) in enumerate(zip(self.and_queries, chosen))
            }
            self.save(method, results)
        out = Path("results") / f"{self.config['name']}-{stage.replace('_', '-')}-settings.json"
        out.write_text(json.dumps(report, indent=1))

    def between(self):
        if not self.path("C-links").exists():
            path = self.index_folder("whole") / f"links-{self.config['links']['per_document']}.npy"
            if not path.exists():
                start = time.time()
                vectors, _ = load_index(self.index_folder("whole"))
                np.save(path, nearest(vectors, self.config["links"]["per_document"], 1000, DEVICE))
                self.log("links", seconds=time.time() - start)
            self._between("C-links", np.load(path))

    def between_random(self):
        if not self.path("C-random").exists():
            links = random_links(
                len(self.documents), self.config["links"]["per_document"], self.config["seed"]
            )
            self._between("C-random", links)

    def _between(self, run, links):
        """B10, but half of its documents come from links of the best ones found so far."""
        first_search, known = load_run(self.path("B8")), load_scores(self.path("B10"))
        score_pairs = self.reranker()
        scored = 0

        def work(id):
            nonlocal scored

            def score(docs):  # B10 already scored many of these with the same model
                nonlocal scored
                new = [doc for doc in docs if doc not in known[id]]
                known[id].update(zip(new, score_pairs(id, new) if new else []))
                scored += len(new)
                return [known[id][doc] for doc in docs]

            budget = self.config["rerank"]["candidates"]
            return rerank_with_links(first_search[id], links, score, budget, self.config["links"]["batch"])

        start = time.time()
        try:
            results = each_query([q.id for q in self.and_queries], work, self.runs / f"{run}_partial.jsonl")
        finally:
            self.log(run, seconds=time.time() - start, new_pairs=scored)
        self.save(run, results)


STAGES = ["merged", "inside", "inside_random", "between", "between_random"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--only", nargs="+", choices=STAGES, default=STAGES)
    args = parser.parse_args()
    experiment = LinkedExperiment(load_config(args.config))
    for stage in STAGES:
        if stage in args.only:
            getattr(experiment, stage)()


if __name__ == "__main__":
    main()
