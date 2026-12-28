"""Run the baselines in PLAN.md. Finished stages are skipped, so a stopped run can continue.

uv run python scripts/run.py --config configs/pilot.yaml [--only whole bm25 ...]
"""

import argparse
import json
import time
from pathlib import Path

from mcr.bm25 import bm25_search
from mcr.config import load_config
from mcr.data import Documents, load_queries, pilot_sample
from mcr.embed import build_index, load_index
from mcr.fuse import rrf
from mcr.models import Embedder, Reranker
from mcr.rerank import only_new, rerank_all
from mcr.runs import load_run, load_scores, save_run
from mcr.search import best_piece_scores, combine, top_k
from mcr.split import chunks, sentences

SPLITTERS = {"whole": lambda text: [text], "chunks": chunks, "sentences": sentences}
# index name: baseline with the whole query, baseline with the split query
BASELINES = {"whole": ("B2", "B5"), "chunks": ("B3", "B6"), "sentences": ("B4", "B7"), "check": ("X2", None)}
# Test D in PLAN-2.md, run by words.py.
BASELINES |= {"dense": ("D-one-vector", None), "dense-300": ("D-one-vector-300", None)}
# merged run: the runs whose ranked lists it combines
MERGES = {"B8": ["B1", "B3"], "B9": ["B2", "B4", "B7-average"]}
STAGES = ["bm25", "whole", "check", "chunks", "sentences", "fuse", "rerank"]
DEVICE = "cuda"


class Experiment:
    baselines = BASELINES
    merges = MERGES

    def __init__(self, config, final=False):
        self.config = config
        self.depth = config["depth"]
        self.runs = Path("runs") / config["name"]
        self.runs.mkdir(parents=True, exist_ok=True)
        folder = Path(config["quest_dir"])
        self.documents = Documents(folder / "documents.jsonl")
        self.queries = load_queries(folder, config.get("queries", "dev"), final)
        if config["pilot"]:
            self.queries, keep = pilot_sample(
                self.documents,
                load_queries(folder, "train"),
                config["pilot"]["queries"],
                config["pilot"]["documents"],
                config["seed"],
            )
            self.documents = self.documents.subset(keep)
        self.and_queries = [q for q in self.queries if q.type.startswith("AND")]
        setup = {"config": config, "queries": [q.id for q in self.queries], "titles": self.documents.titles}
        (self.runs / "setup.json").write_text(json.dumps(setup))

    def index_folder(self, name):
        """Where vectors are stored. The test-set run uses those of the full run."""
        return Path("indexes") / self.config.get("vectors_of", self.config["name"]) / name

    def path(self, run):
        return self.runs / f"{run}.npz"

    def save(self, run, results):
        save_run(self.path(run), results, self.depth)

    def log(self, stage, **facts):
        """Add up timings across stopped and continued runs."""
        path = self.runs / "timings.json"
        timings = json.loads(path.read_text()) if path.exists() else {}
        old = timings.get(stage, {})
        timings[stage] = {key: round(value + old.get(key, 0), 2) for key, value in facts.items()}
        path.write_text(json.dumps(timings, indent=2))
        print(f"{stage}: {timings[stage]}", flush=True)

    def bm25(self):
        if self.path("B1").exists():
            return
        start = time.time()
        texts = (f"{title}\n{self.documents.text(i)}" for i, title in enumerate(self.documents.titles))
        found = bm25_search(texts, [q.text for q in self.queries], self.depth)
        self.save("B1", {q.id: result for q, result in zip(self.queries, found)})
        self.log("bm25", seconds=time.time() - start)

    def index(self, name):
        whole_run, split_run = self.baselines[name]
        if self.path(whole_run).exists():
            return
        settings = self.config["indexes"][name]
        embedder = Embedder(**self.config["models"][settings["model"]], device=DEVICE)
        limits = {"max_tokens": settings["max_tokens"], "token_budget": settings["token_budget"]}
        folder = self.index_folder(name)
        start = time.time()
        try:
            build_index(
                folder,
                lambda texts: embedder.encode(texts, **limits),
                lambda doc: self._pieces(embedder, settings["split"], doc),
                n_docs=len(self.documents),
                docs_per_block=self.config["docs_per_block"],
                settings={
                    "model": self.config["models"][settings["model"]],
                    "split": settings["split"],
                    "max_tokens": settings["max_tokens"],
                },
            )
        finally:
            self.log(f"index-{name}", seconds=time.time() - start, tokens=embedder.tokens)

        start = time.time()
        rows = [q.text for q in self.queries]
        if split_run:
            rows += [q.original for q in self.and_queries]
            rows += [condition for q in self.and_queries for condition in q.conditions]
        vectors = embedder.encode([embedder.query(text) for text in rows], **limits)
        del embedder
        pieces, doc_of_piece = load_index(folder)
        scores = best_piece_scores(
            vectors, pieces, doc_of_piece, len(self.documents), self.config["search_block"], DEVICE
        )
        n, m = len(self.queries), len(self.and_queries)
        if split_run:
            self.save(f"{whole_run}c", self._ranked([q.id for q in self.and_queries], scores[n : n + m]))
            self._split_query_runs(name, split_run, scores[n + m :])
        self.save(whole_run, self._ranked([q.id for q in self.queries], scores[:n]))
        self.log(f"search-{name}", seconds=time.time() - start, pieces=len(pieces))

    def _pieces(self, embedder, split, doc):
        title = self.documents.titles[doc]
        return [embedder.document(title, piece) for piece in SPLITTERS[split](self.documents.text(doc))]

    def _ranked(self, ids, scores):
        docs, values = top_k(scores, self.depth)
        return {id: result for id, *result in zip(ids, docs.tolist(), values.tolist())}

    def _split_query_runs(self, name, split_run, scores):
        combined = {"average": {}, "minimum": {}}
        alone = {}
        start = 0
        for q in self.and_queries:
            own = scores[start : start + len(q.conditions)]
            start += len(q.conditions)
            for how, results in combined.items():
                results |= self._ranked([q.id], combine(own, how)[None])
            alone |= self._ranked([f"{q.id}|{i}" for i in range(len(own))], own)
        for how, results in combined.items():
            self.save(f"{split_run}-{how}", results)
        self.save(f"conditions-{name}", alone)

    def fuse(self):
        for name, parts in self.merges.items():
            runs = [load_run(self.path(part)) for part in parts]
            shared = [id for id in runs[0] if all(id in run for run in runs)]
            self.save(name, {id: rrf([run[id] for run in runs], self.depth) for id in shared})

    def reranker(self, texts=None):
        """A function that scores (query id, documents) with the reranker model."""
        settings = self.config["rerank"]
        model = Reranker(**self.config["models"]["reranker"], device=DEVICE)
        text = texts or {q.id: q.text for q in self.queries}

        def score(id, docs):
            pairs = [(text[id], f"{self.documents.titles[d]}\n{self.documents.text(d)}") for d in docs]
            return model.score(pairs, settings["max_doc_tokens"], settings["token_budget"]).tolist()

        return score

    def rerank(self):
        self.rerank_run("rerank", "B8", "B10")

    def rerank_run(self, stage, first_search, run, reuse=()):
        """Rerank the top of `first_search` and save it as `run`. `reuse` lists runs of the same reranker."""
        if not self.path(run).exists():
            found = load_run(self.path(first_search))
            candidates = {q.id: found[q.id][: self.config["rerank"]["candidates"]] for q in self.and_queries}
            self.rerank_lists(stage, candidates, run, reuse)

    def rerank_lists(self, stage, candidates, run, reuse=(), texts=None):
        """Rerank a list of documents for each query id and save the result as `run`."""
        known = {id: {} for id in candidates}
        for other in reuse:
            if self.path(other).exists():
                for id, scores in load_scores(self.path(other)).items():
                    known.setdefault(id, {}).update(scores)
        scored = 0
        score_pairs = self.reranker(texts)

        def score(id, docs):
            nonlocal scored
            scores = score_pairs(id, docs)
            scored += len(docs)
            return scores

        start = time.time()
        try:
            results = rerank_all(candidates, only_new(score, known), self.runs / f"{stage}_partial.jsonl")
        finally:
            self.log(stage, seconds=time.time() - start, pairs=scored)
        self.save(run, results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--only", nargs="+", choices=STAGES, default=STAGES)
    args = parser.parse_args()
    experiment = Experiment(load_config(args.config))
    for stage in STAGES:
        if stage in args.only:
            experiment.index(stage) if stage in BASELINES else getattr(experiment, stage)()


if __name__ == "__main__":
    main()
