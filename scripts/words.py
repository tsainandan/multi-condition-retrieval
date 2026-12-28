"""Tests D and E in PLAN-2.md: one vector per word piece (LateOn) against one per text (DenseOn),
then LateOn's results reranked.

uv run python scripts/words.py --config configs/pilot.yaml [--only dense words]

Stopped runs can continue.
"""

import argparse
import time

from run import DEVICE, Experiment

from mcr.config import load_config
from mcr.embed import build_index, load_index
from mcr.models import WordEmbedder
from mcr.words import search_words

WORD_RUNS = {"words": "D-words", "words-300": "D-words-300"}
STAGES = ["dense", "words", "dense-300", "words-300", "rerank-words"]


class WordExperiment(Experiment):
    def words(self, name):
        if self.path(WORD_RUNS[name]).exists():
            return
        settings = self.config["indexes"][name]
        model = self.config["models"][settings["model"]]
        self.index_and_search(name, model, self.index_folder(name), settings, self.queries, WORD_RUNS[name])

    def index_and_search(self, name, model, folder, settings, queries, run):
        embedder = WordEmbedder(**model, device=DEVICE)
        start = time.time()
        try:
            self.embed_words(embedder, folder, model, settings, range(len(self.documents)))
        finally:
            self.log(f"index-{name}", seconds=time.time() - start, redone=embedder.redone)
        start = time.time()
        ids, scores = self.search_words(embedder, folder, queries)
        rows = zip(queries, ids.tolist(), scores.tolist())
        self.save(run, {q.id: (docs, values) for q, docs, values in rows})
        self.log(f"search-{name}", seconds=time.time() - start)

    def embed_words(self, embedder, folder, model, settings, docs):
        """Store the word vectors of the given documents, which are numbered by their place in `docs`."""
        build_index(
            folder,
            lambda texts: embedder.documents(texts, settings["max_tokens"], settings["texts_per_batch"]),
            lambda i: [self.text(docs[i])],
            n_docs=len(docs),
            docs_per_block=self.config["docs_per_block"],
            settings={
                "model": model,
                "split": "word pieces",
                "max_tokens": settings["max_tokens"],
                "precision": "float16",
            },
        )

    def search_words(self, embedder, folder, queries):
        words = embedder.queries([q.text for q in queries])
        vectors, doc_of_vector = load_index(folder)
        return search_words(
            words, vectors, doc_of_vector, self.depth, self.config["word_search_block"], DEVICE
        )

    def text(self, doc):
        return f"{self.documents.titles[doc]}\n{self.documents.text(doc)}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--only", nargs="+", choices=STAGES, default=STAGES)
    args = parser.parse_args()
    experiment = WordExperiment(load_config(args.config))
    for stage in STAGES:
        if stage in args.only:
            if stage == "rerank-words":  # B10's reranker, starting from LateOn's results
                experiment.rerank_run(stage, "D-words", "E-reranked", reuse=["B10", "C-links", "C-random"])
            else:
                experiment.words(stage) if stage in WORD_RUNS else experiment.index(stage)


if __name__ == "__main__":
    main()
