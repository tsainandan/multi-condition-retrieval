"""Does a search trained on QUEST help outside QUEST? (PLAN-6.md)

uv run python scripts/elsewhere.py --config configs/limit.yaml --pilot       (20 queries, 500 documents)
uv run python scripts/elsewhere.py --config configs/limit.yaml
uv run python scripts/elsewhere.py --config configs/prosearch.yaml

The models come from final_trained.py and final_reranker.py and aren't changed. Finished stages, blocks of
documents and scored queries are kept, so a stopped run can continue.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from reranker import PairScoring
from run import DEVICE
from words import WordExperiment

from mcr.bm25 import bm25_search
from mcr.config import load_config
from mcr.elsewhere import load_limit, load_prosearch, sample
from mcr.embed import load_index
from mcr.metrics import bootstrap_ci, group_mean_ci, ndcg_at_k, paired_diff_ci, recall_at_k
from mcr.models import WordEmbedder
from mcr.process import in_own_process
from mcr.report import breaks_down, verdict
from mcr.runs import load_run, load_scores
from mcr.words import search_words

PILOT = {"queries": 20, "documents": 500}
SEARCHES = ["plain", "trained"]
METRICS = {
    "recall@20": lambda gold, ranked: recall_at_k(gold, ranked, 20),
    "recall@50": lambda gold, ranked: recall_at_k(gold, ranked, 50),
    "recall@100": lambda gold, ranked: recall_at_k(gold, ranked, 100),
    "nDCG@10": lambda gold, ranked: ndcg_at_k(gold, ranked, 10),
}
# The first decides (rule 1). The others are for context.
COMPARISONS = [("trained-pair", "plain-pair"), ("trained", "plain")]
COMPARISONS += [("plain-pair", "plain"), ("trained-pair", "trained"), ("trained-pair", "keywords")]
COMPARISONS += [("trained reranker alone", "plain reranker alone")]


class ElsewhereExperiment(PairScoring, WordExperiment):
    """The searches of QUEST on another collection, where each query searches its own pool of documents."""

    def __init__(self, config):  # Experiment's own start would load QUEST
        self.config, self.how, self.depth = config, config["elsewhere"], config["depth"]
        self.runs = Path("runs") / config["name"]
        self.runs.mkdir(parents=True, exist_ok=True)
        if Path(config["folder"]).name == "limit":
            found = load_limit(config["folder"], self.how["per_type"], config["seed"])
        else:
            found = load_prosearch(config["folder"])
        if config["pilot"]:
            found = sample(found, config["pilot"]["queries"], config["pilot"]["documents"], config["seed"])
        self.texts, self.queries, self.pools = found.texts, found.questions, found.pools
        queries = [vars(q) | {"gold": sorted(q.gold)} for q in self.queries]
        setup = {"config": config, "documents": len(self.texts), "pools": self.pools, "queries": queries}
        (self.runs / "setup.json").write_text(json.dumps(setup, indent=1))

    def text(self, doc):
        return self.texts[doc]

    def keywords(self):
        if self.path("keywords").exists():
            return
        start, results = time.time(), {}
        for (first, end), queries in self._by_pool():
            found = bm25_search(self.texts[first:end], [q.text for q in queries], self.depth)
            results |= {
                q.id: ([first + d for d in docs], values) for q, (docs, values) in zip(queries, found)
            }
        self.save("keywords", results)
        self.log("keywords", seconds=time.time() - start)

    def search(self, name):
        """Store the documents' word vectors with plain or trained LateOn, and search them."""
        if self.path(name).exists():
            return
        plain = self.config["models"]["words"]
        model = plain if name == "plain" else {"name": self.how["trained_search"]}
        folder, embedder = self.index_folder(name), WordEmbedder(**model, device=DEVICE)
        start = time.time()
        try:
            limits = self.config["indexes"]["words"]
            self.embed_words(embedder, folder, model, limits, range(len(self.texts)))
        finally:
            self.log(f"index-{name}", seconds=time.time() - start, redone=embedder.redone)
        start, results = time.time(), {}
        vectors, doc_of_vector = load_index(folder)
        for pool, queries in self._by_pool():
            a, b = np.searchsorted(doc_of_vector, pool)
            words = embedder.queries([q.text for q in queries], self.how["query_tokens"])
            block = self.config["word_search_block"]
            ids, scores = search_words(words, vectors[a:b], doc_of_vector[a:b], self.depth, block, DEVICE)
            for q, docs, values in zip(queries, ids.tolist(), scores.tolist()):
                results[q.id] = docs, values
        self.save(name, results)
        self.log(f"search-{name}", seconds=time.time() - start, vectors=len(vectors))

    def rerank_pairs(self, name):
        """Reorder this search's top 300 with the reranker of the same kind."""
        if self.path(f"{name}-pair").exists():
            return
        plain = self.config["models"]["pairs"]
        model = plain if name == "plain" else self.how["trained_reranker"]
        stage = f"{name}-scored"
        self._score_lists(stage, model, self.queries, load_run(self.path(name)))
        first = load_scores(self.path(name))
        self.save(f"{name}-pair", self._mixed(stage, first, self.queries, self.how["weight"]))
        self.save(f"{name} reranker alone", self._mixed(stage, first, self.queries, 1))

    def _by_pool(self):
        for name, pool in self.pools.items():
            queries = [q for q in self.queries if q.pool == name]
            if queries:
                yield pool, queries


def run_stage(config, stage, *args):
    getattr(ElsewhereExperiment(config), stage)(*args)


def report(config):
    """Score every method for all queries and for each group, then apply the rules of PLAN-6.md."""
    folder, seed, how = Path("runs") / config["name"], config["seed"], config["elsewhere"]
    queries = json.loads((folder / "setup.json").read_text())["queries"]
    names = [
        "keywords",
        *SEARCHES,
        *(f"{s}-pair" for s in SEARCHES),
        *(f"{s} reranker alone" for s in SEARCHES),
    ]
    runs = {name: load_run(folder / f"{name}.npz") for name in names}
    scores = {
        metric: {name: [score(q["gold"], run[q["id"]]) for q in queries] for name, run in runs.items()}
        for metric, score in METRICS.items()
    }
    labels = [{"ALL", q["type"], *q["groups"]} for q in queries]
    result = {}
    for group in ["ALL", *sorted(set().union(*labels) - {"ALL"})]:
        rows = [i for i, own in enumerate(labels) if group in own]
        pick = {m: {n: np.array(v)[rows] for n, v in runs.items()} for m, runs in scores.items()}
        result[group] = {"queries": len(rows)} | {
            metric: {name: bootstrap_ci(values, seed) for name, values in own.items()}
            | {f"{a} minus {b}": paired_diff_ci(own[a], own[b], seed) for a, b in COMPARISONS}
            for metric, own in pick.items()
        }
    gain = result["ALL"]["recall@100"]["trained-pair minus plain-pair"]
    if folder.name.startswith("limit"):
        rules = {"breaks down": breaks_down(gain, how["harm"])}
    else:
        fields = sorted({q["type"] for q in queries})
        by_field = {
            name: group_mean_ci(
                [[v for v, q in zip(values, queries) if q["type"] == field] for field in fields], seed
            )
            for name, values in scores["nDCG@10"].items()
        }
        result["nDCG@10, average of the fields"] = by_field
        rules = {
            "training on QUEST": verdict(gain),
            "beats the best published result": by_field["trained-pair"][1] > how["published"],
        }
    out = Path("results") / f"{config['name']}-elsewhere.json"
    out.write_text(json.dumps({"settings": how, "rules": rules, "groups": result}, indent=1))
    for group, found in result.items():
        if "queries" in found:
            cells = [f"{name} {found['recall@100'][name][0]:.3f}" for name in names]
            gain = "{:+.1f} ({:+.1f} to {:+.1f})".format(
                *(100 * v for v in found["recall@100"]["trained-pair minus plain-pair"])
            )
            print(f"{group} ({found['queries']}): {', '.join(cells)}; trained-pair minus plain-pair {gain}")
    print(f"rules: {rules}; saved to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--pilot", action="store_true", help="20 queries and 500 documents, to test the code")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.pilot:
        config |= {"name": f"{config['name']}-pilot", "pilot": PILOT}
    in_own_process(run_stage, config, "keywords")
    for name in SEARCHES:
        in_own_process(run_stage, config, "search", name)
        in_own_process(run_stage, config, "rerank_pairs", name)
    report(config)


if __name__ == "__main__":
    main()
