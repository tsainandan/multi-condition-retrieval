"""Checks of the search tool, by the rules of PLAN-7.md, section 5.

uv run python scripts/tool_check.py --same              rule 3: the tool against the experiment code, 500 documents
uv run python scripts/tool_check.py --quality           rule 1: the fast search on all development queries
uv run python scripts/tool_check.py --speed             rule 2: seconds per search on QUEST
uv run python scripts/tool_check.py --overlap           ProSearch: the fast list against the full one, without scores

Finished parts and queries are kept, so a stopped run can continue.
"""

import argparse
import json
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from reranker import PairScoring, RerankerExperiment
from run import DEVICE
from words import WordExperiment

from mcr.collection import Collection, import_index
from mcr.config import load_config
from mcr.elsewhere import load_prosearch
from mcr.embed import load_index
from mcr.engine import Engine
from mcr.fast import Keywords, Links, Vectors
from mcr.library import Library
from mcr.metrics import bootstrap_ci, paired_diff_ci, recall_at_k
from mcr.models import WordEmbedder
from mcr.process import in_own_process
from mcr.report import GROUPS, query_scores
from mcr.rerank import each_query
from mcr.runs import load_run, load_scores, save_run
from mcr.words import search_words

RESULTS = Path("results")
FULL = "M-reranked"  # the full search with the same rerankers, from test M


def save(name, **facts):
    (RESULTS / f"tool-{name}.json").write_text(json.dumps(facts, indent=1))


class SmallExperiment(PairScoring, WordExperiment):
    """The pilot's 500 documents and 20 queries, with the tool's models."""

    def experiment(self):
        """Search and rerank with the experiment code."""
        how = self.config["tool"]
        embedder = WordEmbedder(how["search_model"], DEVICE)
        model, limits = {"name": how["search_model"]}, self.config["indexes"]["words"]
        self.embed_words(embedder, self.index_folder("words"), model, limits, range(len(self.documents)))
        ids, scores = self.search_words(embedder, self.index_folder("words"), self.queries)
        rows = zip(self.queries, ids.tolist(), scores.tolist())
        self.save("experiment", {q.id: (docs, values) for q, docs, values in rows})
        first = load_scores(self.path("experiment"))
        found = {id: list(scores) for id, scores in first.items()}
        self._score_lists("experiment-scored", {"name": how["reranker"]}, self.queries, found)
        self.save("experiment-reranked", self._mixed("experiment-scored", first, self.queries, how["weight"]))

    def compare(self):
        """Search with the tool, comparing everything, and set its lists beside the experiment's."""
        how, folder = self.config["tool"], self.runs / "collection"
        shutil.rmtree(folder, ignore_errors=True)
        rows = (
            {"title": title, "place": "", "text": self.documents.text(i)}
            for i, title in enumerate(self.documents.titles)
        )
        import_index(folder, rows, self.index_folder("words"), how["search_model"], reads_title=True)
        collection = Collection(folder, how["search_model"], DEVICE)
        engine = Library(self.config).engine
        facts = self._set_beside(engine, collection)
        save("same", passes=facts["documents shared in the top 100, fewest"] == 100, **facts)
        print(json.dumps(facts, indent=1), flush=True)

        # Rounding depends on what is computed together. The tool reads one query at a time, and 100
        # documents before the next 200. With the experiment's batches, only a mistake could differ.
        read = engine.embedder.queries([q.text for q in self.queries], how["query_tokens"])
        vectors = {q.text: words for q, words in zip(self.queries, read)}
        engine.embedder = SimpleNamespace(queries=lambda texts, max_tokens: [vectors[t] for t in texts])
        engine.how = how | {"steps": how["steps"][-1:]}
        batches = self._set_beside(engine, collection)
        passes = facts["documents shared in the top 100, fewest"] == 100
        save("same", passes=passes, **facts, with_the_batches_of_the_experiment=batches)
        print("with the experiment's batches:", json.dumps(batches, indent=1))

    def _set_beside(self, engine, collection):
        expected, before = (load_run(self.path(run)) for run in ("experiment-reranked", "experiment"))
        shared, ordered, first = [], [], []
        for q in self.queries:
            steps = list(engine.search(collection, q.text))
            tool, own = steps[-1].places[:100], expected[q.id][:100]
            shared.append(len(set(tool) & set(own)))
            ordered.append(tool == own)
            first.append(steps[0].places == before[q.id][:300])
        return {
            "queries": len(shared),
            "queries with the same first 300 before the reranker": sum(first),
            "documents shared in the top 100, fewest": min(shared),
            "queries with the same documents in the top 100": sum(n == 100 for n in shared),
            "queries with the same order in the top 100": sum(ordered),
        }


def small_stage(config, stage):
    getattr(SmallExperiment(config), stage)()


def same(config):
    """Rule 3. Everything is compared, as in the experiment, so the top 100 must be the same."""
    config = config | {"name": "tool-pilot", "pilot": {"queries": 20, "documents": 500}}
    in_own_process(small_stage, config, "experiment")
    in_own_process(small_stage, config, "compare")


EXPERIMENT_QUERY_TOKENS = 32  # LateOn's own limit, used in every experiment on QUEST


class QualityExperiment(RerankerExperiment):
    """Development queries, each searched by the models of its own part, which never saw its conditions."""

    def __init__(self, config):
        super().__init__(config)
        self.tool = config["tool"]

    def collection(self, part):
        """The vectors and links of this part's model, and the keywords of the tool's QUEST collection."""
        folder = self.index_folder(f"points-{part}")
        links, points = np.load(folder / "65536-links.npz"), np.load(folder / "65536-points.npy")
        return SimpleNamespace(
            vectors=Vectors.of_index(self._searcher(part)[1]),
            links=Links(points, links["points"], links["docs"], DEVICE),
            keywords=Keywords.load(Path(self.tool["folder"]) / "quest" / "keywords"),
        )

    def first(self, part):
        """What the tool's fast steps give the reranker, for every query of this part."""
        self._first(f"T-first-{part}", part, self.split(part)[2])

    def _first(self, run, part, queries):
        if self.path(run).exists():
            return
        collection, queries = self.collection(part), {q.id: q.text for q in queries}
        engine = Engine(WordEmbedder(**self._searcher(part)[0], device=DEVICE), None, self.tool, DEVICE)
        full = load_scores(self.path("J-trained"))
        start = time.time()

        def work(id):
            words = engine.embedder.queries([queries[id]], self.tool["query_tokens"])[0]
            places, scores = engine.first(collection, queries[id], words, self.tool["steps"][-1])
            # Documents of the full search must have the same scores there, or something is wrong.
            # The experiments cut a search after 32 word pieces, which changes one of the 1,620.
            cut = len(words) > EXPERIMENT_QUERY_TOKENS
            for place, score in () if cut else zip(places, scores):
                if abs(full[id].get(place, score) - score) > 0.05:
                    raise ValueError(f"{id}: document {place} scores {score}, not {full[id][place]}")
            return places, scores

        try:
            results = each_query(list(queries), work, self.runs / f"{run}_partial.jsonl")
        finally:
            self.log(run, seconds=time.time() - start)
        self.save(run, results)

    def rerank(self, part):
        """Rerank those lists. Scores known from test M are reused: they come from the same model."""
        run = f"T-part-{part}"
        if self.path(run).exists():
            return
        report, queries = self._report_m(part), self.split(part)[2]
        known = {}
        for line in self._partial(f"M-scored-{part}").read_text().splitlines():
            row = json.loads(line)
            known[row["query"]] = dict(zip(row["docs"], row["scores"]))
        first = load_scores(self.path(f"T-first-{part}"))
        found = {id: list(scores) for id, scores in first.items()}
        self._score_lists(f"T-scored-{part}", self._model(part, report["check"]), queries, found, known)
        self.save(run, self._mixed(f"T-scored-{part}", first, queries, self.tool["weight"]))

    def compare(self):
        """Rule 1."""
        parts, seed, how = range(self.settings["parts"]), self.config["seed"], self.tool["check"]
        fast, first = {}, {}
        for part in parts:
            fast |= load_run(self.path(f"T-part-{part}"))
            first |= load_run(self.path(f"T-first-{part}"))
        runs = {"fast": fast, "full": load_run(self.path(FULL)), "fast, before the reranker": first}
        runs["full, before the reranker"] = {
            id: d[:300] for id, d in load_run(self.path("J-trained")).items()
        }
        result, holds = {}, []
        for group in GROUPS:
            scores = {
                (name, k): list(
                    query_scores(
                        run, self.queries, self.gold, group, lambda g, r, k=k: recall_at_k(g, r, k)
                    ).values()
                )
                for name, run in runs.items()
                for k in (20, 100, 300)
            }
            loss = paired_diff_ci(scores["fast", 100], scores["full", 100], seed)
            limit = how["loss"] if group in ("AND", "ALL") else how["loss_per_type"]
            if group in ("AND", "ALL", "ONE", "OR", "NOT"):
                holds.append(loss[1] > -limit)
            result[group] = {
                "queries": len(scores["fast", 100]),
                "fast at 100": bootstrap_ci(scores["fast", 100], seed),
                "full at 100": bootstrap_ci(scores["full", 100], seed),
                "fast minus full at 100": loss,
                "fast minus full at 20": paired_diff_ci(scores["fast", 20], scores["full", 20], seed),
                "held by the 300 it reads": {
                    name: float(np.mean(scores[f"{name}, before the reranker", 300]))
                    for name in ("fast", "full")
                },
            }
        same = [len(set(fast[id][:100]) & set(runs["full"][id][:100])) for id in fast]
        save(
            "quality",
            passes=len(holds) == 5 and all(holds),
            shared_in_top_100=float(np.mean(same)),
            groups=result,
        )
        for group, entry in result.items():
            gap = "{:+.1f} ({:+.1f} to {:+.1f})".format(*(100 * v for v in entry["fast minus full at 100"]))
            print(
                f"{group} ({entry['queries']}): full {entry['full at 100'][0]:.3f}, fast {entry['fast at 100'][0]:.3f}, {gap}"
            )
        print(f"rule 1 passes: {len(holds) == 5 and all(holds)}, checked on {len(holds)} groups")


def quality_stage(config, stage, *args):
    getattr(QualityExperiment(config), stage)(*args)


def quality(config):
    config = config | {"name": "full"}
    for part in range(config["train"]["parts"]):
        in_own_process(quality_stage, config, "first", part)
        in_own_process(quality_stage, config, "rerank", part)
    in_own_process(quality_stage, config, "compare")


def speed(config):
    """Rule 2, with the finished tool: development queries, one after the other."""
    from mcr.data import load_queries

    how, library = config["tool"]["check"], Library(config)
    queries = load_queries(config["quest_dir"], "dev")
    rng = np.random.default_rng(config["seed"])
    picked = [queries[i] for i in rng.permutation(len(queries))[: how["speed_queries"] + 1]]
    start = time.time()
    library.open("quest")
    library.load()
    print(f"ready after {time.time() - start:.0f} seconds", flush=True)
    seconds = {}
    for number, q in enumerate(picked):
        for step in library.search("quest", q.text, how["shown"]):  # with the matching words marked
            if number:  # the first search only warms up
                seconds.setdefault(step["name"], []).append(step["seconds"])
    table = {
        name: dict(zip(("half", "9 in 10", "slowest"), np.percentile(v, [50, 90, 100]).round(2).tolist()))
        for name, v in seconds.items()
    }
    page = table[f"read {config['tool']['steps'][0]}"]
    passes = page["half"] <= how["page_seconds"][0] and page["9 in 10"] <= how["page_seconds"][1]
    save("speed", passes=passes, queries=how["speed_queries"], seconds=table)
    print(json.dumps(table, indent=1), f"\nrule 2 passes: {passes}")


def overlap_stage(config, stage):
    """ProSearch without any score of correctness: does the fast list hold what the full search finds?

    Both search all six fields at once, as the tool does.
    """
    tool, runs = config["tool"], Path("runs/tool-prosearch")
    questions = load_prosearch("data/prosearch").questions
    if stage == "full":
        words = WordEmbedder(tool["search_model"], DEVICE).queries(
            [q.text for q in questions], tool["query_tokens"]
        )
        vectors, docs = load_index(tool["indexes"]["prosearch"])
        block = config["word_search_block"]
        found = search_words(words, vectors, docs, tool["steps"][-1], block, DEVICE)[0].tolist()
        results = {q.id: (docs, [0.0] * len(docs)) for q, docs in zip(questions, found)}
        save_run(runs / "full.npz", results, tool["steps"][-1])
    if stage == "fast":
        library = Library(config)
        collection, engine = library.open("prosearch"), Engine(library.embedder, None, tool, DEVICE)
        text = {q.id: q.text for q in questions}

        def work(id):
            words = engine.embedder.queries([text[id]], tool["query_tokens"])[0]
            return engine.first(collection, text[id], words, tool["steps"][-1])

        save_run(
            runs / "fast.npz", each_query(list(text), work, runs / "fast_partial.jsonl"), tool["steps"][-1]
        )


def overlap(config):
    runs = Path("runs/tool-prosearch")
    runs.mkdir(parents=True, exist_ok=True)
    for stage in ("full", "fast"):
        if not (runs / f"{stage}.npz").exists():
            in_own_process(overlap_stage, config, stage)
    full, fast = (load_run(runs / f"{stage}.npz") for stage in ("full", "fast"))
    facts = {"queries": len(full)}
    for k in (10, 100, 300):
        shared = [len(set(full[id][:k]) & set(fast[id][:k])) / k for id in full]
        facts[f"share of the full top {k} that is also in the fast one"] = float(np.mean(shared))
        facts[f"queries where at least 90% of the top {k} are the same"] = float(
            np.mean(np.array(shared) >= 0.9)
        )
    save("overlap", **facts)
    print(json.dumps(facts, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/tool.yaml")
    checks = {"same": same, "quality": quality, "speed": speed, "overlap": overlap}
    for name in checks:
        parser.add_argument(f"--{name}", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    for name, check in checks.items():
        if getattr(args, name):
            in_own_process(check, config) if name == "speed" else check(config)


if __name__ == "__main__":
    main()
