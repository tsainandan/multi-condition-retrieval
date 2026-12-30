"""PLAN-12.md: on searches with "not", subtract how well a document matches the unwanted part.

uv run python scripts/unwanted.py --small      (20 searches, checks the scores against test J's)
uv run python scripts/unwanted.py              (after reranker.py; the search alone, about 10 minutes)

Finished parts and scored queries are kept, so a stopped run can continue.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from reranker import RerankerExperiment
from run import DEVICE

from mcr.config import load_config
from mcr.embed import load_index
from mcr.metrics import bootstrap_ci, paired_diff_ci, recall_at_k
from mcr.models import WordEmbedder
from mcr.process import in_own_process
from mcr.report import finds_more
from mcr.runs import load_run, load_scores
from mcr.unwanted import best_weight, marked_parts, match_documents, split_search, subtract

BEFORE = "J-trained"
TEXTS = ["whole", "original", "wanted", "unwanted", "cut wanted", "cut unwanted"]


class UnwantedExperiment(RerankerExperiment):
    def __init__(self, config, small=False):
        super().__init__(config)
        self.rules, self.small = config["unwanted"], small
        self.part_of = {q.id: part for part in range(self.settings["parts"]) for q in self.split(part)[2]}
        self.nots = [q for q in self.queries if q.type == "NOT"]
        if small:
            self.nots = self.nots[: self.rules["small"]]
        self.mine = "Q-small" if small else "Q"

    def match(self, part):
        """How well the first 1,000 documents of today's search match each text of each query."""
        path = self.path(f"{self.mine}-match-{part}")
        if path.exists():
            return
        start, queries = time.time(), [q for q in self.nots if self.part_of[q.id] == part]
        first = load_run(self.path(BEFORE))
        model, folder = self._searcher(part)
        embedder = WordEmbedder(**model, device=DEVICE)
        vectors, doc_of_vector = load_index(folder)
        found = {}
        for q in queries:
            cut = split_search(q.text) or (q.text, q.text)  # not used if there is nothing to cut
            words = embedder.queries([q.text, q.original, *marked_parts(q), *cut])
            found[q.id] = match_documents(words, vectors, doc_of_vector, first[q.id], DEVICE)
            found[f"{q.id} words"] = np.array([len(own) for own in words])
        np.savez_compressed(path, **found)
        self.log(f"{self.mine}-match-{part}", seconds=time.time() - start)

    def judge(self):
        """Choose the weights, order the documents and apply rule 1."""
        first, before = load_run(self.path(BEFORE)), load_scores(self.path(BEFORE))
        match, words = {}, {}
        for part in range(self.settings["parts"]):
            saved = np.load(self.path(f"{self.mine}-match-{part}"))
            for q in self.nots:
                if self.part_of[q.id] == part:
                    match[q.id] = dict(zip(TEXTS, saved[q.id]))
                    words[q.id] = saved[f"{q.id} words"]
        # The whole search must get the scores it got in test J, which are sums and not averages.
        off = max(
            np.abs(match[q.id]["whole"] * words[q.id][0] - list(before[q.id].values())).max()
            for q in self.nots
        )
        print(f"largest difference from the scores of {BEFORE}: {off:.4f}")
        assert off < 0.05

        def ordered(prefix, weight):
            """`weight` maps a query to its weight. Searches that can't be cut stay as they are."""
            results = {}
            for q in self.nots:
                own, docs = match[q.id], first[q.id]
                if prefix and split_search(q.text) is None:
                    results[q.id] = docs, list(before[q.id].values())
                else:
                    wanted, unwanted = own[f"{prefix}wanted"], own[f"{prefix}unwanted"]
                    results[q.id] = subtract(docs, wanted, unwanted, weight[q.id])
            return results

        def recalls(results, k=100):
            return {id: recall_at_k(self.gold[id], docs, k) for id, (docs, _) in results.items()}

        weights, runs = {}, {"Today": {q.id: (first[q.id], None) for q in self.nots}}
        runs["Today, in QUEST's wording"] = {
            q.id: subtract(first[q.id], match[q.id]["original"], match[q.id]["original"], 0)
            for q in self.nots
        }
        tried = {}
        for name, prefix in (("marks", ""), ("simple cut", "cut ")):
            every = {w: recalls(ordered(prefix, dict.fromkeys(match, w))) for w in self.rules["weights"]}
            tried[name] = {w: float(np.mean(list(own.values()))) for w, own in every.items()}
            weights[name] = {p: best_weight(every, self.part_of, p) for p in range(self.settings["parts"])}
            chosen = {id: weights[name][self.part_of[id]] for id in match}
            runs[f"Wanted only, {name}"] = ordered(prefix, dict.fromkeys(match, 0))
            runs[f"Subtract, {name}"] = ordered(prefix, chosen)

        out = {
            "queries": len(self.nots),
            "weights chosen": weights,
            "every weight, all queries": tried,
            "runs": {},
        }
        out["cut by the simple rule"] = sum(split_search(q.text) is not None for q in self.nots)
        three = [q.id for q in self.nots if len(q.conditions) == 3]
        today = {k: recalls(runs["Today"], k) for k in (20, 50, 100)}
        for name, results in runs.items():
            own = {}
            for k in (20, 50, 100):
                values = recalls(results, k)
                pair = [list(values.values()), [today[k][id] for id in values]]
                own[f"recall@{k}"] = bootstrap_ci(pair[0], self.config["seed"])
                own[f"gain at {k}"] = paired_diff_ci(*pair, self.config["seed"])
            values = recalls(results)
            own["2 conditions"] = float(np.mean([v for id, v in values.items() if id not in three]))
            own["3 conditions"] = float(np.mean([v for id, v in values.items() if id in three]))
            out["runs"][name] = own
            print(
                f"{name:28s}", "  ".join(f"@{k} {own[f'recall@{k}'][0]:.1%}" for k in (20, 50, 100)), end="  "
            )
            print("gain at 100: {:+.1f} ({:+.1f} to {:+.1f})".format(*(100 * x for x in own["gain at 100"])))
        for name in ("marks", "simple cut"):
            pair = [list(recalls(runs[f"{way}, {name}"]).values()) for way in ("Subtract", "Wanted only")]
            out[f"Subtract minus Wanted only, {name}"] = paired_diff_ci(*pair, self.config["seed"])
        gain = out["runs"]["Subtract, marks"]["gain at 100"]
        over = out["Subtract minus Wanted only, marks"]
        out["rule 1"] = bool(finds_more(gain, self.rules["gain"]) and over[0] > 0)
        print("weights:", weights, "\nevery weight:", tried, "\nagainst Wanted only:", over)
        print("rule 1:", "passes" if out["rule 1"] else "fails")
        if not self.small:
            for name in ("marks", "simple cut"):
                self.save(f"Q-subtract-{name.replace(' ', '-')}", runs[f"Subtract, {name}"])
        path = Path("results") / f"unwanted{'-small' if self.small else ''}.json"
        path.write_text(json.dumps(out, indent=1))


def stage(config, name, small, *args):
    getattr(UnwantedExperiment(config, small), name)(*args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/unwanted.yaml")
    parser.add_argument("--small", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    for part in range(config["train"]["parts"]):
        in_own_process(stage, config, "match", args.small, part)
    in_own_process(stage, config, "judge", args.small)


if __name__ == "__main__":
    main()
