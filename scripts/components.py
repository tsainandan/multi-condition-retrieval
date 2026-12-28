"""Test K in PLAN-4.md: how many components does a document need?

uv run python scripts/components.py --config configs/pilot.yaml            (after train.py)
uv run python scripts/components.py --config configs/full.yaml --check     (no merging: must equal test J)
uv run python scripts/components.py --config configs/full.yaml --report    (only score finished runs)

Uses the word vectors stored by test J. Each query is searched with the model that never saw its conditions.
Stopped runs can continue.
"""

import argparse
import json
import time
from collections import deque
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from run import DEVICE
from train import TrainExperiment

from mcr.attention import merge_best
from mcr.components import WAYS, group_block, smallest_enough
from mcr.config import load_config
from mcr.embed import load_index
from mcr.metrics import bootstrap_ci, paired_diff_ci, recall_at_k
from mcr.models import WordEmbedder
from mcr.process import in_own_process
from mcr.report import GROUPS, query_scores
from mcr.runs import load_run, save_run
from mcr.words import no_results, query_words, search_components

UNMERGED = "J-trained"
# Document length in 100-word chunks, as in PLAN-3.md, section 13.
LENGTHS = {"up to 100 words": (1, 1), "100 to 200": (2, 2), "200 to 400": (3, 4), "over 400": (5, 10**9)}


class ComponentExperiment(TrainExperiment):
    def __init__(self, config):
        super().__init__(config)
        self.how = config["components"]
        self.folder = self.runs / "components"
        self.folder.mkdir(exist_ok=True)

    def search_part(self, part, check=False):
        """Search all documents for this part's queries, once for every way and size."""
        path = self.folder / f"part-{part}{'-check' if check else ''}.pt"
        queries = self.split(part)[2]
        state = torch.load(path) if path.exists() else {"next": 0, "best": {}}
        if state["next"] == len(self.documents):
            return
        start = time.time()
        # The workers must split off before this process touches the GPU.
        with get_context("fork").Pool(self.how["workers"]) as pool:
            chosen = self._report(part)["chosen"]
            if chosen == "untrained":
                model, folder = self.plain, self.index_folder("words")
            else:
                model, folder = {"name": chosen}, self.index_folder(f"trained-{part}")
            words = query_words(
                WordEmbedder(**model, device=DEVICE).queries([q.text for q in queries]), DEVICE
            )
            torch.cuda.empty_cache()
            vectors, doc_of_vector = load_index(folder)
            begins = np.searchsorted(doc_of_vector, np.arange(len(self.documents) + 1))
            best = {key: tuple(t.to(DEVICE) for t in kept) for key, kept in state["best"].items()}
            groupings = self._unmerged if check else self._groupings
            for number, (first, end, found) in enumerate(groupings(pool, folder, begins, state["next"]), 1):
                block = torch.from_numpy(np.array(vectors[begins[first] : begins[end]])).to(DEVICE)
                ids = torch.arange(first, end, device=DEVICE).expand(len(queries), -1)
                for key, (component, doc) in found.items():
                    totals = search_components(
                        *words, len(queries), block, component, doc, self.config["word_search_block"]
                    )
                    kept = best.get(key) or no_results(len(queries), DEVICE)
                    best[key] = merge_best(kept, (ids, totals), self.depth)
                if number % self.how["save_every"] == 0 or end == len(self.documents):
                    self._save_state(path, end, best)
                    print(f"part {part}: {end} documents, {time.time() - start:.0f} seconds", flush=True)
        self.log(f"components-{path.stem}", seconds=time.time() - start)

    def _blocks(self, begin):
        step = self.how["docs_per_block"]
        return [(i, min(i + step, len(self.documents))) for i in range(begin, len(self.documents), step)]

    def _groupings(self, pool, folder, begins, begin):
        """Every grouping of each block, in order. The workers stay only a few blocks ahead."""
        average = begins[-1] / len(self.documents)
        waiting, blocks = deque(), deque(self._blocks(begin))
        while blocks or waiting:
            while blocks and len(waiting) < 2 * self.how["workers"]:
                first, end = blocks.popleft()
                starts = begins[first : end + 1] - begins[first]
                task = (folder, begins[first], starts, first, self.how["sizes"], average, self.config["seed"])
                waiting.append((first, end, pool.apply_async(group_block, task)))
            first, end, result = waiting.popleft()
            yield first, end, result.get()

    def _unmerged(self, pool, folder, begins, begin):
        """Every vector stays its own component."""
        for first, end in self._blocks(begin):
            counts = np.diff(begins[first : end + 1])
            yield (
                first,
                end,
                {"unmerged": (np.arange(counts.sum()), np.repeat(np.arange(first, end), counts))},
            )

    def _save_state(self, path, done, best):
        partial = path.with_name("partial_" + path.name)
        torch.save(
            {"next": done, "best": {k: tuple(t.cpu() for t in kept) for k, kept in best.items()}}, partial
        )
        partial.rename(path)

    def compare_check(self, part):
        """How close the search without merging comes to test J's saved results."""
        ids, scores = torch.load(self.folder / f"part-{part}-check.pt")["best"]["unmerged"]
        saved = np.load(self.path(f"J-part-{part}"))
        order = [saved["queries"].tolist().index(q.id) for q in self.split(part)[2]]
        depth = ids.shape[1]
        same = ids.numpy() == saved["ids"][order][:, :depth]
        gap = np.abs(scores.numpy() - saved["scores"][order][:, :depth]).max()
        print(
            f"part {part}: {same.mean():.4%} of places hold the same document, top 100 {same[:, :100].mean():.4%}"
        )
        print(f"part {part}: largest score difference {gap:.6f}", flush=True)

    def join(self):
        """One run for each way and size, over the queries of all parts."""
        parts = range(self.settings["parts"])
        found = [torch.load(self.folder / f"part-{part}.pt")["best"] for part in parts]
        for way, size in found[0]:
            joined = {}
            for part, best in zip(parts, found):
                ids, scores = (kept.tolist() for kept in best[way, size])
                joined |= {q.id: result for q, *result in zip(self.split(part)[2], ids, scores)}
            save_run(self.folder / f"K-{way}-{size}.npz", joined, self.depth)

    def report(self):
        """Score every way and size against no merging, and apply the rules in PLAN-4.md, section 4."""
        sizes, seed = self.how["sizes"], self.config["seed"]
        runs = {(w, s): load_run(self.folder / f"K-{w}-{s}.npz") for w in WAYS for s in sizes}
        runs["unmerged"] = load_run(self.path(UNMERGED))

        def scores(key, group, k=100, gold=self.gold):
            metric = query_scores(runs[key], self.queries, gold, group, lambda g, r: recall_at_k(g, r, k))
            return list(metric.values())

        def against(key, other, group, **options):
            return paired_diff_ci(scores(key, group, **options), scores(other, group, **options), seed)

        groups = [group for group in GROUPS if scores("unmerged", group)]
        result = {"unmerged": {g: self._entry(scores, "unmerged", g) for g in groups}}
        for way, size in [(w, s) for w in WAYS for s in sizes]:
            result[f"{way}-{size}"] = {
                g: self._entry(scores, (way, size), g)
                | {"minus unmerged": against((way, size), "unmerged", g)}
                | {f"minus {o}": against((way, size), (o, size), g) for o in WAYS[1:] if way == "meaning"}
                for g in groups
            }
        losses = {size: against(("meaning", size), "unmerged", "AND") for size in self.how["decide"]}
        first = self.how["decide"][0]
        controls = {
            other: against(("meaning", first), (other, first), "AND") for other in ("order", "random")
        }
        verdict = {
            "enough components": smallest_enough(losses, self.how["decide"], self.how["margin"]),
            "meaning is the right way": all(low > 0 for _, low, _ in controls.values()),
        }
        lengths = {}
        chunks = np.bincount(np.load(self.index_folder("chunks") / "docs.npy"), minlength=len(self.documents))
        for name, (low, high) in LENGTHS.items():
            gold = {id: {d for d in g if d >= 0 and low <= chunks[d] <= high} for id, g in self.gold.items()}
            lengths[name] = {"queries": len(scores("unmerged", "ALL", gold=gold))}
            lengths[name]["unmerged"] = bootstrap_ci(scores("unmerged", "ALL", gold=gold), seed)
            # Added after seeing the result: does merging push short or long documents up?
            lengths[name]["share of all documents"] = float(np.mean((chunks >= low) & (chunks <= high)))
            lengths[name]["share of the top 100"] = {
                key if key == "unmerged" else f"{key[0]}-{key[1]}": self._share(run, chunks, low, high)
                for key, run in runs.items()
            }
            for way, size in [(w, s) for w in ("meaning", "length") for s in sizes]:
                lengths[name][f"{way}-{size} minus unmerged"] = against(
                    (way, size), "unmerged", "ALL", gold=gold
                )
        out = Path("results") / f"{self.config['name']}-components.json"
        everything = {"settings": self.how, "verdict": verdict, "runs": result, "document length": lengths}
        out.write_text(json.dumps(everything, indent=1))
        self._print(result, lengths, verdict)
        print(f"\nsaved to {out}")

    @staticmethod
    def _share(run, chunks, low, high):
        found = chunks[np.concatenate([docs[:100] for docs in run.values()])]
        return float(np.mean((found >= low) & (found <= high)))

    def _entry(self, scores, key, group):
        seed = self.config["seed"]
        entry = {"queries": len(scores(key, group))}
        entry |= {f"recall@{k}": float(np.mean(scores(key, group, k))) for k in (20, 100, 1000)}
        return entry | {"recall@100 95% interval": bootstrap_ci(scores(key, group), seed)[1:]}

    def _print(self, result, lengths, verdict):
        def points(difference):
            average, low, high = (100 * value for value in difference)
            return f"{average:+.1f} ({low:+.1f} to {high:+.1f})"

        sizes = self.how["sizes"]
        for group in ("AND", "ALL"):
            if group in result["unmerged"]:
                print(f"\n{group}, recall@100 without merging {result['unmerged'][group]['recall@100']:.3f}")
                print("| Components | " + " | ".join(WAYS) + " | meaning - order | meaning - random |")
                for s in sizes:
                    cells = [points(result[f"{w}-{s}"][group]["minus unmerged"]) for w in WAYS]
                    cells += [
                        points(result[f"meaning-{s}"][group][f"minus {o}"]) for o in ("order", "random")
                    ]
                    print(f"| {s} | " + " | ".join(cells) + " |")
        print("\nLoss by document length, all query types, grouped by meaning")
        for name, found in lengths.items():
            cells = [f"{s}: {points(found[f'meaning-{s} minus unmerged'])}" for s in sizes]
            print(f"- {name}, {found['unmerged'][0]:.3f} without merging; " + "; ".join(cells))
        print(f"\nverdict: {verdict}")


def run_stage(config, stage, *args):
    getattr(ComponentExperiment(config), stage)(*args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--check", action="store_true", help="search without merging and compare with test J")
    parser.add_argument("--report", action="store_true", help="only score finished runs")
    args = parser.parse_args()
    config = load_config(args.config)
    parts = range(config["train"]["parts"])
    if not args.report:
        for part in parts:
            in_own_process(run_stage, config, "search_part", part, args.check)
            if args.check:
                in_own_process(run_stage, config, "compare_check", part)
        if args.check:
            return
        in_own_process(run_stage, config, "join")
    in_own_process(run_stage, config, "report")


if __name__ == "__main__":
    main()
