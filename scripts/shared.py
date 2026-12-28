"""Test N in PLAN-5.md: points shared between documents, used in three ways.

uv run python scripts/shared.py --config configs/pilot.yaml [--part 0]     (after train.py)
uv run python scripts/shared.py --config configs/full.yaml --report        (only score finished parts)

Finished stages are kept, so a stopped run can continue. None takes more than about 10 minutes.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from reranker import RerankerExperiment
from run import DEVICE

from mcr.attention import merge_best
from mcr.config import load_config
from mcr.embed import load_index
from mcr.metrics import bootstrap_ci, paired_diff_ci, recall_at_k
from mcr.models import WordEmbedder
from mcr.points import (
    best_points,
    find_points,
    link,
    meaning_at,
    nearest_point,
    random_points,
    rarity,
    search_links,
)
from mcr.process import in_own_process
from mcr.report import GROUPS, query_scores
from mcr.runs import load_run, load_scores
from mcr.words import no_results, query_words, weighted_scores

BEFORE = "J-trained"
PLAIN = "plain"


class SharedExperiment(RerankerExperiment):
    def __init__(self, config):
        super().__init__(config)
        self.how = config["shared"]

    def points(self, part):
        """Find the points of each size and link every document to them."""
        folder = self._points_folder(part)
        if (folder / "done.json").exists():
            return
        folder.mkdir(parents=True, exist_ok=True)
        start = time.time()
        vectors, doc_of_vector = load_index(self._vectors_folder(part))
        n_docs, block = len(self.documents), self.how["assign_block"]
        begins = np.searchsorted(doc_of_vector, np.arange(n_docs + 1))
        rng = np.random.default_rng([self.config["seed"], part])
        docs = np.sort(rng.permutation(n_docs)[: self.how["sample"]])
        sample = np.concatenate([vectors[begins[d] : begins[d + 1]] for d in docs])
        sample = torch.from_numpy(sample).to(DEVICE)
        points = {}
        for size in self.how["sizes"]:
            points[size] = find_points(sample, size, self.how["rounds"], self.config["seed"], block)
            np.save(folder / f"{size}-points.npy", points[size].cpu().numpy())
            print(f"part {part}: found {size} points, {time.time() - start:.0f} seconds", flush=True)
        del sample
        own = {
            size: np.lib.format.open_memmap(
                folder / f"{size}-of-vector.npy", "w+", dtype=np.uint16, shape=(len(vectors),)
            )
            for size in points
        }
        step = self.config["docs_per_block"]
        spans = [(begins[i], begins[min(i + step, n_docs)]) for i in range(0, n_docs, step)]
        for low, high in spans:
            group = torch.from_numpy(np.array(vectors[low:high])).to(DEVICE)
            for size, found in points.items():
                own[size][low:high] = nearest_point(group, found, block).cpu().numpy()
        facts = {}
        for size in points:  # one at a time, to keep memory use low
            point, doc, shared = [], [], np.zeros(size, dtype=np.int64)
            for low, high in spans:
                own_points, own_docs = link(own[size][low:high], doc_of_vector[low:high], size)
                shared += np.bincount(own_points, minlength=size)
                point.append(own_points.astype(np.uint16))
                doc.append(own_docs)
            point, doc = np.concatenate(point), np.concatenate(doc)
            np.savez(folder / f"{size}-links.npz", points=point, docs=doc)
            facts[size] = {
                "links per document": len(point) / n_docs,
                "documents per point (10%, half, 90%)": np.percentile(shared, [10, 50, 90]).tolist(),
                "points without documents": int((shared == 0).sum()),
            }
            print(f"part {part}, {size} points: {facts[size]}", flush=True)
        self.log(f"N-points-{part}", seconds=time.time() - start)
        (folder / "done.json").write_text(json.dumps(facts, indent=1))

    def only_points(self, part):
        """Search this part's queries with the links alone."""
        queries, words = self.split(part)[2], None
        for size in self.how["sizes"]:
            run = f"N-only-{size}-part-{part}"
            if self.path(run).exists():
                continue
            start = time.time()
            words = words or self._embed(part, queries)
            folder = self._points_folder(part)
            links = np.load(folder / f"{size}-links.npz")
            points = torch.from_numpy(np.load(folder / f"{size}-points.npy"))
            ids, scores = search_links(
                words, points, links["points"], links["docs"], self.depth, self.how["link_block"], DEVICE
            )
            self._save_rows(run, queries, ids, scores)
            self.log(run, seconds=time.time() - start)

    def try_ways(self, part):
        """Search for the queries kept aside in every way, and choose the best one."""
        report = self._report_n(part)
        if "chosen" in report:
            return
        aside = self.split(part)[1]
        ways = [(PLAIN,)] + [("rarity", s) for s in self.how["strength"]]
        ways += [
            ("walk", f, n, w)
            for f in self.how["first"]
            for n in self.how["added"]
            for w in self.how["weight"]
        ]
        start = time.time()
        found = self._search_ways(part, aside, load_run(self.path(f"M-lists-{part}")), ways)
        self.log(f"N-try-{part}", seconds=time.time() - start)
        recall = {}
        for way, (ids, _) in found.items():
            recall[way] = self._recall({q.id: docs for q, docs in zip(aside, ids.tolist())})
        best = {
            kind: max((way for way in ways if way[0] == kind), key=recall.get) for kind in ("rarity", "walk")
        }
        report["recall@100 on the queries kept aside"] = {_name(way): r for way, r in recall.items()}
        report |= {"best": best, "chosen": max(ways, key=recall.get)}  # plain comes first, so it wins ties
        self._save_report_n(part, report)
        print(f"part {part}: chose {report['chosen']}, best of each {best}", flush=True)

    def score_ways(self, part):
        """Search this part's queries with the best of each way, and with the walk's control."""
        if self.path(f"N-part-{part}").exists():
            return
        report, queries = self._report_n(part), self.split(part)[2]
        rarity_way, walk = (tuple(report["best"][kind]) for kind in ("rarity", "walk"))
        chosen = tuple(report["chosen"])
        ways = {"plain": (PLAIN,), "rarity": rarity_way, "walk": walk, "random": ("random", *walk[1:])}
        start = time.time()
        found = self._search_ways(part, queries, load_run(self.path(BEFORE)), list(ways.values()))
        for name, way in ways.items():
            self._save_rows(f"N-{name}-part-{part}", queries, *found[way])
        self._save_rows(f"N-part-{part}", queries, *found[chosen])
        self.log(f"N-score-{part}", seconds=time.time() - start)

    def _search_ways(self, part, queries, before, ways):
        """Search all documents for the queries, once for each way to weigh and add words."""
        size, n_docs = self.how["decide"], len(self.documents)
        folder = self._points_folder(part)
        points = np.load(folder / f"{size}-points.npy")
        links = np.load(folder / f"{size}-links.npz")
        rare = rarity(links["points"], size, n_docs)
        vectors, doc_of_vector = load_index(self._vectors_folder(part))
        own = np.load(folder / f"{size}-of-vector.npy", mmap_mode="r")
        begins = np.searchsorted(doc_of_vector, np.arange(n_docs + 1))
        words = self._embed(part, queries)
        nearest = nearest_point(
            torch.from_numpy(np.concatenate(words)).to(DEVICE), torch.from_numpy(points).to(DEVICE), 1000
        ).cpu()
        rare_words = iter(rare[nearest.numpy()])
        walks = sorted({(way[0], way[1]) for way in ways if way[0] in ("walk", "random")})
        most = max((way[2] for way in ways if way[0] in ("walk", "random")), default=0)
        rows, kinds = [], []  # one row per word: its vector, and what it is
        for number, (q, own_words) in enumerate(zip(queries, words)):
            parts = [own_words]
            kinds += [("query", 0, float(next(rare_words))) for _ in own_words]
            for kind, first in walks:
                spans = [slice(begins[d], begins[d + 1]) for d in before[q.id][:first]]
                linked = [np.unique(own[span]) for span in spans]
                seed = [self.config["seed"], part, number]
                picked = (
                    best_points(linked, rare, most) if kind == "walk" else random_points(linked, most, seed)
                )
                parts.append(
                    meaning_at(
                        picked,
                        np.concatenate([vectors[span] for span in spans]),
                        np.concatenate([own[span] for span in spans]),
                    )
                )
                kinds += [((kind, first), place, 0.0) for place in range(len(picked))]
            rows.append(np.concatenate(parts))
        weights = torch.tensor([[_weight(way, *kind) for kind in kinds] for way in ways], device=DEVICE)
        rows, query_of_word = query_words(rows, DEVICE)
        best = {way: no_results(len(queries), DEVICE) for way in ways}
        step = self.how["docs_per_block"]
        for first in range(0, n_docs, step):
            end = min(first + step, n_docs)
            low, high = begins[first], begins[end]
            totals = weighted_scores(
                rows,
                query_of_word,
                weights,
                len(queries),
                torch.from_numpy(np.array(vectors[low:high])).to(DEVICE),
                doc_of_vector[low:high],
                end - first,
                self.config["word_search_block"] // 2,
            )
            ids = torch.arange(first, end, device=DEVICE).expand(len(queries), -1)
            for way, scores in zip(ways, totals):
                best[way] = merge_best(best[way], (ids, scores), self.depth)
        return best

    def join(self):
        """One run for each way, over the queries of all parts."""
        names = [
            "",
            *(f"-only-{size}" for size in self.how["sizes"]),
            "-plain",
            "-rarity",
            "-walk",
            "-random",
        ]
        for name in names:
            joined = {}
            for part in range(self.settings["parts"]):
                scores = load_scores(self.path(f"N{name}-part-{part}"))
                joined |= {id: (list(s), list(s.values())) for id, s in scores.items()}
            self.save(f"N{name or '-chosen'}", joined)

    def report(self):
        """Score every way against J-trained and apply the rules in PLAN-5.md, section 2."""
        seed = self.config["seed"]
        names = ["N-chosen", *(f"N-only-{size}" for size in self.how["sizes"])]
        names += ["N-plain", "N-rarity", "N-walk", "N-random", BEFORE]
        if self.path("M-reranked").exists():
            names.append("M-reranked")
        runs = {name: load_run(self.path(name)) for name in names}

        def scores(name, group, k=100):
            found = query_scores(
                runs[name], self.queries, self.gold, group, lambda g, r: recall_at_k(g, r, k)
            )
            return list(found.values())

        def against(name, other, group):
            return paired_diff_ci(scores(name, group), scores(other, group), seed)

        result = {}
        for group in GROUPS:
            if not scores(BEFORE, group):
                continue
            result[group] = {"queries": len(scores(BEFORE, group))}
            for name in names:
                entry = {f"recall@{k}": float(np.mean(scores(name, group, k))) for k in (20, 50, 100, 1000)}
                entry["recall@100 95% interval"] = bootstrap_ci(scores(name, group), seed)[1:]
                entry["minus J-trained"] = against(name, BEFORE, group)
                result[group][name] = entry
            result[group]["walk minus random"] = against("N-walk", "N-random", group)
            if "M-reranked" in names:
                result[group]["M minus N"] = against("M-reranked", "N-chosen", group)
        gain, low, _ = result["AND"]["N-chosen"]["minus J-trained"]
        loss = result["AND"][f"N-only-{self.how['decide']}"]["minus J-trained"]
        verdict = {
            "passes": gain >= self.how["margin"] and low > 0,
            "points can replace vectors": loss[1] > -self.how["margin"],
        }
        parts = {part: self._report_n(part) for part in range(self.settings["parts"])}
        out = Path("results") / f"{self.config['name']}-shared.json"
        everything = {"settings": self.how, "verdict": verdict, "groups": result, "parts": parts}
        out.write_text(json.dumps(everything, indent=1))
        for group in ("AND", "ALL"):
            print(f"\n{group}, {result[group]['queries']} queries")
            for name in names:
                entry = result[group][name]
                print(f"  {name}: {entry['recall@100']:.3f}, {_points(entry['minus J-trained'])}")
            for name in ("walk minus random", "M minus N"):
                if name in result[group]:
                    print(f"  {name}: {_points(result[group][name])}")
        print(f"\nverdict: {verdict}; saved to {out}")

    def _embed(self, part, queries):
        """Query vectors, from the model that stored this part's documents."""
        chosen = self._report(part)["chosen"]
        model = self.plain if chosen == "untrained" else {"name": chosen}
        words = WordEmbedder(**model, device=DEVICE).queries([q.text for q in queries])
        torch.cuda.empty_cache()
        return words

    def _vectors_folder(self, part):
        plain = self._report(part)["chosen"] == "untrained"
        return self.index_folder("words" if plain else f"trained-{part}")

    def _points_folder(self, part):
        return self.index_folder(f"points-{part}")

    def _save_rows(self, run, queries, ids, scores):
        rows = zip(queries, ids.tolist(), scores.tolist())
        self.save(run, {q.id: (docs, values) for q, docs, values in rows})

    def _report_n(self, part):
        path = self._report_path_n(part)
        return json.loads(path.read_text()) if path.exists() else {}

    def _save_report_n(self, part, report):
        self._report_path_n(part).write_text(json.dumps(report, indent=1))

    def _report_path_n(self, part):
        return Path("results") / f"{self.config['name']}-shared-part-{part}.json"


def _weight(way, kind, place, rare):
    """How much one word counts. `kind` is "query" or the walk it was added by, `place` its rank there."""
    if kind == "query":
        return rare ** way[1] if way[0] == "rarity" else 1.0
    if way[0] in ("walk", "random") and kind == way[:2] and place < way[2]:
        return way[3]
    return 0.0


def _name(way):
    return " ".join(map(str, way))


def _points(difference):
    return "{:+.1f} ({:+.1f} to {:+.1f})".format(*(100 * value for value in difference))


def run_stage(config, stage, *args):
    getattr(SharedExperiment(config), stage)(*args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--part", nargs="+", type=int)
    parser.add_argument("--report", action="store_true", help="only score finished parts")
    args = parser.parse_args()
    config = load_config(args.config)
    if not args.report:
        for part in args.part if args.part is not None else range(config["train"]["parts"]):
            for stage in ("lists", "points", "only_points", "try_ways", "score_ways"):
                in_own_process(run_stage, config, stage, part)
        if args.part is not None:
            return
        in_own_process(run_stage, config, "join")
    in_own_process(run_stage, config, "report")


if __name__ == "__main__":
    main()
