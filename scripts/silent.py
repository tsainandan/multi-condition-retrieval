"""PLAN-16.md: store what a document doesn't say, as 16 extra vectors that learn by deleting words.

uv run python scripts/silent.py --small     a few steps, and the check that empty silent vectors change nothing
uv run python scripts/silent.py             all three stages, stopping where a rule says so (about 5 hours)
uv run python scripts/silent.py --said      the same training without deleting anything, up to exam B

It needs the results of train.py, reranker.py and run.py. Finished parts are kept, so a stopped run can continue.
"""

import argparse
import json
import pickle
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from more import TODAY
from reader import ReaderExperiment
from run import DEVICE

from mcr.attention import merge_best
from mcr.config import load_config
from mcr.embed import build_index
from mcr.fast import Vectors
from mcr.metrics import bootstrap_ci, guessed_recall, paired_diff_ci
from mcr.models import WordEmbedder
from mcr.process import in_own_process
from mcr.reader import pad
from mcr.report import GROUPS
from mcr.runs import load_scores
from mcr.silent import (
    SilentEmbedder,
    SilentTrainer,
    count_terms,
    exercise,
    read_both,
    root,
    roots,
    terms,
)
from mcr.words import no_results

KINDS = ("gaps", "said")  # words are deleted, or the control: nothing is deleted
FILLER = [
    "film",
    "films",
    "book",
    "books",
    "novel",
    "novels",
    "work",
    "works",
    "fiction",
    "nonfiction",
    "flora",
    "fauna",
    "plant",
    "plants",
    "animal",
    "animals",
    "bird",
    "birds",
    "tree",
    "trees",
    "genera",
    "genus",
    "species",
    "set",
    "shot",
    "based",
    "described",
    "about",
    "in",
    "of",
    "the",
    "a",
    "an",
    "and",
    "or",
    "by",
    "on",
    "that",
    "are",
    "from",
    "to",
    "with",
    "for",
    "non",
    "other",
    "its",
    "their",
]  # as in scripts/planning/unsaid.py


class SilentExperiment(ReaderExperiment):
    rule_names = (
        "1. silent vectors find more on AND",
        "2. so does the whole search",
        "3. no type of search surely loses",
    )

    def __init__(self, config, small=False, kind="gaps"):
        super().__init__(config, small)
        self.s = config["silent"] | (config["silent"]["small"] if small else {})
        self.more = self.more | {key: self.s[key] for key in ("gain", "gain_reranked")}
        self.kind = kind
        self.tag = "W-small" if small else "W"
        self.facts_path = Path("results") / f"silent{'-small' if small else ''}.json"
        self.share = self.s["share"]
        self.words = {
            "max_tokens": self.limits["max_tokens"],
            "texts_per_batch": self.limits["texts_per_batch"],
        }

    def _rng(self, *which):
        return np.random.default_rng([self.config["seed"], 16, *which])

    def _model_path(self):
        return self.models / f"{self.tag}-{self.kind}"

    def _pool_folder(self):
        return self.index_folder(f"{'small-' if self.small else ''}silent-pool-{self.kind}")

    # Exercises

    def prepare(self):
        """Count words, keep documents aside for exam A, and put similar documents together for the training."""
        path = self.runs / f"{self.tag}-exercises.pkl"
        if path.exists():
            return
        start, n = time.time(), len(self.documents)
        sample = self._rng(1).permutation(n)[: self.s["counted"]]
        counts = count_terms(self.text(int(doc)) for doc in sample)
        counts = {key: count for key, count in counts.items() if count >= self.s["least"]}
        print(f"{len(counts)} words and names can be deleted, {time.time() - start:.0f} s", flush=True)
        vectors = torch.from_numpy(np.load(self.index_folder("whole") / "vectors.npy")).to(DEVICE)
        exam = np.sort(self._rng(2).permutation(n)[: self.s["exam"]])
        free = torch.ones(n, dtype=torch.bool, device=DEVICE)
        free[torch.from_numpy(exam).to(DEVICE)] = False

        def groups(seeds, allowed):
            rows = []
            for some in np.array_split(seeds, len(seeds) // 200 + 1):
                at = torch.from_numpy(some).to(DEVICE)
                near = (vectors[at].float() @ vectors.float().T).masked_fill(~allowed, -2)
                near[torch.arange(len(at)), at] = 3  # the document itself comes first
                rows.append(near.topk(self.s["group"]).indices.cpu().numpy())
            return np.concatenate(rows)

        others = np.setdiff1d(np.arange(n), exam)
        needed = self.s["steps"] * self.s["per_step"] // self.s["group"]
        training = groups(self._rng(3).permutation(others)[:needed], free)
        with open(path, "wb") as file:
            pickle.dump(
                {
                    "counts": counts,
                    "exam": exam,
                    "exam groups": groups(exam, torch.ones_like(free)),
                    "training": training.reshape(self.s["steps"], -1, self.s["group"]),
                },
                file,
            )
        self.log(f"{self.tag}-prepare", seconds=time.time() - start)
        self.facts(
            **{"words that can be deleted": len(counts), "documents in training": len(np.unique(training))}
        )

    def _prepared(self):
        with open(self.runs / f"{self.tag}-exercises.pkl", "rb") as file:
            return pickle.load(file)

    def _exercise(self, group, place, counts, rng, gaps, known=None):
        texts = [self.text(int(doc)) for doc in group]
        known = known or [terms(text) for text in texts]
        return exercise(
            place,
            texts,
            counts,
            self.s["counted"],
            rng,
            self.s["least"],
            gaps,
            self.s["said"],
            delete=self.kind == "gaps",
            found=known,
        )

    def _batch(self, step, groups, counts):
        """The exercises of one step: the documents, their searches, whose they are, and who really says it."""
        rng, made = self._rng(4, step), []
        for group in groups:
            texts = [self.text(int(doc)) for doc in group]
            known = [terms(text) for text in texts]
            for place, text in enumerate(texts):
                made.append((text, self._exercise(group, place, counts, rng, self.s["gaps"], known)))
        made = [(text, own) for text, own in made if own]
        searches = [(i, search) for i, (_, own) in enumerate(made) for search in own.searches]
        said = [roots(text) for text, _ in made]
        says = torch.tensor([[set(search.key) <= words for words in said] for _, search in searches])
        return (
            [own.text for _, own in made],
            [s for _, s in searches],
            torch.tensor([i for i, _ in searches]),
            says,
        )

    # Training

    def train_silent(self):
        folder = self._model_path()
        if folder.exists():
            return
        ready, plain = self._prepared(), WordEmbedder(**self.plain, device=DEVICE)
        embedder = SilentEmbedder(
            **self.plain,
            count=self.s["vectors"],
            device=DEVICE,
            max_tokens=self.words["max_tokens"],
            dtype=torch.float32,
        )
        embedder.start_slots(self.config["seed"])
        steps, groups = self.s["steps"], ready["training"]
        trainer = SilentTrainer(
            embedder,
            self.s["rate"],
            steps,
            self.settings["temperature"],
            self.settings["token_budget"],
        )
        state, done, losses = self.models / f"{self.tag}-{self.kind}-state.pt", 0, []
        if state.exists():
            saved = trainer.load_state(state)
            done, losses = saved["done"], saved["losses"]
        start = began = time.time()
        with ThreadPoolExecutor(1) as ahead:  # the next exercises are made while these are used
            waiting = ahead.submit(self._batch, done, groups[done], ready["counts"]) if done < steps else None
            for step in range(done, steps):
                texts, searches, own, says = waiting.result()
                if step + 1 < steps:
                    waiting = ahead.submit(self._batch, step + 1, groups[step + 1], ready["counts"])
                asked = plain.queries([s.text for s in searches] + [s.gap for s in searches])
                losses.append(
                    trainer.step(
                        texts,
                        *pad(plain.documents(texts, **self.words), DEVICE),
                        *pad(asked[: len(searches)], DEVICE),
                        *pad(asked[len(searches) :], DEVICE),
                        own.to(DEVICE),
                        says.to(DEVICE),
                    )
                )
                if (step + 1) % 25 == 0 or step + 1 == steps:
                    now = np.mean(losses[-25:], axis=0).round(3).tolist()
                    speed = (step + 1 - done) / (time.time() - began)
                    left = (steps - step - 1) / speed / 60
                    print(f"{self.kind}, step {step + 1}: loss {now}, {left:.0f} min left", flush=True)
                if (step + 1) % self.s["save_every"] == 0 and step + 1 < steps:
                    trainer.save_state(state, done=step + 1, losses=losses)
                    self.log(f"{self.tag}-train-{self.kind}", seconds=time.time() - start)
                    start = time.time()
        embedder.model.save_pretrained(str(folder))
        state.unlink(missing_ok=True)
        self.log(f"{self.tag}-train-{self.kind}", seconds=time.time() - start)
        blocks = np.array_split(np.array(losses), min(25, steps))
        self.facts(**{f"loss, {self.kind}": [block.mean(0).round(4).tolist() for block in blocks]})

    def _embedder(self):
        return SilentEmbedder(
            str(self._model_path()),
            count=self.s["vectors"],
            device=DEVICE,
            max_tokens=self.words["max_tokens"],
        )

    def _store(self, folder, docs):
        """The silent vectors of these documents."""
        embedder = self._embedder()
        build_index(
            folder,
            lambda texts: embedder.documents(texts, self.words["texts_per_batch"]),
            lambda i: [self.text(int(docs[i]))],
            n_docs=len(docs),
            docs_per_block=self.config["docs_per_block"],
            settings={"model": str(self._model_path()), "vectors": self.s["vectors"]},
        )

    def _stored(self, folder):
        vectors = np.load(folder / "vectors.npy", mmap_mode="r")
        return vectors.reshape(-1, self.s["vectors"], vectors.shape[1])

    # The exams

    def _aside(self, part):
        return self.split(part)[1][: self.s["aside"] if self.small else None]

    def _pool(self):
        """A random share of all documents, and the correct ones of the searches kept aside."""
        random = np.setdiff1d(
            np.flatnonzero(self._rng(5).random(len(self.documents)) < 1 / self.share), self._exam()
        )
        parts = range(self.settings["parts"])
        gold = set().union(*(self.numbers(q) for part in parts for q in self._aside(part)))
        return random, np.union1d(random, sorted(gold))

    def _exam(self):
        return self._prepared()["exam"]

    def store_pool(self):
        start, folder = time.time(), self._pool_folder()
        if (folder / "vectors.npy").exists():
            return
        self._store(folder, self._pool()[1])
        self.log(f"{self.tag}-pool-{self.kind}", seconds=time.time() - start)

    def exam_a(self):
        """How often a word finds a document before it is deleted, after, and after with silent vectors."""
        name = f"exam A, {self.kind}"
        if name in self.facts():
            return
        start, ready = time.time(), self._prepared()
        made = [
            (int(doc), self._exercise(group, 0, ready["counts"], self._rng(6, int(doc)), 1))
            for doc, group in zip(ready["exam"], ready["exam groups"])
        ]
        made = [(doc, own) for doc, own in made if own]
        docs, searches = [doc for doc, _ in made], [own.searches[0] for _, own in made]
        plain, silent = WordEmbedder(**self.plain, device=DEVICE), self._embedder()
        asked = plain.queries([search.text for search in searches])
        whole = [self.text(doc) for doc in docs]
        holed = [own.text for _, own in made]
        versions = {
            "before": (plain.documents(whole, **self.words), None),
            "deleted": (plain.documents(holed, **self.words), None),
        }
        per_batch = self.words["texts_per_batch"]
        versions["deleted, with silent vectors"] = (
            versions["deleted"][0],
            silent.documents(holed, per_batch),
        )
        versions["before, with silent vectors"] = (versions["before"][0], silent.documents(whole, per_batch))
        scores = {}
        for version, (spoken, extra) in versions.items():
            rows = []
            for i in range(0, len(docs), 50):
                words, real = pad(asked[i : i + 50], DEVICE)
                some = [
                    np.concatenate([s, extra[i + j]]) if extra else s
                    for j, s in enumerate(spoken[i : i + 50])
                ]
                stored, kept = pad(some, DEVICE)
                best = (
                    (words.float() @ stored.float().transpose(1, 2)).masked_fill(~kept[:, None], -1).amax(-1)
                )
                rows.append((best * real).sum(1))
            scores[version] = torch.cat(rows)

        random, every = self._pool()
        needed, sayers = {r for search in searches for r in search.key}, defaultdict(set)
        for column, doc in enumerate(random):
            for r in roots(self.text(int(doc))) & needed:
                sayers[r].add(column)
        says = torch.zeros(len(searches), len(random), dtype=torch.bool)
        for row, search in enumerate(searches):
            says[row, sorted(set.intersection(*(sayers[r] for r in search.key)))] = True
        kept = self._stored(self._pool_folder())[np.searchsorted(every, random)]
        above, column = {version: torch.zeros(len(docs), device=DEVICE) for version in versions}, 0
        for chunk, said, both in read_both(
            asked, Vectors.of_index(self.index_folder("words")), kept, random, DEVICE
        ):
            wrong = ~says[:, column : column + len(chunk)].to(DEVICE)
            column += len(chunk)
            for version, own in scores.items():
                totals = both if version.endswith("silent vectors") else said
                above[version] += ((totals > own[:, None]) & wrong).sum(1)
        found = {
            version: (count < 100 / self.share).float().cpu().numpy() for version, count in above.items()
        }
        before, deleted, after = (float(found[v].mean()) for v in list(versions)[:3])
        out = {version: bootstrap_ci(row.tolist(), self.config["seed"]) for version, row in found.items()}
        won = (after - deleted) / (before - deleted) if before > deleted else 0.0
        goes_on = self.small or won >= self.s["wins_back"]
        own = np.array([v for v in versions["deleted, with silent vectors"][1]], dtype=np.float32)
        alike = np.einsum("dax,dbx->dab", own, own)
        alike = float(alike[:, ~np.eye(own.shape[1], dtype=bool)].mean())
        self.facts(
            **{
                name: {
                    "documents": len(docs),
                    "found": out,
                    "won back": won,
                    "goes on": goes_on,
                    "similarity between the silent vectors of a document": alike,
                    "median documents above": {v: float(c.median()) for v, c in above.items()},
                }
            }
        )
        self.log(f"{self.tag}-exam-a-{self.kind}", seconds=time.time() - start)
        print({v: [round(100 * float(x), 1) for x in row] for v, row in out.items()}, flush=True)
        print(f"exam A: won back {won:.1%}, goes on: {goes_on}", flush=True)

    def exam_b(self, part):
        """The searches kept aside, with test J's model alone and with silent vectors, in the pool."""
        path = self.path(f"{self.tag}-exam-b-{self.kind}-{part}").with_suffix(".json")
        if path.exists():
            return
        start, queries, (model, folder) = time.time(), self._aside(part), self._searcher(part)
        _, places = self._pool()
        asked = WordEmbedder(**model, device=DEVICE).queries([q.text for q in queries])
        lists = self._search(asked, folder, self._stored(self._pool_folder()), places)
        rows = []
        for q, *found in zip(queries, *(ids.tolist() for ids, _ in lists)):
            gold, row = self.numbers(q), {"query": q.id, "type": q.type}
            row |= {
                name: guessed_recall(self.gold[q.id], docs, 100, self.share)
                for name, docs in zip(("today", "new"), found)
            }
            needs = [{root(w) for w in c.lower().split() if w not in FILLER} for c in q.conditions]
            needs = needs[:-1] if q.type == "NOT" else needs
            row["documents"] = []
            for doc in sorted(gold):
                own = roots(self.text(doc))
                missing = sum(not need <= own for need in needs)
                missing = int(missing == len(needs)) if q.type == "OR" else missing
                near = [
                    bool(
                        guessed_recall([doc], [d for d in docs if d == doc or d not in gold], 100, self.share)
                    )
                    for docs in found
                ]
                row["documents"].append([missing, *near])
            rows.append(row)
        path.write_text(json.dumps(rows))
        self.log(f"{self.tag}-exam-b-{self.kind}", seconds=time.time() - start)

    def _search(self, asked, folder, silent, places):
        """The best documents of these places: (today's, with silent vectors)."""
        best = [no_results(len(asked), DEVICE), no_results(len(asked), DEVICE)]
        for docs, *totals in read_both(asked, Vectors.of_index(folder), silent, places, DEVICE):
            ids = torch.from_numpy(docs.astype(np.int64)).to(DEVICE).expand(len(asked), -1)
            best = [merge_best(old, (ids, new), self.depth) for old, new in zip(best, totals)]
        return best

    def judge_exam_b(self):
        rows = []
        for part in range(self.settings["parts"]):
            path = self.path(f"{self.tag}-exam-b-{self.kind}-{part}").with_suffix(".json")
            rows += json.loads(path.read_text())
        out, seed = {}, self.config["seed"]
        for group, kinds in GROUPS.items():
            own = [row for row in rows if row["type"] in kinds]
            if own:
                pair = [row["new"] for row in own], [row["today"] for row in own]
                out[group] = {
                    "searches": len(own),
                    "today": float(np.mean(pair[1])),
                    "new": float(np.mean(pair[0])),
                    "gain": paired_diff_ci(*pair, seed),
                }
                print(group, len(own), [round(100 * float(x), 1) for x in out[group]["gain"]], flush=True)
        by_unsaid = {}
        for name, low, high in (
            ("says everything", 0, 0),
            ("one unsaid", 1, 1),
            ("two or more unsaid", 2, 9),
        ):
            docs = [
                d
                for row in rows
                if row["type"] in GROUPS["AND"]
                for d in row["documents"]
                if low <= d[0] <= high
            ]
            if docs:
                by_unsaid[name] = [len(docs), *np.mean([d[1:] for d in docs], axis=0).tolist()]
                print("AND,", name, by_unsaid[name], flush=True)
        goes_on = self.small or out["AND"]["gain"][0] >= self.s["goes_on"]
        self.facts(
            **{f"exam B, {self.kind}": {"groups": out, "AND documents": by_unsaid, "goes on": goes_on}}
        )
        print(f"exam B: goes on: {goes_on}", flush=True)

    # The real test

    def store_all(self):
        if self.small or self.path(f"{self.tag}-part-{self.settings['parts'] - 1}").exists():
            return
        start = time.time()
        self._store(self.index_folder("silent"), range(len(self.documents)))
        self.log("index-silent", seconds=time.time() - start)

    def search(self, part):
        """All documents, for this part's searches. The small run uses empty silent vectors, which change nothing."""
        run = f"{self.tag}-part-{part}"
        if self.path(run).exists():
            return
        start, queries, today = time.time(), self.split(part)[2], load_scores(self.path(TODAY))
        model, folder = self._searcher(part)
        results = {q.id: (list(today[q.id]), list(today[q.id].values())) for q in queries}
        some = (queries[: self.s["read"]] if part == 0 else []) if self.small else queries
        if some:
            if self.small:
                silent = np.zeros((len(self.documents), self.s["vectors"], 128), dtype=np.float16)
            else:
                silent = self._stored(self.index_folder("silent"))
            asked = WordEmbedder(**model, device=DEVICE).queries([q.text for q in some])
            old, new = self._search(asked, folder, silent, range(len(self.documents)))
            same = np.mean(
                [set(list(today[q.id])[:100]) == set(ids[:100]) for q, ids in zip(some, old[0].tolist())]
            )
            print(
                f"part {part}: {same:.1%} of the searches get today's first 100 without silent vectors",
                flush=True,
            )
            if self.small:
                assert torch.allclose(old[1], new[1], atol=1e-3)  # the graphics card adds in any order
            results |= {q.id: (d, s) for q, d, s in zip(some, new[0].tolist(), new[1].tolist())}
        self.save(run, results)
        self.log(f"{self.tag}-search", seconds=time.time() - start)


def stage(config, name, small, kind, *args):
    getattr(SilentExperiment(config, small, kind), name)(*args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/silent.yaml")
    parser.add_argument("--small", action="store_true")
    parser.add_argument("--said", action="store_true", help="the control: train without deleting anything")
    args = parser.parse_args()
    config, kind = load_config(args.config), KINDS[args.said]
    parts, facts = range(config["train"]["parts"]), Path("results") / f"silent{'-small' * args.small}.json"

    def do(name, *more):
        in_own_process(stage, config, name, args.small, kind, *more)

    def stopped(name):
        if json.loads(facts.read_text())[f"{name}, {kind}"]["goes on"]:
            return False
        print(f"stopped at {name}: too little gain")
        return True

    do("prepare")
    do("train_silent")
    do("store_pool")
    do("exam_a")
    if kind == "gaps" and stopped("exam A"):
        return
    for part in parts:
        do("exam_b", part)
    do("judge_exam_b")
    if kind == "said" or stopped("exam B"):
        return
    do("store_all")
    for part in parts:
        do("search", part)
    for part in parts:
        do("rerank", part)
    do("judge")


if __name__ == "__main__":
    main()
