"""PLAN-15.md: a small network, the reader, that lets a search look at every stored document with attention.

uv run python scripts/reader.py --small     a few steps, and the check that an untrained reader gives today's results
uv run python scripts/reader.py             all three stages, stopping where a rule says so (about 8.5 hours)

It needs the results of train.py, reranker.py and more.py. Finished parts are kept, so a stopped run can continue.
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from more import TODAY, MoreExperiment
from run import DEVICE

from mcr.config import load_config
from mcr.data import gold_numbers
from mcr.embed import load_index
from mcr.fast import Vectors
from mcr.metrics import guessed_recall
from mcr.models import WordEmbedder
from mcr.process import in_own_process
from mcr.reader import JointTrainer, Reader, ReaderTrainer, pad, read_documents
from mcr.runs import load_scores
from mcr.train import contrastive_loss, draw, mixed_order, or_and_not_searches, order_of_queries
from mcr.words import search_words

EXAMPLES = ("own", "extra")  # QUEST's own training searches only, or the extra ones too


class ReaderExperiment(MoreExperiment):
    rule_names = (
        "1. the reader finds more on AND",
        "2. so does the whole search",
        "3. no type of search surely loses",
    )

    def __init__(self, config, small=False):
        super().__init__(config, small)
        self.how = config["train_reranker"]
        self.r = config["reader"]
        self.more = self.more | {key: self.r[key] for key in ("gain", "gain_reranked")}
        self.tag = "V-small" if small else "V"
        self.facts_path = Path("results") / f"reader{'-small' if small else ''}.json"
        self.share = self.r["small"]["share"] if small else self.r["share"]
        number = {title: i for i, title in enumerate(self.documents.titles)}
        self.numbers = lambda q: {doc for doc in gold_numbers(q.gold, number) if doc >= 0}

    # Stage 1: the reader alone, on today's stored vectors

    def training_searches(self, part):
        """QUEST's own for this part, then one condition, AND, OR and NOT made from the extra ones."""
        singles, ands = self.extra_searches()
        ors, nots = or_and_not_searches(singles, self.more["least"], self.more["most"])
        rng, kinds = np.random.default_rng([self.config["seed"], 15]), [self.split(part)[0]]
        for kind, most in ((singles, self.r["steps"] * 2), (ands, None), (ors, None), (nots, None)):
            most = min(len(kind), most or self.r["joined"])
            kinds.append([kind[i] for i in sorted(rng.permutation(len(kind))[:most])])
        kinds = [[q for q in kind if self.numbers(q)] for kind in kinds]
        return [kind[: self.r["small"]["searches"]] for kind in kinds] if self.small else kinds

    def examples(self, part):
        """The word vectors of every training search, and what today's search finds for it."""
        path = self.path(f"{self.tag}-examples-{part}")
        if path.exists():
            return
        start, queries = time.time(), [q for kind in self.training_searches(part) for q in kind]
        model, folder = self._searcher(part)
        words = WordEmbedder(**model, device=DEVICE).queries([q.text for q in queries])
        vectors, doc_of_vector = load_index(folder)
        if self.small:
            end = int(np.searchsorted(doc_of_vector, self.r["small"]["documents"]))
            vectors, doc_of_vector = vectors[:end], doc_of_vector[:end]
        found = []
        for i in range(0, len(words), 2000):  # more at a time would not fit
            some = words[i : i + 2000]
            found.append(search_words(some, vectors, doc_of_vector, self.r["found"], 4000, DEVICE)[0].cpu())
            print(f"part {part}: searched {i + len(some)} of {len(words)} training searches", flush=True)
        np.savez(
            path,
            words=np.concatenate(words).astype(np.float32),
            count=[len(w) for w in words],
            found=torch.cat(found).numpy().astype(np.int32),
        )
        self.log(f"{self.tag}-examples-{part}", seconds=time.time() - start)

    def _examples(self, part):
        saved = np.load(self.path(f"{self.tag}-examples-{part}"))
        return np.split(saved["words"], np.cumsum(saved["count"])[:-1]), saved["found"]

    def _sample(self, which):
        """A random share of all documents, another one for each use."""
        rng = np.random.default_rng([self.config["seed"], 15, which])
        return np.flatnonzero(rng.random(len(self.documents)) < 1 / self.share)

    def _aside(self, part):
        return self.split(part)[1][: self.r["small"]["aside"] if self.small else None]

    def _guess(self, readers, words, vectors, places, queries):
        """Recall@100 in all documents for the queries kept aside, guessed from the ones that are read."""
        results = read_documents(readers, words, vectors, places, 1000, DEVICE)
        return {
            name: [
                guessed_recall(self.gold[q.id], docs, 100, self.share)
                for q, docs in zip(queries, ids.tolist())
            ]
            for name, (ids, _) in results.items()
        }

    def _batches(self, order, first, gold, found, vectors, draws):
        """The examples of each step from step `first` on. The next one is read while the last one is used."""

        def make(step):
            rng, rows = np.random.default_rng([self.config["seed"], draws, step]), order[step]
            drawn = [draw(gold[i], found[i].tolist(), self.r["correct"], self.r["wrong"], rng) for i in rows]
            docs = sorted({doc for pair in drawn for some in pair for doc in some})
            correct = torch.tensor([[doc in gold[i] for doc in docs] for i in rows])
            return rows, correct, vectors.read(docs)

        with ThreadPoolExecutor(1) as ahead:
            waiting = [ahead.submit(make, step) for step in range(first, min(first + 2, len(order)))]
            for step in range(first, len(order)):
                yield step, waiting.pop(0).result()
                if step + 2 < len(order):
                    waiting.append(ahead.submit(make, step + 2))

    def _best_scale(self, words, gold, found, vectors, kinds):
        """How much today's score should count at the start: what fits the extra searches with one condition best."""
        first = len(kinds[0])
        order = np.arange(first, first + min(320, len(kinds[1])) // 8 * 8).reshape(-1, 8).tolist()
        reader, losses = Reader(1, self.r["size"], self.r["heads"]).to(DEVICE).eval(), []
        for _, (rows, correct, docs) in self._batches(order, 0, gold, found, vectors, 99):
            with torch.inference_mode():
                today = reader(*pad([words[i] for i in rows], DEVICE), *pad(docs, DEVICE))[1]
            losses.append(
                [contrastive_loss(today * s, correct.to(DEVICE), 1).item() for s in self.r["scales"]]
            )
        losses = np.mean(losses, axis=0)
        print(
            "loss at each starting size:", dict(zip(self.r["scales"], losses.round(3).tolist())), flush=True
        )
        return self.r["scales"][int(np.argmin(losses))]

    def _reader_path(self, part, examples, looks, check):
        return self.models / f"{self.tag}-part-{part}-{examples}-{looks}-check-{check}.pt"

    def train_readers(self, part, examples):
        """One look and three, side by side on the same examples."""
        key, steps = f"part {part}, {examples}", self.r["small"]["steps"] if self.small else self.r["steps"]
        checks = self.r["checks"]
        done = self.facts().get("stage 1", {}).get(key, {})
        if str(checks) in done:
            return
        kinds, (words, found) = self.training_searches(part), self._examples(part)
        gold = [self.numbers(q) for kind in kinds for q in kind]
        assert len(gold) == len(words) == len(found)
        model, folder = self._searcher(part)
        vectors, seed = Vectors.of_index(folder), self.config["seed"]
        scale = done.get("scale") or self._best_scale(words, gold, found, vectors, kinds)
        if examples == "own":
            order = order_of_queries(len(kinds[0]), self.r["per_step"], steps, seed)
        else:
            order = mixed_order([len(kind) for kind in kinds], self.r["per_kind"], steps, seed)
        torch.manual_seed(seed)
        how = {key: self.r[key] for key in ("size", "heads", "dropout")} | {"scale": scale}
        readers = {str(looks): Reader(looks, **how).to(DEVICE) for looks in self.r["looks"]}
        trainer, state = (
            ReaderTrainer(readers, self.r["rate"], steps),
            self.models / f"{self.tag}-{part}-{examples}.pt",
        )
        first = trainer.load_state(state)["done"] if state.exists() else 0
        aside = self._aside(part)
        aside_words = WordEmbedder(**model, device=DEVICE).queries([q.text for q in aside])
        places = np.union1d(self._sample(1), sorted(set().union(*(self.numbers(q) for q in aside))))
        start, losses = time.time(), []
        for step, (rows, correct, docs) in self._batches(order, first, gold, found, vectors, part):
            some = pad([words[i] for i in rows], DEVICE)
            losses.append(list(trainer.step(*some, *pad(docs, DEVICE), correct.to(DEVICE)).values()))
            if (step + 1) % 100 == 0:
                now = np.mean(losses[-100:], axis=0).round(3).tolist()
                print(f"{key}, step {step + 1}: loss {now}, {time.time() - start:.0f} s", flush=True)
            if (step + 1) % (steps // checks) == 0:
                check = (step + 1) // (steps // checks)
                self.log(f"{self.tag}-train-{part}-{examples}", seconds=time.time() - start)
                start = time.time()
                guess = self._guess(
                    {name: reader.eval() for name, reader in readers.items()},
                    aside_words,
                    vectors,
                    places,
                    aside,
                )
                trainer.readers.train()
                for looks in readers:
                    trainer.readers[looks].save(self._reader_path(part, examples, looks, check))
                guess = {name: float(np.mean(values)) for name, values in guess.items()}
                late = np.mean(losses[-(steps // checks) // 2 :], axis=0).tolist()
                done |= {"scale": scale, str(check): guess | {"loss": late}}
                self.facts(**{"stage 1": self.facts().get("stage 1", {}) | {key: done}})
                trainer.save_state(state, done=step + 1)
                self.log(f"{self.tag}-check-{part}-{examples}", seconds=time.time() - start)
                print(
                    f"{key}, check {check}: { ({k: round(100 * v, 1) for k, v in guess.items()}) }",
                    flush=True,
                )
                start = time.time()
        state.unlink(missing_ok=True)

    def choose(self):
        """The best version for each part. The first one wins ties, so fewer looks and fewer examples."""
        known, chosen, gains = self.facts()["stage 1"], [], []
        for part in range(self.settings["parts"]):
            options = {
                (examples, str(looks), check): known[f"part {part}, {examples}"][str(check)][str(looks)]
                for looks in self.r["looks"]
                for examples in EXAMPLES
                for check in range(1, self.r["checks"] + 1)
            }
            best = max(options, key=options.get)
            chosen.append({"examples": best[0], "looks": best[1], "check": best[2]})
            gains.append(options[best] - known[f"part {part}, {best[0]}"][str(best[2])]["today"])
        gain = float(np.average(gains, weights=[len(self._aside(p)) for p in range(self.settings["parts"])]))
        goes_on = self.small or gain > 0
        self.facts(**{"end of stage 1": {"chosen": chosen, "gain": gain, "gains": gains, "goes on": goes_on}})
        print(f"end of stage 1: {chosen}, gain {100 * gain:+.1f}, goes on: {goes_on}", flush=True)

    def _chosen(self, part):
        own = self.facts()["end of stage 1"]["chosen"][part]
        return own["examples"], self._reader_path(part, own["examples"], own["looks"], own["check"])

    # Stage 2: the stored vectors are trained for the reader

    def reader_mistakes(self, part):
        """What the chosen reader finds for QUEST's own training searches in a random share of all documents."""
        path = self.path(f"{self.tag}-mistakes-{part}")
        if path.exists():
            return
        start, own = time.time(), len(self.training_searches(part)[0])
        words, reader = self._examples(part)[0][:own], Reader.load(self._chosen(part)[1], DEVICE)
        vectors = Vectors.of_index(self._searcher(part)[1])
        depth = self.r["found"] // self.share or 5
        found = read_documents({"new": reader}, words, vectors, self._sample(3), depth, DEVICE)["new"][0]
        np.savez(path, found=found.cpu().numpy().astype(np.int32))
        self.log(f"{self.tag}-mistakes-{part}", seconds=time.time() - start)

    def _joint(self, part):
        return self.models / f"{self.tag}-joint-{part}", self.models / f"{self.tag}-joint-{part}.pt"

    def train_together(self, part):
        folder, reader_path = self._joint(part)
        if folder.exists() and reader_path.exists():
            return
        s, limits, seed = self.r["joint"], self.config["indexes"]["words"], self.config["seed"]
        steps = self.r["small"]["joint_steps"] if self.small else s["steps"]
        kinds, found = self.training_searches(part), self._examples(part)[1]
        mistakes = np.load(self.path(f"{self.tag}-mistakes-{part}"))["found"]
        examples, chosen = self._chosen(part)
        if examples == "own":
            order = order_of_queries(len(kinds[0]), self.r["per_step"], steps, seed + 1)
        else:
            order = mixed_order([len(kind) for kind in kinds], self.r["per_kind"], steps, seed + 1)
        queries = [q for kind in kinds for q in kind]
        reader = Reader.load(chosen, DEVICE)
        trainer = JointTrainer(
            reader,
            s["reader_rate"],
            steps,
            **self._searcher(part)[0],
            device=DEVICE,
            max_tokens=limits["max_tokens"],
            rate=s["rate"],
            token_budget=self.settings["token_budget"],
        )
        state, done, losses = self.models / f"{self.tag}-joint-{part}-state.pt", 0, []
        if state.exists():
            saved = trainer.load_state(state)
            done, losses = saved["done"], saved["losses"]
        start = time.time()
        for step in range(done, steps):
            rng, docs = np.random.default_rng([seed, 200 + part, step]), set()
            for i in order[step]:
                gold = self.numbers(queries[i])
                more = s["wrong_by_reader"] if i < len(mistakes) else 0
                right, wrong = draw(
                    gold, found[i].tolist(), s["correct"], s["wrong"] + s["wrong_by_reader"] - more, rng
                )
                docs |= {*right, *wrong}
                if more:
                    docs |= {*draw(gold, mistakes[i].tolist(), 0, more, rng)[1]}
            docs, some = sorted(docs), [queries[i] for i in order[step]]
            correct = torch.tensor([[doc in self.numbers(q) for doc in docs] for q in some], device=DEVICE)
            losses.append(trainer.step([q.text for q in some], [self.text(doc) for doc in docs], correct))
            if (step + 1) % 25 == 0 or step + 1 == steps:
                print(f"joint {part}, step {step + 1}: loss {np.mean(losses[-25:]):.3f}", flush=True)
            if (step + 1) % s["save_every"] == 0 and step + 1 < steps:
                trainer.save_state(state, done=step + 1, losses=losses)
                self.log(f"{self.tag}-joint-{part}", seconds=time.time() - start)
                start = time.time()
        trainer.model.save_pretrained(str(folder))
        reader.save(reader_path)
        state.unlink(missing_ok=True)
        self.log(f"{self.tag}-joint-{part}", seconds=time.time() - start)
        self.facts(
            **{
                f"loss of joint training {part}": np.array(losses)
                .reshape(-1, min(25, steps))
                .mean(1)
                .tolist()
            }
        )

    def _places_together(self, queries):
        """Another random share of all documents, and the correct ones."""
        return np.union1d(self._sample(2), sorted(set().union(*(self.numbers(q) for q in queries))))

    def _save_guess(self, name, part, found):
        found = {key: float(np.mean(values)) for key, values in found.items()}
        known = self.facts().get(name, {})
        self.facts(**{name: known | {f"part {part}": known.get(f"part {part}", {}) | found}})
        print(f"part {part}, {name}: { ({k: round(100 * v, 1) for k, v in found.items()}) }", flush=True)

    def check_before(self, part):
        """Today's search and the reader of stage 1, in another random share of all documents.

        This has its own process: together with check_together it needs more than 4.5 GB of memory.
        """
        if "today" in self.facts().get("stage 2", {}).get(f"part {part}", {}):
            return
        start, queries, (model, stored) = time.time(), self._aside(part), self._searcher(part)
        found = self._guess(
            {"stage 1": Reader.load(self._chosen(part)[1], DEVICE)},
            WordEmbedder(**model, device=DEVICE).queries([q.text for q in queries]),
            Vectors.of_index(stored),
            self._places_together(queries),
            queries,
        )
        self.log(f"{self.tag}-check-before-{part}", seconds=time.time() - start)
        self._save_guess("stage 2", part, found)

    def check_together(self, part):
        """The reader of stage 2 with its own stored vectors, in the same documents as check_before."""
        if "stage 2" in self.facts().get("stage 2", {}).get(f"part {part}", {}):
            return
        start, queries, (folder, reader_path) = time.time(), self._aside(part), self._joint(part)
        places, texts = self._places_together(queries), [q.text for q in queries]
        embedder = WordEmbedder(str(folder), device=DEVICE)
        with TemporaryDirectory(dir=self.index_folder("words").parent) as pool:
            self.embed_words(embedder, pool, {"name": str(folder)}, self.limits, places.tolist())
            inside = Vectors.of_index(pool)
            results = read_documents(
                {"stage 2": Reader.load(reader_path, DEVICE)},
                embedder.queries(texts),
                inside,
                range(len(places)),
                1000,
                DEVICE,
            )
        after = {
            name: [
                guessed_recall(self.gold[q.id], places[row].tolist(), 100, self.share)
                for q, row in zip(queries, ids.cpu().numpy())
            ]
            for name, (ids, _) in results.items()
        }
        self.log(f"{self.tag}-check-joint-{part}", seconds=time.time() - start)
        self._save_guess(
            "stage 2", part, {"stage 2": after["stage 2"], "stage 2, without the reader": after["today"]}
        )

    def early_check(self):
        known, parts = self.facts()["stage 2"], range(self.settings["parts"])
        gains = [known[f"part {part}"]["stage 2"] - known[f"part {part}"]["today"] for part in parts]
        gain = float(np.average(gains, weights=[len(self._aside(part)) for part in parts]))
        goes_on = self.small or gain >= self.r["goes_on"]
        self.facts(**{"end of stage 2": {"gain": gain, "gains": gains, "goes on": goes_on}})
        print(f"end of stage 2: gain {100 * gain:+.1f}, goes on: {goes_on}", flush=True)

    # Stage 3: the real test

    def store_all(self, part):
        """Store all documents with the new model, in its own process to keep memory use low."""
        if self.small or self.path(f"{self.tag}-part-{part}").exists():
            return
        model, start = {"name": str(self._joint(part)[0])}, time.time()
        embedder, folder = WordEmbedder(**model, device=DEVICE), self.index_folder(f"reader-{part}")
        self.embed_words(embedder, folder, model, self.limits, range(len(self.documents)))
        self.log(f"index-reader-{part}", seconds=time.time() - start, redone=embedder.redone)

    def read_all(self, part):
        """Let the reader read all documents, as the new model stored them, for this part's queries.

        The small run reads today's vectors with an untrained reader, which must give today's results.
        """
        run, plain = f"{self.tag}-part-{part}", f"{self.tag}-plain-{part}"
        if self.path(run).exists():
            return
        queries, today = self.split(part)[2], load_scores(self.path(TODAY))
        if self.small:
            model, folder = self._searcher(part)
            reader = Reader(3, self.r["size"], self.r["heads"]).to(DEVICE).eval()
            some = queries[: self.r["small"]["read"]] if part == 0 else []
        else:
            (path, reader_path), folder, some = (
                self._joint(part),
                self.index_folder(f"reader-{part}"),
                queries,
            )
            model, reader = {"name": str(path)}, Reader.load(reader_path, DEVICE)
        embedder = WordEmbedder(**model, device=DEVICE)
        start, saved = time.time(), {q.id: (list(today[q.id]), list(today[q.id].values())) for q in queries}
        results = {"new": dict(saved), "today": dict(saved)}
        if some:
            words, vectors = embedder.queries([q.text for q in some]), Vectors.of_index(folder)
            found = read_documents(
                {"new": reader}, words, vectors, range(len(self.documents)), self.depth, DEVICE
            )
            for name, (ids, scores) in found.items():
                results[name] |= {q.id: (d, s) for q, d, s in zip(some, ids.tolist(), scores.tolist())}
        self.log(f"{self.tag}-read-{part}", seconds=time.time() - start)
        self.save(plain, results["today"])
        self.save(run, results["new"])


def stage(config, name, small, *args):
    getattr(ReaderExperiment(config, small), name)(*args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/reader.yaml")
    parser.add_argument("--small", action="store_true")
    parser.add_argument("--without-reranker", action="store_true", help="stop once the reader has read all")
    args = parser.parse_args()
    config = load_config(args.config)
    parts, facts = range(config["train"]["parts"]), Path("results") / f"reader{'-small' * args.small}.json"

    def do(name, *more):
        in_own_process(stage, config, name, args.small, *more)

    def stopped(name):
        if json.loads(facts.read_text())[name]["goes on"]:
            return False
        print(f"stopped at the {name}: too little gain on the searches kept aside")
        return True

    for part in parts:
        do("examples", part)
        for examples in EXAMPLES:
            do("train_readers", part, examples)
    do("choose")
    if stopped("end of stage 1"):
        return
    for part in parts:
        do("reader_mistakes", part)
        do("train_together", part)
        do("check_before", part)
        do("check_together", part)
    do("early_check")
    if stopped("end of stage 2"):
        return
    for part in parts:
        do("store_all", part)
        do("read_all", part)
    if args.without_reranker:
        return
    for part in parts:
        do("rerank", part)
    do("judge")


if __name__ == "__main__":
    main()
