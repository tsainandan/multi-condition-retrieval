"""Do documents say what they are searched for? (PLAN-16.md)

uv run python scripts/planning/unsaid.py --count     (about 2 minutes, no GPU)
uv run python scripts/planning/unsaid.py --lenient   (the same with a word check that knows more endings)
uv run python scripts/planning/unsaid.py --learn     (about 10 minutes, needs the GPU)

--count sorts the correct documents by whether their text says each condition, and shows how many of them our best
search finds. A condition is said if all its telling words are in the text: "Flora of Kenya" needs "Kenya".

--learn asks whether the collection can teach what documents leave unsaid. For one condition, it takes documents that
do say it, hides the telling words, and tunes the condition's search vectors to find those documents anyway. Then it
looks whether the tuned vectors are better at spotting correct documents that never said it. No correct answers are
used for the tuning.
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "scripts")

from reader import ReaderExperiment
from run import DEVICE

from mcr.config import load_config
from mcr.data import Documents, gold_numbers, load_queries
from mcr.fast import Vectors
from mcr.metrics import paired_diff_ci
from mcr.models import WordEmbedder
from mcr.process import in_own_process
from mcr.reader import pad
from mcr.runs import load_run
from mcr.silent import root

OUT, SEED = Path("results/plan16-unsaid.json"), 0
COMMON = {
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
}
# Documents that say a condition, documents judged for a search, steps of tuning, and pairs in each part.
SAY, LIST, STEPS, PAIRS = 200, 1000, 150, 100
LOOKED_AT = 60_000  # random documents, to find some that say a condition


def stem(word):
    return re.sub(r"(ies|es|s|ian|an|n|ese|ish)$", "", word) if len(word) > 4 else word


def telling(condition):
    return frozenset(stem(w) for w in re.findall(r"[a-z0-9]+", condition.lower()) if w not in COMMON)


def said(text):
    return {stem(w) for w in re.findall(r"[a-z0-9]+", text.lower())}


def save(**facts):
    known = json.loads(OUT.read_text()) if OUT.exists() else {}
    OUT.write_text(json.dumps(known | facts, indent=1) + "\n")


def full_text(documents, doc):
    return f"{documents.titles[doc]}\n{documents.text(doc)}"


def count(save_as="count"):
    from transformers import AutoTokenizer

    config = load_config("configs/reader.yaml")
    documents = Documents("data/quest/documents.jsonl")
    number = {title: i for i, title in enumerate(documents.titles)}
    tokenizer = AutoTokenizer.from_pretrained("runs/full/models/V-joint-0")
    limit, cache = config["indexes"]["words"]["max_tokens"], {}
    best, found = load_run("runs/full/M-reranked.npz"), load_run("runs/full/J-trained.npz")

    def words_of(doc):
        if doc not in cache:
            text = full_text(documents, doc)
            places = tokenizer(text, truncation=True, max_length=limit, return_offsets_mapping=True)
            read = text[: max(end for _, end in places["offset_mapping"])]
            cache[doc] = said(read), said(text)
        return cache[doc]

    names = [
        "says all, in the part that is read",
        "says all, some only after the cut",
        "one unsaid",
        "two or more unsaid",
    ]
    groups = defaultdict(lambda: defaultdict(list))
    for q in load_queries("data/quest", "dev"):
        own = [telling(c) for c in (q.conditions[:-1] if q.type == "NOT" else q.conditions)]
        docs, first, first_1000 = gold_numbers(q.gold, number), set(list(best[q.id])[:100]), set(found[q.id])
        for doc in (d for d in docs if d >= 0):
            read, whole = words_of(doc)
            missing = [sum(not need <= text for need in own) for text in (read, whole)]
            if q.type == "OR":  # one of them is enough
                missing = [0 if m < len(own) else 1 for m in missing]
            name = (
                names[0] if not missing[0] else names[1] if not missing[1] else names[min(missing[1], 2) + 1]
            )
            for type in {q.type, q.type.split("-")[0], "ALL"}:
                groups[type][name].append((doc in first, doc in first_1000))
    out = {}
    for type, own in groups.items():
        total = sum(len(rows) for rows in own.values())
        out[type] = {
            name: {
                "documents": len(own[name]),
                "share": round(100 * len(own[name]) / total, 1),
                "in the first 100": round(100 * float(np.mean([a for a, _ in own[name]])), 1),
                "in LateOn's first 1,000": round(100 * float(np.mean([b for _, b in own[name]])), 1),
            }
            for name in names
            if own[name]
        }
        print(type, total)
        for name, row in out[type].items():
            print(f"   {name:36s}", *row.values(), sep="  ")
    save(**{save_as: out})


def learn(part):
    """Tune the search vectors of single conditions on documents whose telling words are hidden."""
    e = ReaderExperiment(load_config("configs/reader.yaml"), False)
    rng, model = np.random.default_rng([SEED, part]), e._searcher(part)
    number = {title: i for i, title in enumerate(e.documents.titles)}
    first, pairs = load_run(e.path("J-trained")), []

    def text(doc):
        return full_text(e.documents, doc)

    for q in e.split(part)[2]:  # correct documents in the list that never say one of the conditions
        if q.type.startswith("AND"):
            gold = gold_numbers(q.gold, number)
            words = {doc: said(text(doc)) for doc in first[q.id] if doc in gold}
            for condition in q.conditions:
                unsaid = [doc for doc, own in words.items() if not telling(condition) <= own]
                if unsaid and telling(condition) and not re.search(r"\d{4}", condition):
                    pairs.append((condition, q, unsaid))
    needs, by_word = {condition: telling(condition) for condition, _, _ in pairs}, defaultdict(list)
    for condition, need in needs.items():
        by_word[min(need, key=lambda w: (-len(w), w))].append(condition)
    saying = defaultdict(list)
    for doc in rng.permutation(len(e.documents))[:LOOKED_AT]:
        words = said(text(int(doc)))
        for word in words & by_word.keys():
            for condition in by_word[word]:
                if needs[condition] <= words and len(saying[condition]) < SAY:
                    saying[condition].append(int(doc))
    able = [pair for pair in pairs if len(saying[pair[0]]) >= 40]
    chosen = [able[i] for i in sorted(rng.permutation(len(able))[:PAIRS])]
    chosen.sort(key=lambda pair: pair[0])
    save(unsaid_cases={"all": len(pairs), f"said by at least 40 of {LOOKED_AT} documents": len(able)})
    print(f"part {part}: {len(chosen)} of {len(able)} usable pairs, {len(pairs)} in all", flush=True)
    embedder, vectors = WordEmbedder(**model[0], device=DEVICE), Vectors.of_index(model[1])
    limits, rows, ready = e.config["indexes"]["words"], [], None

    def score(search, stored, real):
        """Each search vector looks for its best match in every document."""
        match = torch.nn.functional.normalize(search, dim=-1) @ stored.float().transpose(1, 2)
        return match.masked_fill(~real[:, None], -9).amax(-1).mean(-1)

    def hide(doc, need):
        return re.sub(r"\w+", lambda w: "" if stem(w.group().lower()) in need else w.group(), text(doc))

    def tune(start, right, stored, wrong):
        """Move the search vectors towards documents with hidden words, and away from `wrong`."""
        search = start.clone().requires_grad_()
        size = torch.tensor([20.0, -10.0], device=DEVICE, requires_grad=True)
        adjust = torch.optim.Adam([{"params": [search], "lr": 0.01}, {"params": [size], "lr": 0.1}])
        goal = torch.tensor([1.0] * 24 + [0.0] * 24, device=DEVICE)
        for _ in range(STEPS):
            a = torch.from_numpy(rng.integers(len(right[0]), size=24)).to(DEVICE)
            b = torch.from_numpy(rng.choice(wrong, 24)).to(DEVICE)
            found = torch.cat(
                [score(search, right[0][a], right[1][a]), score(search, stored[0][b], stored[1][b])]
            )
            loss = torch.nn.functional.binary_cross_entropy_with_logits(found * size[0] + size[1], goal)
            adjust.zero_grad()
            loss.backward()
            adjust.step()
        return search.detach()

    def wins(scores, correct, other):
        """How often a correct document that never says it beats a wrong one that doesn't either."""
        a, b = scores[correct][:, None], scores[other][None]
        return float(((a > b) + (a == b) / 2).mean())

    def even(x):
        return (x - x.mean()) / x.std()

    for condition, q, unsaid in chosen:
        need = needs[condition]
        if ready != condition:
            hidden = [hide(doc, need) for doc in saying[condition]]
            right = pad(embedder.documents(hidden, limits["max_tokens"], limits["texts_per_batch"]), DEVICE)
            start, ready = torch.from_numpy(embedder.queries([condition])[0]).to(DEVICE), condition
        gold, docs = gold_numbers(q.gold, number), np.array(list(first[q.id])[:LIST])
        stored, half = pad(vectors.read(docs), DEVICE), rng.permutation(len(docs)) % 2
        before, after = np.zeros(len(docs)), np.zeros(len(docs))
        for side in (0, 1):  # the list's other half stands for "wrong", whatever its documents are
            search = tune(start, right, stored, np.flatnonzero(half == side))
            with torch.no_grad():
                for some in np.array_split(np.flatnonzero(half != side), 5):
                    at = torch.from_numpy(some).to(DEVICE)
                    before[some] = score(start, stored[0][at], stored[1][at]).cpu()
                    after[some] = score(search, stored[0][at], stored[1][at]).cpu()
        correct = np.isin(docs, unsaid)
        other = ~np.isin(docs, list(gold)) & np.array([not need <= said(text(int(doc))) for doc in docs])
        whole = -np.log(np.arange(1, len(docs) + 1))  # today's order, as a score
        scores = {
            "whole search": whole,
            "condition": before,
            "condition, tuned": after,
            "whole + condition": even(whole) + even(before),
            "whole + tuned": even(whole) + even(after),
        }
        rows.append({name: wins(own, correct, other) for name, own in scores.items()} | {"query": q.id})
        Path(f"runs/full/unsaid-{part}.json").write_text(json.dumps(rows))
        if len(rows) % 20 == 0:
            print(f"part {part}: {len(rows)} pairs done", flush=True)


def report():
    rows = json.loads(Path("runs/full/unsaid-0.json").read_text())
    names = [name for name in rows[0] if name != "query"]
    values = {name: [r[name] for r in rows] for name in names}
    gains = {}
    for a, b in (
        ("condition, tuned", "condition"),
        ("whole + tuned", "whole + condition"),
        ("whole + tuned", "whole search"),
    ):
        gains[f"{a} minus {b}"] = [
            round(100 * float(x), 1) for x in paired_diff_ci(values[a], values[b], SEED)
        ]
    out = {
        "pairs of a condition and a search, part 0": len(rows),
        "a correct document beats a wrong one, neither says the condition": {
            name: round(100 * float(np.mean(own)), 1) for name, own in values.items()
        },
        "gain of tuning": gains,
    }
    print(json.dumps(out, indent=1))
    save(learn=out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", action="store_true")
    parser.add_argument("--lenient", action="store_true", help="count again, so that Kenyan counts as Kenya")
    parser.add_argument("--learn", action="store_true")
    args = parser.parse_args()
    if args.count:
        count()
    if args.learn:
        in_own_process(learn, 0)  # the other parts were left out, because this one showed no clear gain
        report()
    if args.lenient:  # last, because it changes the word check for everything after it
        global stem
        stem = root
        count("count, more endings")


if __name__ == "__main__":
    main()
