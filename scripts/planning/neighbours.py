"""Do similar documents reveal what a document leaves unsaid? (PLAN-16.md)

uv run python scripts/planning/neighbours.py      (about 2 minutes, needs the GPU for a few seconds)

For each condition of an AND search, this takes documents among the first 1,000 results that don't say it: the correct
ones, which meet it anyway, and as many wrong ones. Then it counts how many of a document's 30 most similar documents
do say it. If that tells the two groups apart, a writer could simply copy from the neighbours. No training.
"""

import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from unsaid import full_text, said, telling

from mcr.data import Documents, gold_numbers, load_queries
from mcr.metrics import bootstrap_ci
from mcr.runs import load_run

OUT, SEED, NEAR, DEVICE = Path("results/plan16-neighbours.json"), 0, 30, "cuda"


def main():
    start, rng, documents = time.time(), np.random.default_rng(SEED), Documents("data/quest/documents.jsonl")
    number = {title: i for i, title in enumerate(documents.titles)}
    first, words = load_run("runs/full/J-trained.npz"), {}

    def of(doc):
        if doc not in words:
            words[doc] = said(full_text(documents, doc))
        return words[doc]

    tasks = []  # search, telling words, correct documents, wrong documents
    queries = [q for q in load_queries("data/quest", "dev") if q.gold and q.type.startswith("AND")]
    for at in rng.permutation(len(queries))[:250]:
        q = queries[at]
        gold, found = gold_numbers(q.gold, number), first[q.id]
        for need in map(telling, q.conditions):
            correct = [d for d in found if d in gold and not need <= of(d)]
            wrong = [int(d) for d in rng.permutation([d for d in found[:300] if d not in gold])[:30]]
            wrong = [d for d in wrong if not need <= of(d)][: max(5, len(correct))]
            if need and correct and wrong:
                tasks.append((q.id, need, correct, wrong))
    asked = np.array(sorted({d for _, _, a, b in tasks for d in (*a, *b)}))
    print(f"{len(tasks)} conditions, {len(asked)} documents, {time.time() - start:.0f} s", flush=True)
    vectors = torch.from_numpy(np.load("indexes/full/whole/vectors.npy")).to(DEVICE)
    near = [
        (vectors[torch.from_numpy(some).to(DEVICE)].float() @ vectors.float().T)
        .topk(NEAR + 1)
        .indices.cpu()
        .numpy()
        for some in np.array_split(asked, len(asked) // 200 + 1)
    ]
    near = {
        doc: [int(d) for d in row if d != doc][:NEAR]
        for doc, row in zip(asked.tolist(), np.concatenate(near))
    }
    rows = defaultdict(list)
    for query, need, correct, wrong in tasks:
        share = {d: np.mean([need <= of(n) for n in near[d]]) for d in (*correct, *wrong)}
        a, b = np.array([share[d] for d in correct])[:, None], np.array([share[d] for d in wrong])[None]
        order = {d: i for i, d in enumerate(first[query])}
        c, e = np.array([order[d] for d in correct])[:, None], np.array([order[d] for d in wrong])[None]
        rows["a correct document beats a wrong one: neighbours"].append(((a > b) + (a == b) / 2).mean())
        rows["a correct document beats a wrong one: today's order"].append((c < e).mean())
        for least in (0.1, 0.3, 0.5):
            rows[f"{least:.0%} of the neighbours say it: correct documents"].append((a >= least).mean())
            rows[f"{least:.0%} of the neighbours say it: wrong documents"].append((b >= least).mean())
    out = {"conditions": len(tasks), "documents": len(asked)}
    for name, values in rows.items():
        out[name] = [round(100 * float(x), 1) for x in bootstrap_ci([float(v) for v in values], SEED)]
        print(f"{name:60s}", out[name])
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(f"{time.time() - start:.0f} seconds")


if __name__ == "__main__":
    main()
