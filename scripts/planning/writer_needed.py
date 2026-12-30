"""If something wrote down what documents leave unsaid, how good would it have to be? (PLAN-16.md)

uv run python scripts/planning/writer_needed.py      (about 4 minutes, needs the GPU, after cause.py)

cause.py only wrote into correct documents. Here the wrong ones get their share, and harshly: every wrong document in
the first 1,000 is treated as if it met all conditions but one, so all of those are written into it. Then the writer
makes mistakes. It leaves out a true condition with one probability, and writes the false last one into a wrong
document with another.

The conditions are stored apart: a condition is embedded by itself, and its vectors are added to those that a document
already has. So the document's own vectors don't change, and nothing has to be embedded again.
"""

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "scripts")
sys.path.insert(0, "scripts/planning")

from reader import ReaderExperiment
from run import DEVICE
from unsaid import full_text, said, telling

from mcr.config import load_config
from mcr.fast import Vectors
from mcr.metrics import bootstrap_ci
from mcr.models import WordEmbedder
from mcr.process import in_own_process
from mcr.reader import pad
from mcr.runs import load_run

OUT, SEED, TOP = Path("results/plan16-writer-needed.json"), 0, 100
WRITES, FALSE = (1.0, 0.75, 0.5, 0.25), (0.0, 0.01, 0.03, 0.1, 0.3)


def add(best, written, extra):
    """best: documents x search words; written: documents x conditions; extra: conditions x search words."""
    more = torch.where(written[..., None], extra[None], -9.0).amax(1)
    return torch.maximum(best, more).sum(1)


def recall(scores, correct, total):
    first = scores.argsort(descending=True, stable=True)[:TOP]
    return float(correct[first].sum()) / total


def measure(part):
    e = ReaderExperiment(load_config("configs/reader.yaml"), False)
    rng, (model, folder) = np.random.default_rng([SEED, part]), e._searcher(part)
    embedder, vectors, limits = (
        WordEmbedder(**model, device=DEVICE),
        Vectors.of_index(folder),
        e.config["indexes"]["words"],
    )
    first = load_run(e.path("J-trained"))
    queries = [q for q in e.split(part)[2] if q.type.startswith(("AND", "ONE"))]
    every = sorted({c for q in queries for c in q.conditions})
    alone = embedder.documents([f"{c}." for c in every], limits["max_tokens"], limits["texts_per_batch"])
    alone = dict(zip(every, alone))
    rows = []
    for q, words in zip(queries, embedder.queries([q.text for q in queries])):
        gold = set(e.numbers(q))
        docs = np.array(list(dict.fromkeys([*first[q.id], *sorted(gold)])))
        search = torch.from_numpy(words).to(DEVICE).float()
        best = []
        for some in np.array_split(docs, 5):
            stored, real = pad(vectors.read(some), DEVICE)
            best.append((search @ stored.float().transpose(1, 2)).masked_fill(~real[:, None], -9).amax(-1))
        best, correct = torch.cat(best), np.isin(docs, list(gold))
        extra = torch.stack(
            [(search @ torch.from_numpy(alone[c]).to(DEVICE).float().T).amax(1) for c in q.conditions]
        )
        needs = [telling(c) for c in q.conditions]
        words_of = (said(full_text(e.documents, int(d))) for d in docs)
        says = np.array([[need <= own for need in needs] for own in words_of])
        # The condition that a wrong document doesn't meet: one that it doesn't say, if there is one.
        fails = np.where(says, 0, rng.random(says.shape) + 1).argmax(1)
        meets = correct[:, None] | (np.arange(len(needs)) != fails[:, None])
        luck, slip = rng.random(says.shape), rng.random(len(docs))
        right, total = torch.from_numpy(correct).to(DEVICE), len(q.gold)

        def score(written, best=best, extra=extra, right=right, total=total):
            return recall(add(best, torch.from_numpy(written).to(DEVICE), extra), right, total)

        row = {"query": q.id, "type": q.type, "as it is": recall(best.sum(1), right, total)}
        row["only correct documents"] = score(np.broadcast_to(correct[:, None], says.shape).copy())
        for share in WRITES:
            for false in FALSE:
                last = (np.arange(len(needs)) == fails[:, None]) & ~correct[:, None] & (slip < false)[:, None]
                row[f"writes {share}, false {false}"] = score((meets & (luck < share)) | last)
        rows.append(row)
    Path(f"runs/full/writer-{part}.json").write_text(json.dumps(rows))
    print(f"part {part}: {len(rows)} searches", flush=True)


def main():
    best, extra = torch.tensor([[0.5, 0.2], [0.4, 0.4]]), torch.tensor([[0.1, 0.9]])
    assert add(best, torch.tensor([[True], [False]]), extra).tolist() == [1.4, 0.8] or torch.allclose(
        add(best, torch.tensor([[True], [False]]), extra), torch.tensor([1.4, 0.8])
    )
    assert recall(torch.tensor([3.0, 1.0]), torch.tensor([True, False]), 2) == 0.5
    start = time.time()
    for part in range(3):
        if not Path(f"runs/full/writer-{part}.json").exists():  # delete these files to start again
            in_own_process(measure, part)
        print(f"{time.time() - start:.0f} s", flush=True)
    rows, out = [r for p in range(3) for r in json.loads(Path(f"runs/full/writer-{p}.json").read_text())], {}
    for type in ("AND", "AND-2", "AND-3", "ONE"):
        own, table = [r for r in rows if r["type"].startswith(type)], defaultdict(list)
        for r in own:
            for name, value in r.items():
                if name not in ("query", "type"):
                    table[name].append(value)
        out[type] = {n: [round(100 * float(x), 1) for x in bootstrap_ci(v, SEED)] for n, v in table.items()}
        print(
            type,
            len(own),
            "| as it is",
            out[type]["as it is"],
            "| only correct",
            out[type]["only correct documents"],
        )
        for share in WRITES:
            print("  ", share, *(out[type][f"writes {share}, false {false}"][0] for false in FALSE), sep="  ")
    OUT.write_text(
        json.dumps({"rows: share written; columns: false share": [WRITES, FALSE]} | out, indent=1) + "\n"
    )
    print(f"{time.time() - start:.0f} seconds")


if __name__ == "__main__":
    main()
