"""How much does a search learn from a person who says yes or no while reading the results? (PLAN-16.md)

uv run python scripts/planning/ask_back.py      (about 3 minutes, needs the GPU)

Today somebody who reads the first 100 results gets a fixed list. Here the list changes while they read: after each
yes or no, the documents not yet read are put in a new order. Those that resemble a yes move up, those that resemble
the nos move down. QUEST's labels play the person. In both cases exactly 100 documents are read, so the effort is the
same. How much two documents resemble each other comes from one vector per document (EmbeddingGemma, not trained here).

The two weights are chosen on the other two parts of the searches, never on the ones that are scored.
"""

import json
import time
from pathlib import Path

import numpy as np
import torch

from mcr.data import Documents, gold_numbers, load_queries
from mcr.metrics import paired_diff_ci
from mcr.runs import load_run

OUT, DEVICE, READ = Path("results/plan16-ask-back.json"), "cuda", 100
ANSWERS, NEAR = (
    (0, 1, 3, 5, 10, 20, 50, 100),
    200,
)  # yes or no this many times; documents added around each yes
WEIGHTS = [(up, down) for up in (5, 10, 20, 40) for down in (0, 5, 10, 20)]


def read(start, vectors, right, opens, answers, up, down, steps):
    """Read `steps` documents for each search. The first `answers` of them get a yes or no that changes the order.

    start: today's score, searches x documents, -inf where a document isn't in the list
    vectors: searches x documents x size; right: which documents are correct
    opens: searches x documents x documents, the documents that a yes adds to the list, and the score they start with
    Returns whether each document read was correct, searches x steps.
    """
    rows = torch.arange(len(start), device=start.device)
    base, left = start.clone(), torch.ones_like(right)
    like_yes, like_no = torch.zeros_like(start), torch.zeros_like(start)
    any_yes, nos = torch.zeros_like(rows, dtype=torch.bool), torch.zeros_like(rows)
    score, out = start, []
    for step in range(steps):
        doc = score.masked_fill(~left, -torch.inf).argmax(1)
        left[rows, doc] = False
        yes = right[rows, doc]
        out.append(yes)
        if step < answers:
            alike = (vectors @ vectors[rows, doc][..., None])[..., 0].float()
            better = torch.where(any_yes[:, None], torch.maximum(like_yes, alike), alike)
            like_yes = torch.where(yes[:, None], better, like_yes)
            like_no += alike * ~yes[:, None]
            any_yes |= yes
            nos += ~yes
            base = torch.where(yes[:, None], torch.maximum(base, opens(rows, doc)), base)
            score = base + up * like_yes * any_yes[:, None] - down * like_no / nos.clamp(min=1)[:, None]
    return torch.stack(out, 1)


def check():
    """Four documents: 0 resembles 2, and 1 resembles 3."""
    vectors = torch.tensor([[[1.0, 0], [0, 1], [0.9, 0], [0, 0.9]]])
    start, right = torch.tensor([[4.0, 3, 2, 1]]), torch.tensor([[True, False, True, False]])
    nothing = lambda rows, doc: torch.full_like(start, -torch.inf)
    assert read(start, vectors, right, nothing, 0, 5, 5, 2).tolist() == [[True, False]]
    assert read(start, vectors, right, nothing, 1, 5, 5, 2).tolist() == [
        [True, True]
    ]  # a yes lifts its lookalike
    assert read(start, vectors, ~right, nothing, 1, 0, 5, 2).tolist() == [[False, True]]  # a no sinks it


def main():
    check()
    begin, number = time.time(), {t: i for i, t in enumerate(Documents("data/quest/documents.jsonl").titles)}
    today, part_of = load_run("runs/full/M-reranked.npz"), {}
    for part in range(3):
        part_of |= dict.fromkeys(load_run(f"runs/full/V-part-{part}.npz"), part)
    queries = [q for q in load_queries("data/quest", "dev") if q.gold]
    every = torch.from_numpy(np.load("indexes/full/whole/vectors.npy")).to(DEVICE)
    docs_of = np.load("indexes/full/whole/docs.npy")
    assert (docs_of == np.arange(len(number))).all()
    found = {(answers, w): [] for answers in ANSWERS for w in WEIGHTS}
    for first in range(0, len(queries), 50):
        some, lists = queries[first : first + 50], []
        for q in some:
            gold = sorted(d for d in gold_numbers(q.gold, number) if d >= 0)
            own = [int(d) for d in today[q.id]]
            near = (every[gold].float() @ every.float().T).topk(NEAR).indices.tolist() if gold else []
            place = {
                doc: i for i, doc in enumerate(dict.fromkeys([*own, *(d for more in near for d in more)]))
            }
            lists.append((own, dict(zip(gold, near)), place, set(gold)))
        size = max(len(place) for _, _, place, _ in lists)
        start = torch.full((len(some), size), -torch.inf, device=DEVICE)
        right = torch.zeros((len(some), size), dtype=torch.bool, device=DEVICE)
        vectors = torch.zeros((len(some), size, every.shape[1]), dtype=every.dtype, device=DEVICE)
        adds = {}
        for i, (own, near, place, gold) in enumerate(lists):
            at = torch.tensor(list(place), device=DEVICE)
            vectors[i, : len(place)] = every[at]
            start[i, : len(own)] = -torch.log(torch.arange(1, len(own) + 1, device=DEVICE).float())
            right[i, [place[d] for d in gold if d in place]] = True
            adds |= {(i, place[d]): [place[m] for m in more] for d, more in near.items() if d in place}

        def opens(rows, doc, adds=adds, shape=start.shape):
            """A yes adds the documents around it. They start below the whole list."""
            new = torch.full(shape, -torch.inf, device=DEVICE)
            for i, d in enumerate(doc.tolist()):
                if (i, d) in adds:
                    new[i, adds[i, d]] = -float(np.log(2000))
            return new

        for (answers, weights), own in found.items():
            if answers or weights == WEIGHTS[0]:
                own.append(read(start, vectors, right, opens, answers, *weights, READ).cpu().numpy())
        print(f"{first + len(some)} of {len(queries)} searches, {time.time() - begin:.0f} s", flush=True)
    found = {key: np.concatenate(rows) for key, rows in found.items() if rows}
    total = np.array([len(q.gold) for q in queries])
    parts, types = np.array([part_of[q.id] for q in queries]), np.array([q.type for q in queries])

    def recall(rows, k=READ):
        return rows[:, :k].sum(1) / total

    before, out = found[0, WEIGHTS[0]], {"searches": len(queries), "answers": {}}
    out["today"] = {
        t: round(100 * float(recall(before)[np.char.startswith(types, t)].mean()), 1)
        for t in ("AND", "AND-2", "AND-3", "ONE", "OR", "NOT", "")
    }
    print("today", out["today"])
    for answers in ANSWERS[1:]:
        own, chosen = np.zeros_like(before), {}
        for part in range(3):
            here = parts == part
            chosen[part] = max(WEIGHTS, key=lambda w: recall(found[answers, w])[~here].mean())
            own[here] = found[answers, chosen[part]][here]
        row = {"weights": chosen}
        for t in ("AND", "AND-2", "AND-3", "ONE", "OR", "NOT", ""):
            some = np.char.startswith(types, t)
            gain = paired_diff_ci(list(recall(own)[some]), list(recall(before)[some]), 0)
            row[t or "ALL"] = [round(100 * float(x), 1) for x in (recall(own)[some].mean(), *gain)]
        out["answers"][answers] = row
        print(answers, "answers", row, flush=True)
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(f"{time.time() - begin:.0f} seconds")


if __name__ == "__main__":
    main()
