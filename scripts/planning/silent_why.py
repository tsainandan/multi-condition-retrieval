"""Why the silent vectors of PLAN-16.md didn't help real searches, looked up after exam B.

uv run python scripts/planning/silent_why.py      (after silent.py, about 6 minutes, needs the GPU)

All in the pool of exam B: a random eighth of all documents, and the correct ones of the 643 searches kept aside.

1. Can exam B see a gain at all? The correct documents get vectors that really hold what they leave unsaid. This uses
   the correct answers, so it only checks the exam.
2. Is it the search side? Exam B again with LateOn as published, which the silent vectors were trained with.
3. Do the silent vectors know an unsaid condition? How often a correct document that doesn't say it beats another
   document that doesn't say it either: 50% is a coin toss. Once against all of the pool, and once against the wrong
   documents that the search ranks first, which are the ones it has to beat.
4. How often does a silent vector match a search word better than everything the document says, and by how much?
5. Exam A by how many of the 15 similar documents say the deleted word, and with only one silent vector.
"""

import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "scripts")

from run import DEVICE
from silent import FILLER, SilentExperiment

from mcr.config import load_config
from mcr.fast import Vectors
from mcr.metrics import guessed_recall, paired_diff_ci
from mcr.models import WordEmbedder
from mcr.process import in_own_process
from mcr.reader import pad
from mcr.report import GROUPS
from mcr.silent import read_both, root, roots

OUT, SAYS, PARTS = Path("results/silent-why.json"), Path("runs/full/silent-why-says.pkl"), range(3)


def experiment():
    return SilentExperiment(load_config("configs/silent.yaml"), False)


def need(condition):
    return frozenset(root(w) for w in condition.lower().split() if w not in FILLER)


def look_up_words():
    """Which documents of the pool say each condition."""
    e = experiment()
    _, places = e._pool()
    needs = {need(c) for part in PARTS for q in e._aside(part) for c in q.conditions}
    words, sayers = frozenset().union(*needs), defaultdict(set)
    for column, doc in enumerate(places):
        for r in roots(e.text(int(doc))) & words:
            sayers[r].add(column)
    SAYS.write_bytes(pickle.dumps({n: sorted(set.intersection(*(sayers[r] for r in n))) for n in needs if n}))


def silent_scores(searches, silent):
    """Every search's score for every document by its silent vectors alone."""
    words, real = pad(searches, DEVICE)
    out = []
    for start in range(0, len(silent), 2000):
        docs = torch.from_numpy(np.array(silent[start : start + 2000])).to(DEVICE).float()
        best = (words.float().flatten(0, 1) @ docs.flatten(0, 1).T).view(*words.shape[:2], len(docs), -1)
        out.append((best.amax(-1) * real[..., None]).sum(1))
    return torch.cat(out, 1)


def scores_of(e, searches, folder, silent, places):
    said, both = [], []
    for _, a, b in read_both(searches, Vectors.of_index(folder), silent, places, DEVICE):
        said.append(a)
        both.append(b)
    return torch.cat(said, 1), torch.cat(both, 1)


def beats(scores, doc, others):
    """How many of the others this document beats. Ties count half."""
    other = scores[others]
    return float((other < scores[doc]).float().mean() + (other == scores[doc]).float().mean() / 2)


@torch.inference_mode()
def look(part):
    e = experiment()
    queries, (model, folder) = e._aside(part), e._searcher(part)
    _, places = e._pool()
    says, learned = pickle.loads(SAYS.read_bytes()), e._stored(e._pool_folder())
    embedder = WordEmbedder(**model, device=DEVICE)
    conditions = sorted({c for q in queries for c in q.conditions})
    asked = embedder.queries([q.text for q in queries])
    asked_parts = embedder.queries(conditions)
    column_of = {int(doc): column for column, doc in enumerate(places)}
    masks = {}
    for c in conditions:
        masks[c] = torch.zeros(len(places), dtype=torch.bool, device=DEVICE)
        masks[c][says.get(need(c), [])] = True

    # 1. Vectors that really hold the unsaid conditions
    unsaid = defaultdict(set)
    for q in queries:
        wanted = q.conditions[:-1] if q.type == "NOT" else q.conditions
        for doc in e.numbers(q):
            column = column_of[int(doc)]
            gaps = {c for c in wanted if not masks[c][column]}
            if q.type != "OR" or len(gaps) == len(wanted):
                unsaid[column] |= gaps
    unsaid = {column: sorted(gaps) for column, gaps in unsaid.items() if gaps}
    true, texts = np.zeros(learned.shape, np.float16), [". ".join(gaps) for gaps in unsaid.values()]
    written = embedder.documents(texts, **e.words)
    for column, vectors in zip(unsaid, written):
        true[column, : min(len(vectors), true.shape[1])] = vectors[: true.shape[1]]

    said, both = scores_of(e, asked, folder, learned, places)
    _, control = scores_of(e, asked, folder, true, places)
    plain = WordEmbedder(**e.plain, device=DEVICE).queries([q.text for q in queries])
    plain_said, plain_both = scores_of(e, plain, e.index_folder("words"), learned, places)
    ways = {
        "today": said,
        "silent": both,
        "true": control,
        "published today": plain_said,
        "published silent": plain_both,
    }
    by_condition = {
        "silent vectors": silent_scores(asked_parts, learned),
        "what it says": scores_of(e, asked_parts, folder, learned, places)[0],
    }
    words = torch.tensor([len(vectors) for vectors in asked], device=DEVICE)
    rows = []
    for i, q in enumerate(queries):
        gold = e.numbers(q)
        row = {"type": q.type, "asks": []}
        for name, scores in ways.items():
            best = places[scores[i].topk(1000).indices.cpu().numpy()].tolist()
            row[name] = guessed_recall(e.gold[q.id], best, 100, e.share)
        mine = torch.tensor([column_of[int(doc)] for doc in gold], device=DEVICE)
        wrong = torch.ones(len(places), dtype=torch.bool, device=DEVICE)
        wrong[mine] = False
        near = torch.zeros_like(wrong)
        near[said[i].masked_fill(~wrong, -torch.inf).topk(50).indices] = True
        raised = (both[i] - said[i]) / words[i]
        row["raised"] = [float(raised[mine].mean()), float(raised[near].mean())]
        if q.type in GROUPS["AND"] or q.type == "ONE":
            for c in q.conditions:
                row_of, silent_on = conditions.index(c), ~masks[c]
                for column in mine[silent_on[mine]].tolist():
                    row["asks"].append(
                        {
                            f"{name}, {against}": beats(scores[row_of], column, others)
                            for name, scores in by_condition.items()
                            for against, others in (
                                ("all", wrong & silent_on),
                                ("first 50", near & silent_on),
                            )
                            if others.any()
                        }
                    )
        rows.append(row)
    Path(f"runs/full/silent-why-{part}.json").write_text(json.dumps(rows))


@torch.inference_mode()
def look_at_words():
    """Exam A again, with the parts it doesn't save: what kind of word, one silent vector, how alike they are."""
    e = experiment()
    ready = e._prepared()
    made = [
        (int(doc), group, e._exercise(group, 0, ready["counts"], e._rng(6, int(doc)), 1))
        for doc, group in zip(ready["exam"], ready["exam groups"])
    ]
    made = [(group, own) for _, group, own in made if own]
    plain, silent = WordEmbedder(**e.plain, device=DEVICE), e._embedder()
    gaps = plain.queries([own.searches[0].gap for _, own in made])
    filled = np.array(silent.documents([own.text for _, own in made], e.words["texts_per_batch"]))
    random, every = e._pool()
    kept = e._stored(e._pool_folder())[np.searchsorted(every, random)]
    shares = [
        np.mean([set(own.searches[0].key) <= roots(e.text(int(doc))) for doc in group[1:]])
        for group, own in made
    ]
    rows = [{"share": float(share)} for share in shares]
    for name, count in (("16 silent vectors", 16), ("the first only", 1)):
        for first in range(0, len(made), 100):
            some = gaps[first : first + 100]
            pool = silent_scores(some, kept[:, :count])
            words, real = pad(some, DEVICE)
            own = torch.from_numpy(filled[first : first + 100, :count]).to(DEVICE).float()
            own = ((words.float() @ own.transpose(1, 2)).amax(-1) * real).sum(1)
            for j, value in enumerate((pool < own[:, None]).float().mean(1).tolist()):
                rows[first + j][name] = value
    Path("runs/full/silent-why-words.json").write_text(json.dumps(rows))


def report():
    rows = [row for p in PARTS for row in json.loads(Path(f"runs/full/silent-why-{p}.json").read_text())]
    out = {"recall@100, guessed": {}, "beats a document that doesn't say it either": {}}
    for group in ("AND", "ONE", "OR", "NOT", "ALL"):
        own = [row for row in rows if row["type"] in GROUPS[group]]
        line = {
            way: round(100 * float(np.mean([row[way] for row in own])), 1)
            for way in ("today", "silent", "true", "published today", "published silent")
        }
        for new, old in (
            ("silent", "today"),
            ("true", "today"),
            ("published silent", "published today"),
        ):
            gain = paired_diff_ci([row[new] for row in own], [row[old] for row in own], 0)
            line[f"gain, {new}"] = [round(100 * float(x), 1) for x in gain]
        line["raised per search word, correct and first 50 wrong"] = [
            round(float(x), 4) for x in np.mean([row["raised"] for row in own], axis=0)
        ]
        out["recall@100, guessed"][group] = line
        print(group, len(own), line)
    for group in ("AND", "ONE"):
        asks = [row["asks"] for row in rows if row["type"] in GROUPS[group] and row["asks"]]
        line = {"searches": len(asks), "pairs": sum(map(len, asks))}
        for name in sorted({name for own in asks for ask in own for name in ask}):
            each = [[ask[name] for ask in own if name in ask] for own in asks]
            line[name] = round(100 * float(np.mean([np.mean(own) for own in each if own])), 1)
        out["beats a document that doesn't say it either"][group] = line
        print(group, line)
    words = json.loads(Path("runs/full/silent-why-words.json").read_text())
    out["a deleted word: beats other documents"] = {}
    for name, low, high in (
        ("no more than 1 of 15", 0, 0.1),
        ("2 to 5", 0.1, 0.34),
        ("6 or more", 0.34, 2),
        ("all", 0, 2),
    ):
        some = [row for row in words if low <= row["share"] < high]
        line = {"words": len(some)}
        for kind in ("16 silent vectors", "the first only"):
            line[kind] = round(100 * float(np.mean([row[kind] for row in some])), 1)
        out["a deleted word: beats other documents"][name] = line
        print(name, line)
    OUT.write_text(json.dumps(out, indent=1))


def main():
    if not SAYS.exists():
        in_own_process(look_up_words)
    for part in PARTS:
        if not Path(f"runs/full/silent-why-{part}.json").exists():
            in_own_process(look, part)
    if not Path("runs/full/silent-why-words.json").exists():
        in_own_process(look_at_words)
    report()


if __name__ == "__main__":
    main()
