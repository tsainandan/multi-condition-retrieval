"""What the reader of PLAN-15.md learned, looked up after its result.

uv run python scripts/planning/reader_why.py      (after reader.py, about 5 minutes, needs the GPU)

1. How much comes from the new stored vectors, and how much from the reader on top of them?
2. Does it use the words "and", "or" and "not"? Each search is asked again with the wrong joining word. The more
   that costs, the more the word counts. Only the first 1,000 documents of both searches are scored again.
3. How did one look compare with three, and QUEST's own searches with the extra ones, on average?
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")

from more import TODAY
from reader import ReaderExperiment
from run import DEVICE

from mcr.config import load_config
from mcr.fast import Vectors
from mcr.metrics import bootstrap_ci, paired_diff_ci, recall_at_k
from mcr.models import WordEmbedder
from mcr.process import in_own_process
from mcr.reader import Reader, read_documents
from mcr.report import GROUPS, query_scores
from mcr.runs import load_run

CONFIG, PARTS = "configs/reader.yaml", range(3)
WAYS = {"without the reader": "today", "with the reader": "reader"}


def wordings(query):
    """The search in QUEST's own pattern, with a wrong joining word, and for "not" also without that part."""
    first, *rest = query.conditions
    both = (
        f"{first} that are also {rest[0]}"
        if len(rest) == 1
        else "{} that are also both {} and {}".format(first, *rest)
    )
    either = " or ".join(query.conditions)
    if query.type == "NOT":
        kept = first if len(rest) == 1 else f"{first} that are also {rest[0]}"
        right = f"{first} that are not {rest[0]}" if len(rest) == 1 else f"{kept} but not {rest[1]}"
        return {"right": right, "wrong word": both, "part left out": kept}
    return (
        {"right": either, "wrong word": both} if query.type == "OR" else {"right": both, "wrong word": either}
    )


def ask_again(part):
    e = ReaderExperiment(load_config(CONFIG), False)
    model, reader = e._joint(part)
    embedder, reader = WordEmbedder(str(model), device=DEVICE), Reader.load(reader, DEVICE)
    vectors = Vectors.of_index(e.index_folder(f"reader-{part}"))
    first = [load_run(e.path(f"{e.tag}-{kind}-{part}")) for kind in ("part", "plain")]
    out = {}
    for q in e.split(part)[2]:
        if q.type == "ONE" or not e.gold[q.id]:
            continue
        texts = {"as asked": q.text} | wordings(q)
        docs = np.array(sorted({*first[0][q.id], *first[1][q.id]}))
        found = read_documents(
            {"reader": reader}, embedder.queries(list(texts.values())), vectors, docs, 100, DEVICE
        )
        out[q.id] = {
            way: {
                name: recall_at_k(e.gold[q.id], ids, 100) for name, ids in zip(texts, found[key][0].tolist())
            }
            for way, key in WAYS.items()
        } | {"type": q.type, "same pattern": wordings(q)["right"] == q.original}
    Path(f"runs/full/V-why-{part}.json").write_text(json.dumps(out))


def main():
    start, e = time.time(), ReaderExperiment(load_config(CONFIG), False)
    seed, points, out = e.config["seed"], lambda three: [round(100 * x, 1) for x in three], {}

    def merged(kind):
        runs = {}
        for part in PARTS:
            runs |= load_run(e.path(f"{e.tag}-{kind}-{part}"))
        return runs

    runs = [load_run(e.path(TODAY)), merged("plain"), merged("part")]
    out["1. recall@100 today, with new vectors, with the reader"] = own = {}
    for group in GROUPS:
        today, plain, new = (
            query_scores(run, e.queries, e.gold, group, lambda gold, docs: recall_at_k(gold, docs, 100))
            for run in runs
        )
        a, b, c = ([scores[id] for id in new] for scores in (today, plain, new))
        own[group] = {
            "recall": [round(100 * float(np.mean(x)), 1) for x in (a, b, c)],
            "new vectors": points(paired_diff_ci(b, a, seed)),
            "reader on top": points(paired_diff_ci(c, b, seed)),
        }
        print(group, own[group])

    for part in PARTS:
        if not Path(f"runs/full/V-why-{part}.json").exists():
            in_own_process(ask_again, part)
    asked = {}
    for part in PARTS:
        asked |= json.loads(Path(f"runs/full/V-why-{part}.json").read_text())
    out["2. asked again"] = own = {}
    for type in ("AND", "OR", "NOT"):
        some = [a for a in asked.values() if a["type"].startswith(type)]
        own[type] = {"searches": len(some), "in QUEST's pattern": sum(a["same pattern"] for a in some)}
        for way in WAYS:
            right = [a[way]["right"] for a in some]
            own[type][way] = {"as asked": points(bootstrap_ci([a[way]["as asked"] for a in some], seed))}
            own[type][way]["right"] = points(bootstrap_ci(right, seed))
            for name in ("wrong word", "part left out"):
                if name in some[0][way]:
                    own[type][way][name] = points(paired_diff_ci([a[way][name] for a in some], right, seed))
        for name in ("wrong word", "part left out"):  # does it cost more with the reader than without?
            if name in some[0]["with the reader"]:
                cost = [[a[way][name] - a[way]["right"] for a in some] for way in WAYS]
                own[type][f"{name}, reader against no reader"] = points(
                    paired_diff_ci(cost[1], cost[0], seed)
                )
        print(type, json.dumps(own[type], indent=1))

    checks = e.facts()["stage 1"]
    out["3. average gain over parts and checks"] = own = {}
    for examples in ("own", "extra"):
        for looks in ("1", "3"):
            gains = [
                found[looks] - found["today"]
                for part in PARTS
                for found in (checks[f"part {part}, {examples}"][str(check)] for check in (1, 2, 3))
            ]
            own[f"{examples}, {looks} look(s)"] = [
                round(100 * x, 1) for x in (float(np.mean(gains)), min(gains), max(gains))
            ]
    print(own)
    Path("results/reader-why.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"{time.time() - start:.0f} seconds")


if __name__ == "__main__":
    main()
