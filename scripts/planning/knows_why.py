"""PLAN-17.md, after knows.py: both stages counted again with other code, and why the written facts didn't help.

uv run python scripts/planning/knows_why.py      (after knows.py, no GPU)

1. Stage 1 again from the saved answers, comparing every pair in a plain loop.
2. Today's real recall@100 on the searches of stage 2, against the one guessed from one in 25 wrong documents.
3. The searches of stage 2 again on the processor in full precision, one document at a time. Then how often a
   correct document stands above a wrong one, before and after the facts, and what the facts change for each kind.
4. What the facts say: how many only repeat the text, and what happens when one does say an unsaid condition.
5. Not a rule: where the documents of stage 1 would land if the language model sorted the first 300 results.
"""

import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "scripts")
sys.path.insert(0, "scripts/planning")

import unsaid
from knows import KnowsExperiment, percent

from mcr.config import load_config
from mcr.fast import Vectors
from mcr.knows import shuffled
from mcr.metrics import bootstrap_ci, paired_diff_ci
from mcr.models import WordEmbedder
from mcr.process import in_own_process
from mcr.runs import load_run
from mcr.silent import root

OUT, EACH = Path("results/knows-why.json"), 100  # searches of each part that are scored again, at most

WAYS = ("as it is", "with facts", "with the facts of another document")


def save(**facts):
    old = json.loads(OUT.read_text()) if OUT.exists() else {}
    OUT.write_text(json.dumps(old | facts, indent=1) + "\n")
    print(json.dumps(facts, indent=1), flush=True)


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def above(scores, right, wrong):
    """Share of (right, wrong) pairs in the right order, in a plain loop. A tie counts half."""
    points = [
        1.0 if scores[r] > scores[w] else 0.5 if scores[r] == scores[w] else 0.0 for r in right for w in wrong
    ]
    return sum(points) / len(points)


def answers():
    """1 and 5: stage 1 again, and the places after sorting."""
    e = KnowsExperiment(load_config("configs/knows.yaml"))
    tasks, last = {t["query"]: t for t in e._tasks()["know"]}, load_run(e.path("M-reranked"))
    before = load_run(e.path("J-trained"))
    own = {
        "reranker": {
            id: {d: -list(last[id]).index(d) for d in t["correct"] + t["wrong"]} for id, t in tasks.items()
        }
    }
    for name in ("small-full", "small-title", "small-nameless", "large-full", "large-title"):
        own[name] = {}
        for row in lines(e.runs / f"Y-know-{name}_partial.jsonl"):
            own[name][row["query"]] = {d: float(np.sum(a["yes"])) for d, a in zip(row["docs"], row["scores"])}
        assert all(set(own[name][id]) == set(own["reranker"][id]) for id in tasks)
    pairs = {n: [above(s[id], t["correct"], t["wrong"]) for id, t in tasks.items()] for n, s in own.items()}
    out = {"1. stage 1 again": {n: percent(bootstrap_ci(v, 1)) for n, v in pairs.items()}}
    out["1. against the reranker"] = {
        n: percent(paired_diff_ci(v, pairs["reranker"], 1)) for n, v in pairs.items()
    }

    # Among the first 300, one wrong document of the sample stands for several. A place counts wrong ones only
    for name in ("small-full", "large-full"):  # by the sum of both places in the sample
        both = own[f"{name} and the reranker"] = {}
        for id in tasks:
            order = [sorted(s, key=s.get) for s in (own[name][id], own["reranker"][id])]
            both[id] = {d: order[0].index(d) + order[1].index(d) for d in own[name][id]}
    places, real, each = {}, defaultdict(list), {}
    for id, t in tasks.items():
        gold = set(e.numbers(e.by_id[id]))
        wrong_above = np.cumsum([doc not in gold for doc in last[id]])
        place = dict(zip(last[id], wrong_above.tolist()))
        for limit in (20, 100):
            real[f"fewer than {limit} wrong ones above"].append(
                np.mean([place[c] < limit for c in t["correct"]])
            )
    places["reranker, counted with all documents"] = {
        k: round(100 * float(np.mean(v)), 1) for k, v in real.items()
    }
    for name, scores in own.items():
        found = []
        for id, t in tasks.items():
            gold = set(e.numbers(e.by_id[id]))
            stands_for = sum(d not in gold for d in list(before[id])[:300]) / len(t["wrong"])
            for limit in (20, 100):
                hit = [
                    sum(scores[id][w] > scores[id][c] for w in t["wrong"]) * stands_for < limit
                    for c in t["correct"]
                ]
                found.append((limit, float(np.mean(hit))))
        each[name] = {n: [h for m, h in found if m == n] for n in (20, 100)}
        places[name] = {
            f"fewer than {n} wrong ones above": {
                "share": round(100 * float(np.mean(each[name][n])), 1),
                "against the reranker": percent(paired_diff_ci(each[name][n], each["reranker"][n], 1)),
            }
            for n in (20, 100)
        }
    out["5. unsaid correct documents, guessed"] = places
    save(**out)


def todays():
    """2: the real recall against the guessed one."""
    e = KnowsExperiment(load_config("configs/knows.yaml"))
    found, real, expected, share = load_run(e.path("J-trained")), {}, {}, e.k["share"]

    def seen(wrong_above):
        """Chance that fewer than 100 / share of the wrong ones above a document are in the sample."""
        n, p = wrong_above, 1 / share
        return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(100 // share))

    for t in e._tasks()["write"]:
        gold = set(e.numbers(e.by_id[t["query"]]))
        first = list(found[t["query"]])[: e.k["first"]]
        real[t["query"]] = len(gold & set(first[:100])) / len(gold)
        wrong_above = np.cumsum([doc not in gold for doc in first])
        expected[t["query"]] = sum(seen(int(n)) for doc, n in zip(first, wrong_above) if doc in gold) / len(
            gold
        )
    rows = [r for p in range(3) for r in json.loads((e.runs / f"Y-sorted-{p}.json").read_text())]
    assert {r["query"] for r in rows} == set(real)
    save(
        **{
            "2. recall@100 of the search on the 100 searches": {
                "real": percent(bootstrap_ci([real[r["query"]] for r in rows], 1)),
                "what such a guess gives on average": round(100 * float(np.mean(list(expected.values()))), 1),
                "guessed": percent(bootstrap_ci([r["as it is"]["100"] for r in rows], 1)),
                "guessed against real": percent(
                    paired_diff_ci([r["as it is"]["100"] for r in rows], [real[r["query"]] for r in rows], 1)
                ),
            }
        }
    )


@torch.inference_mode()
def again(part):
    """3 and 4, for some searches of this part."""
    torch.set_num_threads(16)
    unsaid.stem, start = root, time.time()
    e = KnowsExperiment(load_config("configs/knows.yaml"))
    model, folder = e._searcher(part)
    mine = {q.id for q in e.split(part)[2]}
    tasks = [t for t in e._tasks()["write"] if t["query"] in mine and t["correct"]][:EACH]
    embedder, vectors, written = WordEmbedder(**model, device="cpu"), Vectors.of_index(folder), e._written()
    embedder.model.float()
    texts = sorted({f for t in tasks for d in t["correct"] + t["wrong"] for f in written[d]}, key=len)
    alone = dict(zip(texts, embedder.documents([f"{f}." for f in texts], 32, 64)))
    saved = {r["query"]: r for r in json.loads((e.runs / f"Y-sorted-{part}.json").read_text())}
    rows = []
    for t, words in zip(tasks, embedder.queries([e.by_id[t["query"]].text for t in tasks])):
        q, gold = e.by_id[t["query"]], set(e.numbers(e.by_id[t["query"]]))
        needs = [unsaid.telling(c) for c in q.conditions]
        before, after, swapped, about = {}, {}, {}, {}
        docs = t["correct"] + t["wrong"]
        order = shuffled(len(docs), e._rng(5, int(q.id.split("-")[1])))
        gives = {doc: docs[i] for doc, i in zip(docs, order)}  # whose facts this document gets when swapped
        for doc in docs:
            stored = torch.from_numpy(vectors.read([doc])[0].astype(np.float32))
            best = (torch.from_numpy(words).float() @ stored.T).max(1).values
            facts = torch.from_numpy(np.concatenate([alone[f] for f in written[doc]])).float()
            more = (torch.from_numpy(words).float() @ facts.T).max(1).values
            facts = torch.from_numpy(np.concatenate([alone[f] for f in written[gives[doc]]])).float()
            others = (torch.from_numpy(words).float() @ facts.T).max(1).values
            swapped[doc] = float(torch.maximum(best, others).sum())
            before[doc], after[doc] = float(best.sum()), float(torch.maximum(best, more).sum())
            text = unsaid.said(unsaid.full_text(e.documents, doc))
            missing = [need for need in needs if need and not need <= text]
            filled = [any(need <= unsaid.said(f) for f in written[doc]) for need in missing]
            repeats = [bool(unsaid.said(f)) and unsaid.said(f) <= text for f in written[doc]]
            about[doc] = {"unsaid": len(missing), "written down": sum(filled), "repeats": repeats}
        recall = {}
        for name, scores in ((WAYS[0], before), (WAYS[1], after), (WAYS[2], swapped)):
            hit = [sum(scores[w] > scores[c] for w in t["wrong"]) * e.k["share"] < 100 for c in t["correct"]]
            recall[name] = sum(hit) / len(gold)
        rows.append(
            {
                "query": q.id,
                "recall": recall,
                "saved": {n: saved[q.id][n]["100"] for n in recall},
                "pairs": {
                    n: above(s, t["correct"], t["wrong"]) for n, s in zip(WAYS, (before, after, swapped))
                },
                "documents": [
                    {
                        "correct": d in gold,
                        "before": before[d],
                        "after": after[d],
                        "swapped": swapped[d],
                        **about[d],
                    }
                    for d in about
                ],
            }
        )
    (e.runs / f"knows-why-{part}.json").write_text(json.dumps(rows))
    print(f"part {part}: {len(rows)} searches, {len(texts)} facts, {time.time() - start:.0f} s", flush=True)


def together():
    """4: is an unsaid condition written down if all facts of a document count as one text?"""
    unsaid.stem, e = root, KnowsExperiment(load_config("configs/knows.yaml"))
    written, found = e._written(), defaultdict(list)
    for t in e._tasks()["write"]:
        needs = [need for need in map(unsaid.telling, e.by_id[t["query"]].conditions) if need]
        for kind in ("correct", "wrong"):
            for doc in t[kind]:
                text = unsaid.said(unsaid.full_text(e.documents, doc))
                own = [unsaid.said(fact) for fact in written[doc]]
                for need in needs:
                    if not need <= text:
                        found[kind, "in one fact"].append(any(need <= fact for fact in own))
                        found[kind, "in the text and all facts together"].append(need <= text.union(*own))
    rows = {f"{kind}, {how}": [round(100 * float(np.mean(v)), 1), len(v)] for (kind, how), v in found.items()}
    save(**{"4. an unsaid condition is written down": rows})


def report():
    rows = [r for p in range(3) for r in json.loads(Path(f"runs/full/knows-why-{p}.json").read_text())]
    out, ways = {"searches": len(rows)}, WAYS
    for name in ways:
        off = [abs(r["recall"][name] - r["saved"][name]) for r in rows]
        out[f"recall@100, {name}"] = {
            "again": round(100 * np.mean([r["recall"][name] for r in rows]), 1),
            "saved": round(100 * np.mean([r["saved"][name] for r in rows]), 1),
            "searches that differ": sum(x > 1e-9 for x in off),
        }
    out["a correct document stands above a wrong one"] = {
        n: percent(bootstrap_ci([r["pairs"][n] for r in rows if r["pairs"]], 1)) for n in ways
    }
    for n in ways[1:]:
        own = [[r["pairs"][way] for r in rows] for way in (n, ways[0])]
        out[f"change {n}"] = percent(paired_diff_ci(*own, 1))
    save(**{"3. the searches again": out})

    rise, repeats = defaultdict(list), defaultdict(list)
    for r in rows:
        for d in r["documents"]:
            kind = "correct" if d["correct"] else "wrong"
            gain = d["after"] - d["before"]
            rise[f"{kind}, all"].append(gain)
            rise[f"{kind}, facts of another document"].append(d["swapped"] - d["before"])
            if d["unsaid"]:
                rise[
                    f"{kind}, {'an unsaid condition is written down' if d['written down'] else 'none is written down'}"
                ].append(gain)
            else:
                rise[f"{kind}, says every condition"].append(gain)
            repeats[kind] += d["repeats"]
    spreads = defaultdict(list)
    for r in rows:
        right = np.array([d["correct"] for d in r["documents"]])
        old, new, other = (np.array([d[k] for d in r["documents"]]) for k in ("before", "after", "swapped"))
        spreads["spread of the wrong documents' scores"].append(old[~right].std())
        spreads["correct ones are ahead by"].append(old[right].mean() - old[~right].mean())
        for name, gain in (("own facts", new - old), ("facts of another document", other - old)):
            spreads[f"{name} add to correct ones"].append(gain[right].mean())
            spreads[f"{name} add to wrong ones"].append(gain[~right].mean())
            spreads[f"spread of what {name} add"].append(gain.std())
    within = {k: round(float(np.mean(v)), 3) for k, v in spreads.items()}
    save(
        **{
            "3. within one search, on average": within,
            "3. what the facts add to a score": {
                k: [round(float(np.mean(v)), 3), len(v)] for k, v in sorted(rise.items())
            },
            "4. facts whose words are all in the text already": {
                k: round(100 * float(np.mean(v)), 1) for k, v in repeats.items()
            },
        }
    )


if __name__ == "__main__":
    assert above({1: 3, 2: 1, 3: 2}, [1, 2], [3]) == 0.5
    answers()
    todays()
    for part in range(3):
        in_own_process(again, part)
    together()
    report()
