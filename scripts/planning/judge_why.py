"""PLAN-18.md, after judge.py: both steps counted again with other code, and why the first page got only a bit better.

uv run python scripts/planning/judge_why.py      (after judge.py, no GPU, about a minute)

1. Both steps again from the saved answers: own order, own recall, and a normal interval instead of a drawn one.
2. How many searches got better or worse, and how much of the possible gain was reached.
3. Which correct documents moved into or out of the first 20: those that say every condition, or the others.
4. How well today's order and the model separate correct from wrong within the first 100, and how sure the model is.
5. NOT searches: does the model put documents lower that say the unwanted part?
6. Not a rule, and not to be used for choosing: the gain if the model's place counted less or more than half.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, "scripts/planning")

import unsaid
from judge import JudgeExperiment

from mcr.config import load_config
from mcr.runs import load_run
from mcr.silent import root

OUT, FIRST, TYPES = Path("results/judge-why.json"), 20, ("AND", "NOT", "OR", "ONE")


def interval(values):
    """Average and normal 95% interval, in points."""
    values = 100 * np.asarray(values, float)
    half = 1.96 * values.std(ddof=1) / len(values) ** 0.5
    return [round(float(x), 1) for x in (values.mean(), values.mean() - half, values.mean() + half)]


def separates(good, bad):
    """How often a correct document has the higher value. A tie counts half."""
    good, bad = np.asarray(good)[:, None], np.asarray(bad)[None, :]
    return float(((good > bad) + 0.5 * (good == bad)).mean())


def places(sure):
    """Place of each result by the model's answers. Equal answers keep today's order."""
    return np.argsort(np.lexsort((np.arange(len(sure)), -sure)))


def mixed(sure, weight=0.5):
    """Positions of the first 100 results in the new order."""
    today = np.arange(len(sure))
    return np.lexsort((today, np.round((1 - weight) * today + weight * places(sure), 9)))


def main():
    assert mixed(np.array([0.1, 0.2, 0.9])).tolist() == [0, 1, 2]  # all tie at 1, so today's order stays
    assert separates([3, 1], [2, 1]) == 0.625
    unsaid.stem = root
    e = JudgeExperiment(load_config("configs/judge.yaml"))
    today, number = load_run(e.path("M-reranked")), {t: i for i, t in enumerate(e.documents.titles)}
    rows = [json.loads(line) for line in (e.runs / "Z-read_partial.jsonl").read_text().splitlines()]
    used = {t["query"] for stage in ("know", "write") for t in e._tasks()[stage]}
    assert len({r["query"] for r in rows}) == len(rows) and not used & {r["query"] for r in rows}

    searches, out = [], {}
    for r in rows:
        q = e.by_id[r["query"]]
        gold = {number[t] for t in q.gold if t in number}
        docs = [int(d) for d in today[q.id][:100]]
        assert docs == r["docs"]
        right, sure = np.array([d in gold for d in docs]), np.array(r["scores"]["sure"])
        needs = [unsaid.telling(c) for c in q.conditions]
        texts = [unsaid.said(unsaid.full_text(e.documents, d)) for d in docs]
        says = np.array([[not need or need <= text for need in needs] for text in texts])
        own = {"type": q.type.split("-")[0], "gold": len(q.gold), "right": right, "sure": sure, "says": says}
        searches.append(own | {"seconds": r["scores"]["seconds"], "order": mixed(sure)})

    def recall(s, order, k=FIRST):
        return s["right"][order[:k]].sum() / s["gold"]

    now = np.arange(100)
    for kind in TYPES:
        some = [s for s in searches if s["type"] == kind]
        old = np.array([recall(s, now) for s in some])
        new = np.array([recall(s, s["order"]) for s in some])
        best = np.array([min(s["right"].sum(), FIRST) / s["gold"] for s in some])
        gain = new - old
        out[kind] = {
            "searches": len(some),
            "1. today": interval(old),
            "1. new order": interval(new),
            "1. gain": interval(gain),
            "2. perfect order of the first 100": interval(best),
            "2. share of the possible gain that was reached": round(
                100 * gain.mean() / (best - old).mean(), 1
            ),
            "2. searches better, worse, the same": [
                int((gain > 0).sum()),
                int((gain < 0).sum()),
                int((gain == 0).sum()),
            ],
            "2. searches where no order of the first 100 could be better": int((best - old < 1e-9).sum()),
            "2. gain without the 5 searches that gained most": round(
                100 * float(np.sort(gain)[:-5].mean()), 1
            ),
            "2. searches with no correct document in the first 20": [
                round(100 * float((x == 0).mean()), 1) for x in (old, new)
            ],
            "seconds per search, average and longest": [
                round(float(f([s["seconds"] for s in some])), 1) for f in (np.mean, np.max)
            ],
        }

        # 4. Within the first 100, only searches with both kinds of documents
        both = [s for s in some if 0 < s["right"].sum() < 100]
        parts = {
            "today": lambda s: -now,
            "the model": lambda s: s["sure"],
            "mixed": lambda s: -np.argsort(s["order"]),
        }
        lines = {n: [separates(f(s)[s["right"]], f(s)[~s["right"]]) for s in both] for n, f in parts.items()}
        out[kind]["4. correct above wrong within the first 100"] = {n: interval(v) for n, v in lines.items()}
        yes = {
            n: np.concatenate([np.exp(s["sure"][m(s)]) for s in some])
            for n, m in (("correct", lambda s: s["right"]), ("wrong", lambda s: ~s["right"]))
        }
        out[kind]["4. the model says yes to"] = {
            n: round(100 * float((v > 0.5).mean()), 1) for n, v in yes.items()
        }
        out[kind]["4. yes per search among the first 100, median"] = float(
            np.median([(np.exp(s["sure"]) > 0.5).sum() for s in some])
        )
        out[kind]["6. gain by the weight of the model's place"] = {
            w: interval([recall(s, mixed(s["sure"], w)) - recall(s, now) for s in some])
            for w in (n / 10 for n in range(1, 10))
        }

    # 3. Which correct documents move, on AND
    moves, some = defaultdict(lambda: np.zeros(4, int)), [s for s in searches if s["type"] == "AND"]
    apart = defaultdict(list)
    for s in some:
        place = np.argsort(s["order"])
        full = s["says"].all(1)
        for name, group in (("says every condition", full), ("leaves something unsaid", ~full)):
            for label, those in (("correct", s["right"]), ("wrong", ~s["right"])):
                a, b = now[group & those] < FIRST, place[group & those] < FIRST
                moves[f"{label}, {name}"] += [len(a), a.sum(), (b & ~a).sum(), (a & ~b).sum()]
            if (group & s["right"]).any() and (~s["right"]).any():
                for way, value in (("today", -now), ("the model", s["sure"])):
                    apart[f"{name}, {way}"].append(separates(value[group & s["right"]], value[~s["right"]]))
    names = ("in the first 100", "in the first 20 today", "moved in", "moved out")
    out["AND"]["3. documents"] = {k: dict(zip(names, v.tolist())) for k, v in moves.items()}
    out["AND"]["3. correct above wrong within the first 100"] = {k: interval(v) for k, v in apart.items()}

    # 5. NOT: wrong documents that say the unwanted part, against wrong ones that don't
    unwanted = defaultdict(list)
    for s in (s for s in searches if s["type"] == "NOT"):
        says_it = s["says"][:, -1]
        for name, these in (
            ("wrong ones that say the unwanted part", ~s["right"] & says_it),
            ("wrong ones that don't", ~s["right"] & ~says_it),
        ):
            if these.any() and s["right"].any():
                for way, value in (("today", -now), ("the model", s["sure"])):
                    unwanted[f"correct above {name}, {way}"].append(
                        separates(value[s["right"]], value[these])
                    )
    out["NOT"]["5. the unwanted part"] = {k: [len(v), *interval(v)] for k, v in unwanted.items()}
    rises = {
        "says it": [],
        "doesn't": [],
    }  # the model against today, only searches with both kinds of wrong documents
    for s in (s for s in searches if s["type"] == "NOT" and s["right"].any()):
        says_it = s["says"][:, -1]
        groups = {"says it": ~s["right"] & says_it, "doesn't": ~s["right"] & ~says_it}
        if all(g.any() for g in groups.values()):
            for name, these in groups.items():
                by = [separates(v[s["right"]], v[these]) for v in (s["sure"], -now)]
                rises[name].append(by[0] - by[1])
    out["NOT"]["5. what the model adds to today, in the same searches"] = {
        "searches": len(rises["says it"]),
        "against wrong ones that say the unwanted part": interval(rises["says it"]),
        "against wrong ones that don't": interval(rises["doesn't"]),
        "difference": interval(np.array(rises["says it"]) - np.array(rises["doesn't"])),
    }

    # 1. Step 1 again
    a, b = [], []
    tasks = {t["query"]: t for t in e._tasks()["know"]}
    single = {}
    for line in (e.runs / "Y-know-small-full_partial.jsonl").read_text().splitlines():
        r = json.loads(line)
        single[r["query"]] = {d: sum(x["yes"]) for d, x in zip(r["docs"], r["scores"])}
    for line in (e.runs / "Z-whole_partial.jsonl").read_text().splitlines():
        r = json.loads(line)
        t, sure = tasks[r["query"]], dict(zip(r["docs"], r["scores"]["sure"]))
        for scores, into in ((sure, a), (single[r["query"]], b)):
            into.append(separates([scores[d] for d in t["correct"]], [scores[d] for d in t["wrong"]]))
    out["1. step 1 again"] = {
        "searches": len(a),
        "whole search": interval(a),
        "single conditions": interval(b),
        "change": interval(np.array(a) - np.array(b)),
    }
    seconds = json.loads((e.runs / "Z-seconds.json").read_text())
    out["GPU-hours"] = round(sum(seconds.values()) / 3600, 2)
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
