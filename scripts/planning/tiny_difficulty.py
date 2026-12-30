"""Collect the seven difficulty tries of PLAN-11.md and see what the models get wrong.

uv run python scripts/planning/tiny_difficulty.py      (after tiny.py --difficulty, about a minute)

Tries 1 to 3 used an earlier version of the made-up world. Their saved scores are only read here.
"""

import json
import pickle
from pathlib import Path

import numpy as np
import torch
import yaml

from mcr.tiny import DESIGNS, LESSONS, Tiny, read_scores, to_numbers
from mcr.world import FACTS, OF_KIND, Books, asked, right_books

RUNS = Path("runs/tiny")
EARLIER = RUNS / "earlier"
WORLDS = {
    1: EARLIER / "world-6-0.5-20000.pkl",
    2: EARLIER / "world-6-0.5-20000.pkl",
    3: EARLIER / "world-6-0.5-0.5-20000.pkl",
    4: RUNS / "world-4.pkl",
    5: RUNS / "world-5.pkl",
    6: RUNS / "world-6.pkl",
    7: RUNS / "world-7.pkl",
}
CHANGES = {
    1: "first version",
    2: "each condition broken equally often in the wrong training books",
    3: "half of the sentences twisted; the reranker's borrowed part learns slower",
    4: "same word for gender in searches and texts, never unwanted; 8 numbers per vector; no twisted sentences",
    5: "5 numbers per vector",
    6: "7 numbers per vector",
    7: "8 numbers per vector, a fifth of the sentences twisted, one misleading sentence and the filler dropped",
}
GENDER = set(OF_KIND["author"])


def share(values):
    values = [value for value in values if value is not None]
    return round(100 * float(np.mean(values)), 1) if values else None


def scores(rows, searches):
    asks_gender = [bool(GENDER & set(search.wanted + search.unwanted)) for search in searches]
    found = {"quiet": share([row[2] for row in rows])}
    for group in ("and", "not"):
        found[group] = share([row[1] for row in rows if row[0] == group])
        own = [
            row[1] for row, gender in zip(rows, asks_gender, strict=True) if row[0] == group and not gender
        ]
        found[f"{group}, gender not asked"] = share(own)
    return found


def one_fact(path, design, size, books):
    """How many of the right books a search for a single fact finds, for each fact."""
    model = Tiny(DESIGNS[design], size).cuda()
    model.load_state_dict(torch.load(path))
    model.eval()
    asks = [f"books {asked(fact)}" for fact in LESSONS]
    result = {}
    for fact, values in zip(
        LESSONS, read_scores(model, to_numbers(asks), to_numbers(books.texts), "cuda"), strict=True
    ):
        right = books.has[:, fact]
        if right.sum() >= 3:
            result[FACTS[fact][1]] = float(right[np.argsort(-values)[: right.sum()]].mean())
    return result


def by_kind(alone):
    kinds = {FACTS[fact][1]: FACTS[fact][0] for fact in LESSONS}
    return {
        kind: share([found for name, found in alone.items() if kinds[name] == kind])
        for kind in dict.fromkeys(kinds.values())
    }


def wrong_books(path, size, world):
    """Of the wrong books that today's way shows on NOT searches: the shares with each kind of mistake."""
    books = world["books"]["practice"]
    searches = [search for search in world["searches"]["practice"] if search.type == "NOT"]
    model = Tiny(DESIGNS["words"], size).cuda()
    model.load_state_dict(torch.load(path))
    model.eval()
    asks = to_numbers([search.text for search in searches])
    mistakes = []
    for search, values in zip(
        searches, read_scores(model, asks, to_numbers(books.texts), "cuda"), strict=True
    ):
        right = right_books(search, books.has)
        first = np.argsort(-values, kind="stable")[: right.sum()]
        wrong = books.has[first[~right[first]]]
        if len(wrong):
            unwanted = wrong[:, list(search.unwanted)].any(1).mean()
            mistakes.append((unwanted, (~wrong[:, list(search.wanted)]).any(1).mean()))
    unwanted, missed = np.array(mistakes).T
    return {"has the unwanted fact": share(unwanted), "misses a wanted fact": share(missed)}


def main():
    config = yaml.safe_load(Path("configs/tiny.yaml").read_text())
    torch.set_float32_matmul_precision("high")
    report = {"tries": {}, "one fact alone": {}}
    kept = {}
    for number, world in WORLDS.items():
        searches = pickle.loads(world.read_bytes())["searches"]["practice"]
        report["tries"][number] = {"change": CHANGES[number]}
        for design in ("words", "reader"):
            path = world.parent / f"practice-{number}-{design}.json"
            if not path.exists():
                continue  # today's way alone already ruled the setting out
            run = json.loads(path.read_text())
            kept[number, design] = run["rows"]
            own = scores(run["rows"], searches) | {"seconds": run["seconds"]}
            report["tries"][number][design] = own
            print(number, design, own)

    # Tries 1 and 2 used the same books and searches, and differ only in how wrong training books were picked.
    rng = np.random.default_rng(config["seed"])
    for group in ("and", "not"):
        before, after = (
            np.array([row[1] for row in kept[number, "words"] if row[0] == group], dtype=float)
            for number in (1, 2)
        )
        gain = 100 * (after - before)
        means = rng.choice(gain, (10000, len(gain))).mean(1)
        own = [round(float(value), 1) for value in (gain.mean(), *np.percentile(means, [2.5, 97.5]))]
        report[f"gain of today's way from try 1 to 2, {group}"] = own
        print("try 1 to 2, today's way:", group, own)

    world = pickle.loads(WORLDS[5].read_bytes())
    books = Books(*(part[:1000] for part in vars(world["books"]["practice"]).values()))
    size = config["model"] | {"vectors": 5}
    alone = {
        design: one_fact(RUNS / f"practice-5-{design}.pt", design, size, books)
        for design in ("words", "reader")
    }
    alike = np.corrcoef([list(alone["words"].values()), list(alone["reader"].values())])[0, 1]
    report["one fact alone"] = alone | {"correlation": round(float(alike), 2)}
    print(
        "try 5, fact by fact, correlation of today's way and the reranker:",
        report["one fact alone"]["correlation"],
    )
    print("missed by both:", [name for name in alone["words"] if max(alone[d][name] for d in alone) < 0.6])
    for number, vectors in ((4, 8), (6, 7), (7, 8)):
        world_now = pickle.loads(WORLDS[number].read_bytes())
        part = Books(*(part[:1000] for part in vars(world_now["books"]["practice"]).values()))
        size, path = config["model"] | {"vectors": vectors}, RUNS / f"practice-{number}-words.pt"
        own = report["tries"][number]["words"]
        own["one fact alone, by kind"] = by_kind(one_fact(path, "words", size, part))
        own["wrong books on NOT searches"] = wrong_books(path, size, world_now)
        print(number, own["one fact alone, by kind"], own["wrong books on NOT searches"])
    Path("results/plan11-difficulty.json").write_text(json.dumps(report, indent=1) + "\n")

    lines = [
        "# 20 books and 20 searches from the made-up world",
        "",
        "From the fifth difficulty try of PLAN-11.md.",
    ]
    lines += ["Everything here is made up by `src/mcr/world.py`.", "", "## Books", ""]
    names = lambda own: ", ".join(FACTS[fact][1] for fact in np.flatnonzero(own)) or "none"
    for i in range(20):
        lines += [f"{i + 1}. {books.texts[i]}", ""]
        lines += [
            f"   - True: {names(books.has[i])}",
            f"   - Of these, only hinted at: {names(books.quiet[i])}",
        ]
        lines += [f"   - Mentioned but not true: {names(books.misleading[i])}", ""]
    lines += ["## Searches", ""]
    practice = world["searches"]["practice"]
    chosen = [s for s in practice if s.type == "AND"][:10] + [s for s in practice if s.type == "NOT"][:10]
    lines += [f"{i + 1}. ({search.type}) {search.text}" for i, search in enumerate(chosen)]
    Path("results/plan11-examples.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
