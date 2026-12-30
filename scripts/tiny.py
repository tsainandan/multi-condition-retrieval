"""PLAN-11.md: does a tiny model that stores facts beat one that stores words?

uv run python scripts/tiny.py --small        (every design on 300 books, and the two checks, about 3 minutes)
uv run python scripts/tiny.py --difficulty   (today's way on practice searches)
uv run python scripts/tiny.py --train        (ten models, three times each, resumable)
uv run python scripts/tiny.py --look         (what the 12 vectors of a book respond to)
uv run python scripts/tiny.py --report       (the scores and the rules)
"""

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch

from mcr.config import load_config
from mcr.metrics import bootstrap_ci, paired_diff_ci
from mcr.process import in_own_process
from mcr.report import facts_win, no_harm
from mcr.tiny import DESIGNS, LESSONS, Tiny, learn, read_scores, single_facts, to_numbers
from mcr.world import FACTS, asked, found_share, make_books, make_searches, quiet_share, right_books

DEVICE = "cuda"
GROUPS = {"ONE": "one", "AND": "and", "OR": "or", "NOT": "not"}


def make_world(config, setting, folder):
    """Books and searches for training, practice and testing. Practice and test searches never appear in training."""
    path = folder / f"world-{setting['number']}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    seed, counts = config["seed"], config["searches"]
    books = {
        name: make_books(count, seed + n, setting) for n, (name, count) in enumerate(config["books"].items())
    }
    limits = {"most": 0.3} if config["books"]["train"] < 1000 else {}
    test = make_searches(books["test"], counts["test"], seed, **limits)
    test += make_searches(books["test"], counts["unseen"], seed + 1, unseen=True, **limits)
    practice = make_searches(books["practice"], counts["practice"], seed + 2, {s.key for s in test}, **limits)
    # A single condition can't be new, and there are few pairs for OR, so those may come back in other words.
    kept_out = {search.key for search in test + practice if search.type != "ONE"}
    train = make_searches(books["train"], counts["train"], seed + 3, kept_out, repeats=True, **limits)
    found = {"books": books, "searches": {"train": train, "practice": practice, "test": test}}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(found))
    return found


def score(scores, searches, books, unseen_from):
    """Per search: its group, the share found, and the share of quiet right books found."""
    rows = []
    for number, (search, own) in enumerate(zip(searches, scores, strict=True)):
        right = right_books(search, books.has)
        quiet = books.quiet[:, list(search.wanted)].any(1)
        group = "unseen" if number >= unseen_from else GROUPS[search.type]
        counts = group in ("and", "not")
        rows.append([group, found_share(own, right), quiet_share(own, right, quiet) if counts else None])
    return [
        [group, found, None if quiet is None or np.isnan(quiet) else quiet] for group, found, quiet in rows
    ]


def run(config, setting, name, repeat, part, path, shuffled=False):
    """Train one model and score it on the `part` searches. Runs in its own process."""
    torch.set_float32_matmul_precision("high")
    world = make_world(config, setting, path.parent)
    train, books = world["books"]["train"], world["books"][part]
    has = None
    if shuffled:  # the texts no longer say anything about the answers
        has = train.has[np.random.default_rng(1).permutation(len(train.has))]
        order = np.random.default_rng(2).permutation(len(books.has))
        books.has, books.quiet = books.has[order], books.quiet[order]
    first = None
    if name == "reader":  # it starts from today's way, trained with the same setting and repeat
        first = torch.load(path.with_name(path.name.replace("reader", config["today"])).with_suffix(".pt"))
    start = time.time()
    model, losses = learn(
        DESIGNS[name],
        config["model"],
        config["training"],
        train,
        world["searches"]["train"],
        repeat,
        DEVICE,
        has,
        first,
    )
    trained = time.time() - start
    searches = world["searches"][part]
    scores = read_scores(model, to_numbers([s.text for s in searches]), to_numbers(books.texts), DEVICE)
    unseen_from = sum(config["searches"]["test"].values()) if part == "test" else len(searches)
    rows = score(scores, searches, books, unseen_from)
    every = [float(np.mean(losses[at : at + 100])) for at in range(0, len(losses), max(1, len(losses) // 20))]
    torch.save(model.state_dict(), path.with_suffix(".pt"))
    path.write_text(
        json.dumps(
            {"design": name, "repeat": repeat, "setting": setting, "part": part, "loss": every, "rows": rows}
            | {"numbers in the model": sum(p.numel() for p in model.parameters())}
            | {"seconds of training": round(trained), "seconds": round(time.time() - start)}
        )
    )


def once(config, setting, name, repeat, part, path, shuffled=False):
    if not path.exists():
        in_own_process(run, config, setting, name, repeat, part, path, shuffled)
    return json.loads(path.read_text())


def means(rows):
    """The average score of each group, and of the quiet right books."""
    groups = dict.fromkeys(row[0] for row in rows)
    out = {group: float(np.mean([found for own, found, _ in rows if own == group])) for group in groups}
    return out | {"quiet": float(np.mean([quiet for _, _, quiet in rows if quiet is not None]))}


def show(name, result):
    text = "  ".join(f"{group} {value:5.1%}" for group, value in means(result["rows"]).items())
    print(f"{name:26s} {text}  loss {result['loss'][0]:.2f} to {result['loss'][-1]:.2f}", end="  ")
    print(f"{result['seconds of training']} s of training, {result['seconds']} s in all", flush=True)


def small(full, folder):
    """Every design on 300 books. Then the two checks: knowing every fact scores 100%, shuffled answers score chance."""
    config = full | full["small"] | {"training": full["training"] | {"steps": full["small"]["steps"]}}
    setting = config["difficulty"]["settings"][-1]
    world = make_world(config, setting, folder / "small")
    books, searches = world["books"]["test"], world["searches"]["test"]
    knows = np.array([right_books(search, books.has) for search in searches], dtype=np.float32)
    perfect = score(knows, searches, books, len(searches))
    print("a search that knows every fact:", means(perfect))
    assert all(found == 1 and quiet in (None, 1) for _, found, quiet in perfect)
    for name in DESIGNS:
        own = config | {"model": config["model"] | setting.get("model", {})}
        show(name, once(own, setting, name, 1, "test", folder / "small" / f"{name}.json"))
    # The shuffled check needs more searches to mean something, so it uses the full world and the practice searches.
    world = make_world(full, setting, folder)
    right = np.array([right_books(s, world["books"]["practice"].has) for s in world["searches"]["practice"]])
    print(f"shuffled answers, by chance: {right.mean():.2%}")
    config = full | {"training": full["training"] | {"steps": full["small"]["shuffled_steps"]}}
    config |= {"model": config["model"] | setting.get("model", {})}
    for name in (config["today"], config["idea"]):
        result = once(config, setting, name, 1, "practice", folder / f"shuffled-{name}.json", True)
        average, low, high = bootstrap_ci([row[1] for row in result["rows"]], 0)
        print(f"   {name}: {average:.2%} ({low:.2%} to {high:.2%})")


def facts_alone(config, setting, name, folder, path):
    """How well a trained model finds the practice books of a single fact, for each kind of fact."""
    books = make_world(config, setting, folder)["books"]["practice"]
    model = Tiny(DESIGNS[name], config["model"]).to(DEVICE)
    model.load_state_dict(torch.load(path))
    asks = to_numbers([f"books {asked(number)}" for number in LESSONS])
    return single_facts(read_scores(model, asks, to_numbers(books.texts), DEVICE), books.has)


def difficulty(config, folder):
    """The first setting in which today's way knows the single facts, but is neither too good nor too bad.

    Tries 1 to 5 also needed a reader that is 15 points better (PLAN-11.md, sections 11 and 12).
    """
    rule, name = config["difficulty"], config["today"]
    for setting in rule["settings"]:
        number = setting["number"]
        if number < rule["first"]:
            continue
        print(f"setting {number}: {setting}")
        own = config | {key: config[key] | setting.get(key, {}) for key in ("model", "training")}
        path = folder / f"practice-{number}-{name}.json"
        result = once(own, setting, name, 1, "practice", path)
        show(name, result)
        alone = facts_alone(own, setting, name, folder, path.with_suffix(".pt"))
        print("   one fact alone:", "  ".join(f"{kind} {found:.1%}" for kind, found in alone.items()))
        today = means(result["rows"])
        if min(alone.values()) >= rule["facts"] and all(
            rule["low"] <= today[key] <= rule["high"] for key in ("not", "quiet")
        ):
            print("this setting fits")
            (folder / "setting.json").write_text(json.dumps(setting))
            return
    print("no setting fits so far")


def chosen(config, folder):
    setting = json.loads((folder / "setting.json").read_text())
    return config | {key: config[key] | setting.get(key, {}) for key in ("model", "training")}, setting


def train(config, folder):
    config, setting = chosen(config, folder)
    for repeat in config["repeats"]:
        for name in DESIGNS:
            show(
                f"{repeat} {name}",
                once(config, setting, name, repeat, "test", folder / f"{name}-{repeat}.json"),
            )


def report(config, folder):
    config, setting = chosen(config, folder)
    results = {
        name: [json.loads((folder / f"{name}-{repeat}.json").read_text()) for repeat in config["repeats"]]
        for name in DESIGNS
    }
    groups = [row[0] for row in results[config["today"]][0]["rows"]]

    def values(name, key, repeat=None):
        """One value per search: the average of the repeats, or that of a single repeat."""
        picked = results[name] if repeat is None else [results[name][repeat]]
        column = 2 if key == "quiet" else 1
        rows = [
            [
                row[column]
                for row in result["rows"]
                if (row[2] is not None if key == "quiet" else row[0] == key)
            ]
            for result in picked
        ]
        return np.mean(rows, 0)

    keys = [*dict.fromkeys(groups), "quiet"]
    scores = {name: {key: bootstrap_ci(values(name, key), 0) for key in keys} for name in DESIGNS}
    by_words = [name for name, design in DESIGNS.items() if design.stores == "words"]
    opponent = max(by_words, key=lambda name: scores[name]["not"][0] + scores[name]["quiet"][0])

    def gains(name, other):
        return {key: paired_diff_ci(values(name, key), values(other, key), 0) for key in keys}

    idea, today = config["idea"], config["today"]
    against = gains(idea, opponent)
    ahead = {
        key: [
            bool(values(idea, key, n).mean() > values(opponent, key, n).mean())
            for n in range(len(config["repeats"]))
        ]
        for key in ("not", "quiet")
    }
    out = {
        "setting": setting,
        "searches": {key: len(values(today, key)) for key in keys},
        "scores": scores,
        "each repeat": {
            name: {
                key: [float(values(name, key, n).mean()) for n in range(len(config["repeats"]))]
                for key in keys
            }
            for name in DESIGNS
        },
        "opponent": opponent,
        "idea minus opponent": against,
        "ahead in each repeat": ahead,
        "rule 1": facts_win({key: against[key] for key in ("not", "quiet")}, ahead, config["margin"]),
        "rule 2": no_harm({key: against[key] for key in ("one", "and", "or", "unseen")}, config["harm"]),
        "minus today's way": {name: gains(name, today) for name in DESIGNS if name != today},
        # The third line of the plan's table: do the new scoring or the lessons help models that store words?
        "helps words": {
            name: facts_win({key: gains(name, today)[key] for key in ("not", "quiet")}, {}, config["margin"])
            for name in by_words
            if name != today
        },
        "GPU-hours": sum(result["seconds"] for own in results.values() for result in own) / 3600,
    }
    Path("results/tiny.json").write_text(json.dumps(out, indent=1))
    for name in DESIGNS:
        print(f"{name:26s} " + "  ".join(f"{key} {scores[name][key][0]:5.1%}" for key in keys))
    print("the opponent:", opponent)
    for key, (gain, low, high) in against.items():
        print(f"   {key:7s} {100 * gain:+5.1f} ({100 * low:+.1f} to {100 * high:+.1f})")
    print("ahead in each repeat:", ahead)
    print("helps models that store words:", out["helps words"])
    print("rule 1:", out["rule 1"], " rule 2:", out["rule 2"], f" GPU-hours: {out['GPU-hours']:.1f}")


@torch.inference_mode()
def look(config, folder):
    """What the vectors of a book respond to, for the full idea."""
    config, setting = chosen(config, folder)
    books = make_world(config, setting, folder)["books"]["test"]
    phrases = to_numbers([f"books {asked(number)}" for number in LESSONS]).to(DEVICE)
    has, kinds = books.has[:, LESSONS], [FACTS[number][0] for number in LESSONS]
    out = {}
    for repeat in config["repeats"]:
        model = Tiny(DESIGNS[config["idea"]], config["model"]).to(DEVICE).eval()
        model.load_state_dict(torch.load(folder / f"{config['idea']}-{repeat}.pt"))
        query = model.ask(phrases)
        strongest = query["used"].argmax(1)  # each fact asks with its strongest condition
        asks = query["vectors"][torch.arange(len(LESSONS)), strongest]
        stored = torch.cat([model.store(part)[0] for part in to_numbers(books.texts).to(DEVICE).split(512)])
        near = torch.einsum("nvd,fd->nvf", stored, asks).cpu().numpy()  # books x vectors x facts
        limit = float(model.limit)
        best, holds = near.argmax(2), near.max(2) > limit
        true = np.take_along_axis(has, best, 1)
        found = near.max(1) > limit  # books x facts
        table = {}
        for slot in range(stored.shape[1]):
            held = [kinds[n] for n in best[holds[:, slot], slot]]
            table[f"vector {slot + 1}"] = {"holds a fact": float(holds[:, slot].mean())} | {
                kind: held.count(kind) / max(1, len(held)) for kind in dict.fromkeys(kinds)
            }
        out[repeat] = {
            "vectors that hold a fact, per book": float(holds.sum(1).mean()),
            "of those, the fact is true": float(true[holds].mean()),
            "true facts found": float(found[has].mean()),
            "quiet true facts found": float(found[books.quiet[:, LESSONS]].mean()),
            "misleading facts believed": float(found[books.misleading[:, LESSONS]].mean()),
            "what each vector holds": table,
        }
        print(
            f"repeat {repeat}:", {key: round(v, 3) for key, v in out[repeat].items() if isinstance(v, float)}
        )
        for name, row in table.items():
            print(f"   {name:10s} " + "  ".join(f"{key} {value:4.0%}" for key, value in row.items()))
        if repeat == config["repeats"][0]:
            for book in range(4):
                print("\n" + books.texts[book])
                for slot in np.flatnonzero(holds[book]):
                    right = "true" if has[book, best[book, slot]] else "WRONG"
                    print(f"   vector {slot + 1:2d}: {asked(LESSONS[best[book, slot]])} ({right})")
    Path("results/tiny-look.json").write_text(json.dumps(out, indent=1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/tiny.yaml")
    steps = {"small": small, "difficulty": difficulty, "train": train, "look": look, "report": report}
    for name in steps:
        parser.add_argument(f"--{name}", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    for name, step in steps.items():
        if getattr(args, name):
            step(config, Path(config["folder"]))


if __name__ == "__main__":
    main()
