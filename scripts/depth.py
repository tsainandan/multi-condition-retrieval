"""Check the stop rule's top-1,000 limit: how deep does each condition rank the correct documents?

uv run python scripts/depth.py runs/full
"""

import json
import statistics
import sys
from pathlib import Path

from mcr.data import gold_numbers, load_queries
from mcr.diagnose import in_every_list, recoverable_by_depth, worst_ranks
from mcr.embed import load_index
from mcr.metrics import bootstrap_ci
from mcr.models import Embedder
from mcr.runs import load_run
from mcr.search import best_piece_scores

DEPTHS = (1000, 3000, 10000, 30000)
DEVICE = "cuda"


def main():
    folder = Path(sys.argv[1])
    setup = json.loads((folder / "setup.json").read_text())
    config, titles = setup["config"], setup["titles"]
    strongest = json.loads((Path("results") / f"{folder.name}-stop-rule.json").read_text())[
        "strongest baseline"
    ]
    baseline = load_run(folder / f"{strongest}.npz")
    number = {title: i for i, title in enumerate(titles)}
    wanted = set(setup["queries"])
    queries = [
        q for q in load_queries(config["quest_dir"], "dev") if q.id in wanted and q.type.startswith("AND")
    ]
    settings = config["indexes"]["whole"]  # the three main-model indexes embed queries the same way
    embedder = Embedder(**config["models"][settings["model"]], device=DEVICE)
    conditions = [embedder.query(condition) for q in queries for condition in q.conditions]
    vectors = embedder.encode(conditions, settings["max_tokens"], settings["token_budget"])
    del embedder

    report = {"baseline": strongest, "depths": DEPTHS}
    for name in ("whole", "chunks", "sentences"):
        pieces, doc_of_piece = load_index(Path("indexes") / config["name"] / name)
        scores = best_piece_scores(vectors, pieces, doc_of_piece, len(titles), config["search_block"], DEVICE)
        shares, all_ranks, alone, sizes, row = [], [], [], [], 0
        for q in queries:
            gold = sorted(gold_numbers(q.gold, number))
            own = scores[row : row + len(q.conditions)]
            row += len(q.conditions)
            ranks = dict(zip(gold, worst_ranks(own, gold)))
            for condition in own:  # how much one condition finds without the others
                single = dict(zip(gold, worst_ranks(condition[None], gold)))
                alone.append(recoverable_by_depth(single, set(), DEPTHS))
            sizes.append([in_every_list(own, depth) for depth in DEPTHS])
            shares.append(recoverable_by_depth(ranks, set(baseline[q.id][:100]), DEPTHS))
            all_ranks += ranks.values()
        del scores
        report[name] = {
            "recoverable recall": [bootstrap_ci(list(column), config["seed"]) for column in zip(*shares)],
            "one condition alone finds": [statistics.mean(column) for column in zip(*alone)],
            "median documents in every condition's list": [statistics.median(c) for c in zip(*sizes)],
            "median worst rank of a correct document": statistics.median(all_ranks),
        }
    print(json.dumps(report, indent=2))
    (Path("results") / f"{folder.name}-depth.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
