"""Are documents missed because they don't say a condition? (PLAN-16.md)

uv run python scripts/planning/cause.py      (about 4 minutes, needs the GPU)

Documents that say every condition are found far more often. That alone doesn't show why: they may simply be easier.
So this changes the texts of correct documents and looks what happens to their places in the results.

- hide: take documents that say every condition, and delete the words that say them.
- hide others: delete as many other words from the same documents, to see what any damage does.
- write: take documents that leave a condition unsaid, and write that condition after the title.
- write another: write a condition of another search there instead.

Only correct documents are changed, so "write" uses the correct answers. It is no search method: it shows the most that
could be gained if every document said what it leaves unsaid. AND searches and single conditions, word-level search
of test J alone, without the reranker.
"""

import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, "scripts/planning")

from reader import ReaderExperiment
from run import DEVICE
from unsaid import full_text, said, stem, telling

from mcr.config import load_config
from mcr.metrics import paired_diff_ci
from mcr.models import WordEmbedder
from mcr.process import in_own_process
from mcr.reader import pad
from mcr.runs import load_scores

OUT, SEED, TOP = Path("results/plan16-cause.json"), 0, 100


def without(text, stems):
    """The text after the title loses every word with one of these stems, and so does the title."""
    return re.sub(r"[A-Za-z0-9]+", lambda w: "" if stem(w.group().lower()) in stems else w.group(), text)


def written(text, conditions):
    title, rest = text.split("\n", 1)
    return f"{title}\n{'. '.join(conditions)}.\n{rest}"


def place(scores, doc, score):
    """How many other documents are above this one."""
    return sum(s > score for d, s in scores.items() if d != doc)


def measure(part):
    e = ReaderExperiment(load_config("configs/reader.yaml"), False)
    rng, embedder = np.random.default_rng([SEED, part]), WordEmbedder(**e._searcher(part)[0], device=DEVICE)
    limits, stored = e.config["indexes"]["words"], load_scores(e.path("J-trained"))
    queries = [q for q in e.split(part)[2] if q.type.startswith(("AND", "ONE"))]
    every = sorted({c for q in queries for c in q.conditions})
    jobs = []  # search, document, change, text
    for i, q in enumerate(queries):
        needs = {c: telling(c) for c in q.conditions}
        asked = frozenset().union(*needs.values()) | telling(q.text)
        for doc in e.numbers(q):
            text = full_text(e.documents, doc)
            end = max(end for _, end in embedder.places(text, "document", limits["max_tokens"]))
            words = said(text[:end])
            missing = [c for c, need in needs.items() if not need <= words]
            jobs.append((i, doc, "as it is", text, len(missing)))
            if missing:
                other = rng.choice([c for c in every if c not in q.conditions], len(missing), replace=False)
                jobs.append((i, doc, "write", written(text, missing), len(missing)))
                jobs.append((i, doc, "write another", written(text, other), len(missing)))
            else:
                others = sorted(w for w in words - asked if len(w) > 3)
                some = set(rng.permutation(others)[: len(asked & words)])
                jobs.append((i, doc, "hide", without(text, asked), 0))
                jobs.append((i, doc, "hide others", without(text, some), 0))
    print(f"part {part}: {len(queries)} searches, {len(jobs)} texts", flush=True)
    search, scores = embedder.queries([q.text for q in queries]), []
    for first in range(0, len(jobs), 1000):
        some = jobs[first : first + 1000]
        vectors = embedder.documents(
            [job[3] for job in some], limits["max_tokens"], limits["texts_per_batch"]
        )
        for a in range(0, len(some), 100):
            docs, real = pad(vectors[a : a + 100], DEVICE)
            asks, asking = pad([search[job[0]] for job in some[a : a + 100]], DEVICE)
            best = (asks.float() @ docs.float().transpose(1, 2)).masked_fill(~real[:, None], -9).amax(-1)
            scores += (best * asking).sum(1).tolist()
    rows = [
        {
            "query": queries[i].id,
            "type": queries[i].type,
            "doc": int(doc),
            "change": change,
            "unsaid": unsaid,
            "score": score,
            "stored": stored[queries[i].id].get(doc),
            "above": place(stored[queries[i].id], doc, score),
        }
        for (i, doc, change, _, unsaid), score in zip(jobs, scores)
    ]
    Path(f"runs/full/cause-{part}.json").write_text(json.dumps(rows))


def report():
    rows = [row for part in range(3) for row in json.loads(Path(f"runs/full/cause-{part}.json").read_text())]
    same = [
        abs(r["score"] - r["stored"]) for r in rows if r["change"] == "as it is" and r["stored"] is not None
    ]
    print(f"unchanged texts: scores differ by {np.mean(same):.4f} on average, at most {max(same):.3f}")
    kinds, all_scores = defaultdict(dict), load_scores("runs/full/J-trained.npz")
    for r in rows:
        kinds[r["query"], r["doc"]][r["change"]] = r
    out = {
        "found in the first 100, one document changed at a time": {},
        "recall@100, all changed at once": {},
    }
    for type in ("AND", "AND-2", "AND-3", "ONE"):
        own = [k for k in kinds.values() if k["as it is"]["type"].startswith(type)]
        for name, low, high, changes in (
            ("says everything", 0, 0, ("as it is", "hide others", "hide")),
            ("one unsaid", 1, 1, ("as it is", "write another", "write")),
            ("two or more unsaid", 2, 9, ("as it is", "write another", "write")),
        ):
            some = [k for k in own if low <= k["as it is"]["unsaid"] <= high]
            if some:
                row = {
                    c: round(100 * float(np.mean([k[c]["above"] < TOP for k in some])), 1) for c in changes
                }
                out["found in the first 100, one document changed at a time"][f"{type}, {name}"] = row
                print(f"{type:6s}{name:20s}{len(some):6d}", row)
        by_query = defaultdict(dict)
        for (query, doc), k in kinds.items():
            if k["as it is"]["type"].startswith(type):
                by_query[query][doc] = k
        found = defaultdict(list)
        for query, docs in by_query.items():
            for change in ("as it is", "hide", "write", "write another"):
                scores = all_scores[query] | {
                    d: k.get(change, k["as it is"])["score"] for d, k in docs.items()
                }
                first = sorted(scores, key=lambda d: -scores[d])[:TOP]
                found[change].append(len(docs.keys() & set(first)) / len(docs))
        row = {}
        for change, recall in found.items():
            gain = paired_diff_ci(recall, found["as it is"], SEED)
            row[change] = [round(100 * float(x), 1) for x in (np.mean(recall), *gain)]
        out["recall@100, all changed at once"][type] = row
        print(f"{type:6s}recall@100", row)
    OUT.write_text(json.dumps(out, indent=1) + "\n")


def main():
    assert without("Lily\nA plant of Kenya.", telling("Flora of Kenya")) == "Lily\nA plant of ."
    assert written("Lily\nA plant.", ["Flora of Kenya", "Trees"]) == "Lily\nFlora of Kenya. Trees.\nA plant."
    assert place({1: 3.0, 2: 2.0, 3: 1.0}, 2, 2.0) == 1 and place({1: 3.0, 2: 2.0}, 1, 1.0) == 1
    start = time.time()
    for part in range(3):
        in_own_process(measure, part)
        print(f"part {part} done, {time.time() - start:.0f} s", flush=True)
    report()
    print(f"{time.time() - start:.0f} seconds")


if __name__ == "__main__":
    main()
