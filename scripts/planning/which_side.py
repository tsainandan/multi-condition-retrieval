"""Which side did our training change? Query and document vectors, before and after, mixed in all four ways.

uv run python scripts/planning/which_side.py 30      (searches per part; after train.py, about 5 minutes)
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

from mcr.config import load_config
from mcr.data import load_queries
from mcr.fast import Vectors, compare
from mcr.models import WordEmbedder

dev = "cuda"
c = load_config("configs/full.yaml")["models"]["words"]
t0 = time.time()
P = Vectors.of_index("indexes/full/words")
rng = np.random.default_rng(0)
some = np.sort(rng.choice(len(P.count), 600, replace=False))
plain = WordEmbedder(c["name"], dev, c["revision"])
number = {}
for line in open("data/quest/documents.jsonl"):
    t = json.loads(line)["title"]
    number.setdefault(t, len(number))
dq = {q.id: q for q in load_queries("data/quest", "dev")}


def lists(n):
    z = np.load(f"runs/full/{n}.npz")
    return {str(q): i[i >= 0] for q, i in zip(z["queries"], z["ids"])}


D0, J = lists("D-words"), lists("J-trained")
rows = []
cosd = []
cosq = []
for p in range(3):
    T = Vectors.of_index(f"indexes/full/trained-{p}")
    m = WordEmbedder(json.load(open(f"indexes/full/trained-{p}/settings.json"))["model"]["name"], dev)
    same = [
        (a.astype(np.float32), b.astype(np.float32))
        for a, b in zip(P.read(some[p::3]), T.read(some[p::3]))
        if len(a) == len(b)
    ]
    cosd += [
        float(((a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)).mean())
        for a, b in same
    ]
    own = [str(q) for q in np.load(f"runs/full/Q-first-and-{p}.npz")["queries"]]
    rng2 = np.random.default_rng(p)
    own = [str(x) for x in rng2.permutation(own)[: int(sys.argv[1])]]
    for q in own:
        gold = {number[t] for t in dq[q].gold if t in number}
        ids = np.union1d(D0[q], J[q]).astype(np.int64)
        qa, qb = plain.queries([dq[q].text])[0], m.queries([dq[q].text])[0]
        cosq.append(
            float(np.mean((qa * qb).sum(1) / np.linalg.norm(qa, axis=1) / np.linalg.norm(qb, axis=1)))
        )
        r = {"q": q}
        for dn, V in (("old docs", P), ("new docs", T)):
            for qn, Q in (("old query", qa), ("new query", qb)):
                s = compare(Q, V, ids, dev)
                s[~np.isfinite(s)] = -1e9
                top = ids[np.argsort(-s, kind="stable")[:100]]
                r[f"{qn}, {dn}"] = len(gold & set(top.tolist())) / len(gold)
        rows.append(r)
    del m
    print("part", p, round(time.time() - t0), "s", flush=True)
print(
    "same word before and after, documents:",
    round(np.mean(cosd), 3),
    "lowest document",
    round(min(cosd), 3),
    "| queries:",
    round(np.mean(cosq), 3),
    "lowest",
    round(min(cosq), 3),
)
base = np.array([r["old query, old docs"] for r in rows])
b = rng.integers(0, len(rows), (4000, len(rows)))
for k in list(rows[0])[1:]:
    x = np.array([r[k] for r in rows])
    d = x - base
    print(
        f"{k}: {100 * x.mean():.1f}  {100 * d.mean():+.1f} ({100 * np.quantile(d[b].mean(1), 0.025):+.1f} to {100 * np.quantile(d[b].mean(1), 0.975):+.1f})"
    )
Path("results/plan11-which-side.json").write_text(
    json.dumps(
        {
            "queries": len(rows),
            "recall@100": {k: float(np.mean([r[k] for r in rows])) for k in list(rows[0])[1:]},
            "same word before and after": {
                "documents": float(np.mean(cosd)),
                "queries": float(np.mean(cosq)),
            },
        },
        indent=1,
    )
)
print(len(rows), "AND queries", round(time.time() - t0), "s")
