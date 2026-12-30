# ruff: noqa: B023  (each function is only called inside the loop step that makes it)
"""Do the stored vectors know which documents meet every condition? For AND queries, among the 1,000 documents that
trained LateOn finds. Half of the correct and half of the wrong documents teach an ideal query; the others test it.

uv run python scripts/planning/ideal_query.py 0 40      (part 0, 1 or 2; searches; after reranker.py, about 2 minutes)
uv run python scripts/planning/ideal_query.py sum       (the table, after all three parts)
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from mcr.data import load_queries
from mcr.fast import Vectors
from mcr.models import WordEmbedder

if sys.argv[1] == "sum":
    rows = [r for p in range(3) for r in json.load(open(f"runs/planning/probe-{p}.json"))]
    names = [n for n in rows[0] if n not in ("query", "conditions", "control", "golds")]

    def table(control):
        own = [r for r in rows if r["control"] == control]
        qs = sorted({r["query"] for r in own})
        return {
            n: np.array([np.mean([r[n] for r in own if r["query"] == q]) for q in qs])
            for n in names
            if n in own[0]
        }, len(qs)

    X, count = table(False)
    C, few = table(True)
    base = X["today: add up all words"]
    b = np.random.default_rng(1).integers(0, count, (4000, count))
    out = {
        "searches": count,
        "made-up answers": {n: float(v.mean()) for n, v in C.items()},
        "found in the top 10%": {},
    }
    for n, v in X.items():
        d = (v - base)[b].mean(1)
        out["found in the top 10%"][n] = {
            "score": float(v.mean()),
            "against today": [
                float((v - base).mean()),
                float(np.quantile(d, 0.025)),
                float(np.quantile(d, 0.975)),
            ],
        }
        print(
            f"{n:44s} {100 * v.mean():5.1f}  against today {100 * (v - base).mean():+5.1f} ({100 * np.quantile(d, 0.025):+.1f} to {100 * np.quantile(d, 0.975):+.1f})"
        )
    print(
        count, "searches; made-up answers on", few, {n: round(100 * float(v.mean()), 1) for n, v in C.items()}
    )
    Path("results/plan11-ideal-query.json").write_text(json.dumps(out, indent=1))
    sys.exit()
part = int(sys.argv[1])
take = int(sys.argv[2])
S = Path("runs/planning")
dev = "cuda"
torch.manual_seed(part)
number = {}
for line in open("data/quest/documents.jsonl"):
    t = json.loads(line)["title"]
    number.setdefault(t, len(number))
z = np.load(f"runs/full/J-part-{part}.npz")
lists = {str(q): i for q, i in zip(z["queries"], z["ids"])}
m = np.load("runs/full/M-reranked.npz")
read = {str(q): i[i >= 0].tolist() for q, i in zip(m["queries"], m["ids"])}
own = {str(q) for q in np.load(f"runs/full/Q-first-and-{part}.npz")["queries"]}
queries = []
for q in load_queries("data/quest", "dev"):
    if q.id in own and q.id in lists:
        gold = {number[t] for t in q.gold if t in number}
        if len(gold & set(lists[q.id].tolist())) >= 4:
            queries.append((q, gold))
np.random.default_rng(part).shuffle(queries)
total = len(queries)
queries = queries[:take]
index = f"indexes/full/trained-{part}"
model = WordEmbedder(json.load(open(index + "/settings.json"))["model"]["name"], dev)
V = Vectors.of_index(index)


def standard(s):
    return (s - s.mean(-1, keepdim=True)) / s.std(-1, keepdim=True).clamp(min=1e-6)


out = []
start = time.time()
for n, (q, gold) in enumerate(queries):
    ids = lists[q.id]
    ids = ids[ids >= 0]
    found = V.read(ids)
    k = len(ids)
    doc = torch.from_numpy(np.repeat(np.arange(k), [len(f) for f in found])).to(dev)
    D = torch.from_numpy(np.concatenate(found)).to(dev).float()
    y = torch.tensor([int(i) in gold for i in ids], device=dev)

    def match(Q, D=D, doc=doc):
        s = Q @ D.T
        return s.new_full((len(Q), k), -2.0).scatter_reduce(1, doc.expand(len(Q), -1), s, "amax")

    Q0 = torch.from_numpy(np.asarray(model.queries([q.text])[0], dtype=np.float32)).to(dev)
    M = match(Q0)
    C = torch.stack(
        [
            match(torch.from_numpy(np.asarray(v, dtype=np.float32)).to(dev)).sum(0)
            for v in model.queries(list(q.conditions))
        ]
    )
    place = {d: i for i, d in enumerate(read[q.id])}
    reader = torch.tensor([-place.get(int(i), 10**6) for i in ids], device=dev, dtype=torch.float)
    fixed = {
        "today: add up all words": M.sum(0),
        "weakest word counts most": -torch.logsumexp(-M * 10, 0),
        "whole + weakest condition": standard(M.sum(0)) + standard(standard(C).min(0).values),
        "trained reranker (reads the text)": reader,
    }
    rng = np.random.default_rng([7, n, part])
    fake = False
    for control in (False, True):
        good = y.nonzero()[:, 0].cpu().numpy()
        bad = (~y).nonzero()[:, 0].cpu().numpy()
        if control:
            if n % 3:
                continue
            good = rng.choice(bad, len(good), replace=False)
            bad = np.setdiff1d(bad, good)
        g, b = rng.permutation(good), rng.permutation(bad)
        for a in (0, 1):
            tg, eg = g[a::2], g[1 - a :: 2]
            tb, eb = b[a::2], b[1 - a :: 2]
            ev = torch.from_numpy(np.r_[eg, eb]).to(dev)
            tr = torch.from_numpy(np.r_[tg, tb]).to(dev)
            top = len(ev) // 10
            hit = lambda s: float(
                (torch.topk(s[ev] + 1e-6 * torch.rand(len(ev), device=dev), top).indices < len(eg)).sum()
                / len(eg)
            )
            row = {} if control else {name: hit(s) for name, s in fixed.items()}
            lab = torch.arange(len(tr), device=dev) < len(tg)

            def learn(score, params, steps, lr, keep, final=None):
                old = [p.detach().clone() for p in params]
                opt = torch.optim.Adam(params, lr=lr)
                for _ in range(steps):
                    s = score()[tr] * 8
                    loss = (
                        torch.logsumexp(s, 0)
                        - s[lab].mean()
                        + keep * sum(((p - o) ** 2).sum() for p, o in zip(params, old))
                    )
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                with torch.no_grad():
                    return (final or score)()

            P = torch.zeros(k, D.shape[1], device=dev).index_add_(0, doc, D)
            P = torch.nn.functional.normalize(P, dim=1)
            tgt = torch.from_numpy(tg).to(dev)
            like = P @ P[tgt].mean(0)
            near = (P @ P[tgt].T).max(1).values
            row["looks like the examples"] = hit(like)
            row["looks like one example"] = hit(near)
            for w in (0.5, 1.0, 2.0):
                row[f"today + {w} x looks like the examples"] = hit(standard(M.sum(0)) + w * standard(like))
            w = torch.ones(len(M), device=dev, requires_grad=True)
            row["ideal weight for each word"] = hit(
                learn(lambda: (w[:, None] * M).sum(0), [w], 100, 0.05, 0.3)
            )
            keepdocs = torch.isin(doc, tr)  # only documents used for learning
            Dt, doct = D[keepdocs], doc[keepdocs]
            Q = Q0.clone().requires_grad_(True)
            row["ideal query vectors"] = hit(
                learn(lambda: match(Q, Dt, doct).sum(0), [Q], 60, 0.01, 0.3, lambda: match(Q).sum(0))
            )
            out.append(
                {"query": q.id, "conditions": len(q.conditions), "control": control, "golds": len(good)} | row
            )
json.dump(out, open(S / f"probe-{part}.json", "w"))
print(part, "queries", len(queries), "of", total, round(time.time() - start), "s")
