"""Do the documents we miss repeat fewer of the search's words than the ones we find, or the wrong ones we show?

uv run python scripts/planning/quiet.py      (after train.py, about a minute; saved development results only)
"""

import json
import re
import time
from pathlib import Path

import numpy as np

from mcr.data import load_queries

t0 = time.time()
STOP = {
    "a",
    "an",
    "the",
    "of",
    "in",
    "on",
    "at",
    "to",
    "and",
    "or",
    "that",
    "are",
    "is",
    "was",
    "were",
    "not",
    "but",
    "by",
    "with",
    "for",
    "from",
    "about",
    "set",
    "also",
    "which",
    "who",
    "whose",
    "as",
    "it",
    "its",
    "both",
    "other",
    "than",
    "be",
    "been",
    "have",
    "has",
    "had",
    "into",
    "out",
    "their",
    "they",
    "them",
    "this",
    "these",
    "those",
    "i",
    "want",
    "looking",
    "find",
    "what",
    "some",
    "any",
    "one",
}


def stem(w):
    for e in ("ies", "es", "s"):
        if w.endswith(e) and len(w) > len(e) + 3:
            return w[: -len(e)] + ("y" if e == "ies" else "")
    return w


words = lambda t: {stem(w) for w in re.findall(r"[a-z0-9]+", t.lower())}
Q = {q.id: q for q in load_queries("data/quest", "dev")}
z = np.load("runs/full/J-trained.npz")
top = {str(q): i[i >= 0][:100] for q, i in zip(z["queries"], z["ids"])}
need = {t for q in Q.values() for t in q.gold}
ranked = {int(i) for v in top.values() for i in v}
number, text, length = {}, {}, {}
for line in open("data/quest/documents.jsonl"):
    d = json.loads(line)
    t = d["title"]
    if t in number:
        continue
    n = number[t] = len(number)
    if t in need or n in ranked:
        w = words(t + " " + d["text"])
        text[n] = frozenset(w)
        length[n] = len(d["text"].split())
rng = np.random.default_rng(0)


def ci(x):
    x = np.array(x)
    b = x[rng.integers(0, len(x), (4000, len(x)))].mean(1)
    return f"{100 * x.mean():.1f} ({100 * np.quantile(b, 0.025):.1f} to {100 * np.quantile(b, 0.975):.1f})"


out = {}
kinds = {"AND": ("AND-2", "AND-3")} | {k: (k,) for k in sorted({q.type for q in Q.values()})}
for kind, types in kinds.items():
    R = {k: [] for k in ("found", "missed", "wrong")}
    Z = {k: [] for k in R}
    n = 0
    for q in Q.values():
        if q.type not in types:
            continue
        cs = [words(c) - STOP for c in q.conditions]
        cs = [c for c in cs if c]
        qs = words(q.text) - STOP
        if not qs or not cs:
            continue
        gold = {number[t] for t in q.gold if t in number}
        best = set(map(int, top[q.id]))
        s = {"found": gold & best, "missed": gold - best, "wrong": best - gold}
        if not all(s.values()):
            continue
        n += 1
        for k, v in s.items():
            R[k].append(np.mean([len(qs & text[d]) / len(qs) for d in v]))
            Z[k].append(np.mean([any(not (c & text[d]) for c in cs) for d in v]))
    print(kind, n, "searches")
    out[kind] = {
        "searches": n,
        "words": {k: float(np.mean(v)) for k, v in R.items()},
        "a condition with none of its words": {k: float(np.mean(v)) for k, v in Z.items()},
        "wrong minus missed, words": ci(np.array(R["wrong"]) - np.array(R["missed"])),
        "found minus missed, words": ci(np.array(R["found"]) - np.array(R["missed"])),
    }
    print("   found minus missed", out[kind]["found minus missed, words"])
    print(
        "   share of the search's words in the text:",
        {k: ci(v) for k, v in R.items()},
        "wrong minus missed",
        ci(np.array(R["wrong"]) - np.array(R["missed"])),
    )
    print(
        "   at least one condition with none of its words in the text:",
        {k: ci(v) for k, v in Z.items()},
        "missed minus wrong",
        ci(np.array(Z["missed"]) - np.array(Z["wrong"])),
    )
Path("results/plan11-quiet.json").write_text(json.dumps(out, indent=1))
print(round(time.time() - t0), "s")
