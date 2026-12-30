"""Facts for PLAN-15.md: a small network that reads stored documents.

uv run python scripts/planning/reader_facts.py --hidden   does adding up matches hide a missed condition? (5 minutes)
uv run python scripts/planning/reader_facts.py --speed    how many stored documents an untrained network reads (1 minute)

Nothing is trained. Uses the saved vectors of test J and the development searches only.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from mcr.config import load_config
from mcr.embed import load_index
from mcr.metrics import bootstrap_ci, recall_at_k
from mcr.models import WordEmbedder
from mcr.runs import load_run
from mcr.unwanted import match_documents, read_rows

FOLDER, RUNS, OUT = Path("indexes/full"), Path("runs/full"), Path("results/plan15-reader-facts.json")
WEIGHTS = (0, 0.1, 0.25, 0.5, 1, 2, 4)


def save(**new):
    known = json.loads(OUT.read_text()) if OUT.exists() else {}
    OUT.write_text(json.dumps(known | new, indent=1) + "\n")


def standard(rows):
    """Each row with average 0 and spread 1, so that conditions of different strength can be compared."""
    rows = np.asarray(rows, dtype=np.float64)
    return (rows - rows.mean(axis=1, keepdims=True)) / rows.std(axis=1, keepdims=True)


def hidden():
    import sys

    sys.path.insert(0, "scripts")
    from train import TrainExperiment

    experiment = TrainExperiment(load_config("configs/full.yaml"))
    first, matches = load_run(RUNS / "J-trained.npz"), {}
    for part in range(3):
        path = RUNS / f"S-match-{part}.npz"
        if not path.exists():
            queries = [q for q in experiment.split(part)[2] if q.type.startswith("AND")]
            embedder = WordEmbedder(experiment._report(part)["chosen"], device="cuda")
            vectors, doc_of_vector = load_index(FOLDER / f"trained-{part}")
            found = {}
            for q in queries:
                words = embedder.queries([q.text, *q.conditions])
                found[q.id] = match_documents(words, vectors, doc_of_vector, first[q.id], "cuda")
            np.savez_compressed(path, **found)
        matches |= dict(np.load(path))
    weaker, tried = [], {way: {w: [] for w in WEIGHTS} for way in ("weakest", "average")}
    for id, rows in matches.items():
        gold, docs = experiment.gold[id], np.array(first[id])
        right = np.array([doc in gold for doc in docs])
        whole, parts = standard(rows[:1])[0], standard(rows[1:])
        # Correct documents that today's search ranks below 100, against the wrong ones that it puts in the first 100.
        missed, wrong = np.flatnonzero(right[100:]) + 100, np.flatnonzero(~right[:100])
        if len(missed):
            weakest = parts.min(axis=0)
            weaker.append(np.mean(weakest[wrong][None] < weakest[missed][:, None]))
        for way, extra in (("weakest", parts.min(axis=0)), ("average", parts.mean(axis=0))):
            for weight in WEIGHTS:
                order = np.argsort(-(whole + weight * extra), kind="stable")
                tried[way][weight].append(recall_at_k(gold, docs[order].tolist(), 100))
    out = {
        "searches": len(matches),
        "wrong document in the first 100 has the weaker weakest condition than a missed correct one": bootstrap_ci(
            weaker, 0
        ),
        "recall@100 on AND, with the match of each condition added": {
            way: {str(w): float(np.mean(values)) for w, values in own.items()} for way, own in tried.items()
        },
    }
    print(json.dumps(out, indent=1))
    save(hidden=out)


class Look(nn.Module):
    """The search looks at a stored document once, then its words tell each other what they found."""

    def __init__(self, size, heads):
        super().__init__()
        self.heads = heads
        self.ask, self.keys, self.values, self.out = (nn.Linear(size, size) for _ in range(4))
        self.own, self.own_out = nn.Linear(size, 3 * size), nn.Linear(size, size)
        self.think = nn.Sequential(nn.Linear(size, 4 * size), nn.GELU(), nn.Linear(4 * size, size))
        self.norms = nn.ModuleList(nn.LayerNorm(size) for _ in range(3))

    def forward(self, state, stored, mask, searches):
        """`state` is documents x (searches * words) x size, `stored` is documents x word pieces x size."""
        docs, long, size = state.shape

        def split(x):
            return x.view(x.shape[0], x.shape[1], self.heads, -1).transpose(1, 2)

        seen = F.scaled_dot_product_attention(
            split(self.ask(self.norms[0](state))),
            split(self.keys(stored)),
            split(self.values(stored)),
            attn_mask=mask,
        )
        state = state + self.out(seen.transpose(1, 2).reshape(docs, long, size))
        each = state.view(docs * searches, long // searches, size)  # words of one search only see each other
        own = F.scaled_dot_product_attention(*map(split, self.own(self.norms[1](each)).chunk(3, -1)))
        each = each + self.own_out(own.transpose(1, 2).reshape(each.shape))
        return (each + self.think(self.norms[2](each))).view(docs, long, size)


class Reader(nn.Module):
    def __init__(self, looks, size=128, heads=4):
        super().__init__()
        self.looks = nn.ModuleList(Look(size, heads) for _ in range(looks))
        self.score = nn.Linear(size, 1)

    def forward(self, words, stored, mask):
        searches, long, size = words.shape
        state = words.reshape(1, searches * long, size).expand(len(stored), -1, -1)
        for look in self.looks:
            state = look(state, stored, mask, searches)
        return self.score(state.view(len(stored), searches, long, size).mean(2)).squeeze(-1)


@torch.inference_mode()
def speed():
    vectors, doc_of_vector = load_index(FOLDER / "trained-0")
    n_docs = int(doc_of_vector[-1]) + 1
    docs = np.sort(np.random.default_rng(0).choice(n_docs, 12_000, replace=False)).astype(doc_of_vector.dtype)
    starts, ends = (np.searchsorted(doc_of_vector, docs, side) for side in ("left", "right"))
    begin = time.time()
    own = torch.from_numpy(read_rows(vectors, starts, ends))
    reading = own.numel() * 2 / (time.time() - begin) / 1e9
    lengths = ends - starts
    print(f"{len(docs)} documents, {lengths.mean():.0f} vectors each, read at {reading:.1f} GB/s")
    places, order = np.concatenate([[0], np.cumsum(lengths)]), np.argsort(lengths)
    batches = []
    for some in np.array_split(order, len(docs) // 256):
        longest = int(lengths[some].max())
        stored = torch.zeros(len(some), longest, 128, dtype=torch.float16)
        for i, doc in enumerate(some):
            stored[i, : lengths[doc]] = own[places[doc] : places[doc + 1]]
        mask = torch.arange(longest)[None] < torch.from_numpy(lengths[some])[:, None]
        batches.append((stored.cuda(), mask[:, None, None].cuda()))
    out = {"vectors per document": float(lengths.mean()), "disk, GB per second": reading}
    for looks in (1, 3):
        reader = Reader(looks).half().cuda().eval()
        for searches, words in ((1, 32), (8, 32), (8, 16)):
            text = F.normalize(torch.randn(searches, words, 128, device="cuda"), dim=-1).half()
            for timed in (False, True):  # the first round only warms up
                torch.cuda.synchronize()
                begin = time.time()
                for stored, mask in batches if timed else batches[:5]:
                    reader(text, stored, mask)
                torch.cuda.synchronize()
            per_second = searches * len(docs) / (time.time() - begin)
            name = f"{looks} looks, {searches} searches at once, {words} words each"
            out[name] = {"documents per second": per_second, "seconds for all": n_docs / per_second}
            print(f"{name}: {per_second:,.0f} documents per second, {n_docs / per_second:.1f} s for all")
        out[f"numbers in a network with {looks} looks"] = sum(p.numel() for p in reader.parameters())
    print(out)
    save(speed=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hidden", action="store_true")
    parser.add_argument("--speed", action="store_true")
    args = parser.parse_args()
    if args.speed:
        speed()
    if args.hidden:
        hidden()
