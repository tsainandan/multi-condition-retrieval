"""The reader (PLAN-15.md): a small attention network that lets a search look at stored word vectors several times.

It never sees the text of a document. An untrained reader gives today's results, which add up the best match of
every word. Training adds a learned part to that.
"""

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from mcr.attention import merge_best
from mcr.embed import batches_by_budget
from mcr.models import Resumable, WordTrainer, _optimizer
from mcr.train import contrastive_loss
from mcr.words import no_results


class Look(nn.Module):
    """Each word of the search looks at a document once. Then the words tell each other what they found."""

    def __init__(self, size, heads, dropout):
        super().__init__()
        self.heads = heads
        self.ask, self.keys, self.values, self.found = (nn.Linear(size, size) for _ in range(4))
        self.talk, self.heard = nn.Linear(size, 3 * size), nn.Linear(size, size)
        self.think = nn.Sequential(nn.Linear(size, 4 * size), nn.GELU(), nn.Linear(4 * size, size))
        self.norms = nn.ModuleList(nn.LayerNorm(size) for _ in range(3))
        self.dropout = nn.Dropout(dropout)

    def _split(self, x):
        return x.unflatten(-1, (self.heads, -1)).transpose(-2, -3)

    def forward(self, state, real, stored, kept):
        """`state` is documents x searches x words x size, `stored` is documents x word pieces x size."""
        docs, searches, words, size = state.shape
        ask = self._split(self.ask(self.norms[0](state)).view(docs, searches * words, size))
        keys, values = self._split(self.keys(stored)), self._split(self.values(stored))
        seen = F.scaled_dot_product_attention(ask, keys, values, attn_mask=kept[:, None, None])
        state = state + self.dropout(self.found(seen.transpose(1, 2).reshape(state.shape)))
        own = [self._split(x) for x in self.talk(self.norms[1](state)).chunk(3, -1)]
        heard = F.scaled_dot_product_attention(*own, attn_mask=real[None, :, None, None])
        state = state + self.dropout(self.heard(heard.transpose(-2, -3).reshape(state.shape)))
        return state + self.dropout(self.think(self.norms[2](state)))


class Reader(nn.Module):
    """`scale` is how much today's score counts at the start. The order it gives is the same for any value, but if
    it is too large, the learned part can hardly change it."""

    def __init__(self, looks, size=128, heads=4, dropout=0.1, scale=100.0):
        super().__init__()
        self.settings = {"looks": looks, "size": size, "heads": heads, "dropout": dropout, "scale": scale}
        self.size = size
        self.start = nn.Linear(2 * size + 1, size)
        self.looks = nn.ModuleList(Look(size, heads, dropout) for _ in range(looks))
        self.norm, self.learned = nn.LayerNorm(size), nn.Linear(size, 1)
        nn.init.zeros_(self.learned.weight)  # so that it starts as today's search
        nn.init.zeros_(self.learned.bias)
        self.scale = nn.Parameter(torch.tensor(math.log(scale)))

    def forward(self, words, real, stored, kept):
        """Two scores for each search (rows) and document (columns): the reader's, and today's.

        `words` is searches x words x size and `stored` is documents x word pieces x size, both filled up with
        zeros. `real` and `kept` say which places aren't filled up.
        """
        searches, long, size = words.shape
        with torch.autocast(words.device.type, enabled=False):  # small differences between matches decide
            words, stored = words.float(), stored.float()
            match = words.reshape(-1, size) @ stored.transpose(1, 2)  # documents x all words x word pieces
            best, place = match.masked_fill(~kept[:, None], -torch.inf).max(-1)
            best = best.view(len(stored), searches, long)
            count = real.sum(-1)
            today = ((best * real).sum(-1) / count).T
        each = torch.arange(len(stored), device=place.device)[:, None]
        nearest = stored[each, place].view(len(stored), searches, long, size)
        even = math.sqrt(size)  # vectors of length 1 have small numbers
        seen = [words.expand(len(stored), -1, -1, -1) * even, nearest * even, best[..., None]]
        state, stored = self.start(torch.cat(seen, -1)), stored * even
        for look in self.looks:
            state = look(state, real, stored, kept)
        state = (self.norm(state).float() * real[..., None]).sum(2) / count[None, :, None]
        with torch.autocast(words.device.type, enabled=False):  # rounding would tie many documents
            learned = self.learned(state).squeeze(-1).T
        return self.scale.exp() * today + learned, today

    def save(self, path):
        torch.save({"settings": self.settings, "numbers": self.state_dict()}, path)

    @classmethod
    def load(cls, path, device):
        saved = torch.load(path, map_location=device)
        reader = cls(**saved["settings"]).to(device)
        reader.load_state_dict(saved["numbers"])
        return reader.eval()


def pad(arrays, device):
    """Arrays of different lengths as one block, filled up with zeros, and which places are real."""
    count = torch.tensor([len(a) for a in arrays], device=device)
    first = count.cumsum(0) - count
    flat = torch.from_numpy(np.concatenate(arrays)).to(device)
    step = torch.arange(int(count.max()), device=device)
    real = step < count[:, None]
    places = torch.where(real, first[:, None] + step, 0)
    return flat[places] * real[..., None], real


class ReaderTrainer(Resumable):
    """Trains several readers side by side on the same examples, so that the documents are only read once."""

    def __init__(self, readers, rate, steps):
        self.readers = nn.ModuleDict(readers).train()
        self.optimizer, self.schedule = _optimizer(self.readers, rate, steps)

    def _parts(self):
        return {"readers": self.readers, "optimizer": self.optimizer, "schedule": self.schedule}

    def step(self, words, real, stored, kept, correct):
        """One adjustment of every reader. Returns the loss of each."""
        losses = {}
        for name, reader in self.readers.items():
            with torch.autocast(words.device.type, torch.bfloat16, enabled=words.is_cuda):
                scores, _ = reader(words, real, stored, kept)
            loss = contrastive_loss(scores, correct, 1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(reader.parameters(), 1.0)
            losses[name] = loss.item()
        self.optimizer.step()
        self.schedule.step()
        self.optimizer.zero_grad()
        return losses


class JointTrainer(WordTrainer):
    """Trains LateOn and a reader together, so that the stored vectors become what the reader needs."""

    def __init__(self, reader, reader_rate, steps, **settings):
        super().__init__(steps=steps, temperature=1, **settings)  # the reader has a scale of its own
        self.reader = reader.train()
        self.optimizer, self.schedule = _optimizer(
            self.model, settings["rate"], steps, model_2=reader, rate_2=reader_rate
        )

    def _parts(self):
        return super()._parts() | {"reader": self.reader}

    def _trained(self):
        return [self.model, self.reader]

    def _compare(self, words, real, docs, kept):
        with torch.autocast("cuda", torch.bfloat16):
            return self.reader(words, real, docs, kept)[0]


@torch.inference_mode()
def read_documents(
    readers, searches, vectors, places, depth, device, budget=80_000, at_once=4000, together=8
):
    """The best documents for each search, after reading all of `places`: {reader: (numbers, scores)}.

    "today" holds the results of adding up the best matches. `searches` holds one array of word vectors each,
    `vectors` gives the stored ones. `budget` is the number of stored vectors compared at a time.
    """
    if not readers:
        raise ValueError("no reader given")
    order = sorted(range(len(searches)), key=lambda i: len(searches[i]))  # similar lengths together
    groups = [order[i : i + together] for i in range(0, len(order), together)]
    padded = [(group, *pad([searches[i] for i in group], device)) for group in groups]
    places = np.asarray(places)
    chunks = [places[i : i + at_once] for i in range(0, len(places), at_once)]
    best = {name: no_results(len(searches), device) for name in (*readers, "today")}
    with ThreadPoolExecutor(1) as ahead:  # the next documents are read while these are compared
        waiting = ahead.submit(vectors.read, chunks[0])
        for i, chunk in enumerate(chunks):
            found = waiting.result()
            if i + 1 < len(chunks):
                waiting = ahead.submit(vectors.read, chunks[i + 1])
            totals = {name: torch.empty(len(searches), len(chunk), device=device) for name in best}
            for batch in batches_by_budget([len(f) for f in found], budget):
                stored, kept = pad([found[d] for d in batch], device)
                columns = torch.tensor(batch, device=device)
                for group, words, real in padded:
                    rows = torch.tensor(group, device=device)[:, None]
                    for name, reader in readers.items():
                        with torch.autocast(stored.device.type, torch.bfloat16, enabled=stored.is_cuda):
                            totals[name][rows, columns], totals["today"][rows, columns] = reader(
                                words, real, stored, kept
                            )
            ids = torch.from_numpy(chunk.astype(np.int64)).to(device).expand(len(searches), -1)
            best = {name: merge_best(old, (ids, totals[name]), depth) for name, old in best.items()}
    return best
