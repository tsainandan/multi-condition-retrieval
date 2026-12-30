"""Ten tiny models, trained from scratch in the made-up world of world.py (PLAN-11.md).

Eight of them switch three changes on or off: what is stored of a book (a vector per word, or a few vectors that the
model writes), how a search is scored (all word matches added up, or conditions that must be true or must not be), and
whether the model also gets lessons (single facts that are true or false). The other two are for comparison.
"""

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from mcr.world import FACTS, HELD_OUT, asked, found_share, tokens, vocabulary


@dataclass(frozen=True)
class Design:
    stores: (
        str  # words, facts, one (vector), or reader (stores nothing: reads the search and the book together)
    )
    conditions: bool = False
    lessons: bool = False


DESIGNS = {
    f"{stores}{' + scoring' * scoring}{' + lessons' * lessons}": Design(stores, scoring, lessons)
    for stores in ("words", "facts")
    for scoring in (False, True)
    for lessons in (False, True)
} | {"one vector": Design("one"), "reader": Design("reader")}

LESSONS = [number for number in range(len(FACTS)) if number not in HELD_OUT]
PADDING, BOOK, SEARCH, BETWEEN = range(4)
SLOTS = 32  # numbers kept for the extra inputs whose outputs become vectors
WORDS = {word: number for number, word in enumerate(vocabulary(), 4 + SLOTS)}
LONGEST = 40  # words of a search


def to_numbers(texts):
    rows = [[WORDS[word] for word in tokens(text)] for text in texts]
    out = torch.zeros(len(rows), max(map(len, rows)), dtype=torch.long)
    for number, row in enumerate(rows):
        out[number, : len(row)] = torch.tensor(row)
    return out


def angles(places, size):
    """An angle for each pair of numbers that grows with the word's place (rotary positions).

    Two words then see how far apart they are, wherever they stand in the text.
    """
    speed = 1000.0 ** (-torch.arange(size, device=places.device) / size)
    angle = places[:, :, None].float() * speed  # one row for all texts
    return angle.cos()[:, None], angle.sin()[:, None]


def turn(x, turns):
    cos, sin = turns[0].to(x.dtype), turns[1].to(x.dtype)
    first, second = x.chunk(2, -1)
    return torch.cat([first * cos - second * sin, first * sin + second * cos], -1)


class Block(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.first, self.second = nn.LayerNorm(width), nn.LayerNorm(width)
        self.ask, self.out = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.think = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x, mask, turns):
        count, length, width = x.shape
        ask, key, value = (
            self.ask(self.first(x)).view(count, length, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        )
        seen = F.scaled_dot_product_attention(
            turn(ask, turns),
            turn(key, turns),
            value,
            attn_mask=mask,
            dropout_p=self.dropout * self.training,
        )
        x = x + F.dropout(
            self.out(seen.transpose(1, 2).reshape(count, length, width)), self.dropout, self.training
        )
        return x + F.dropout(self.think(self.second(x)), self.dropout, self.training)


def best_matches(query, stored, real):
    """The best match of each query vector in each book: searches x query vectors x books.

    Finds the place of the best match first and computes only that one, which trains three times faster.
    """
    asked, count = query.flatten(0, 1), len(stored)
    half = torch.float16 if query.is_cuda else torch.float32
    with torch.no_grad():
        near = (asked.to(half) @ stored.flatten(0, 1).to(half).T).view(len(asked), count, -1)
        place = near.masked_fill_(~real, -10.0).argmax(2)
    best = stored[torch.arange(count, device=stored.device), place]  # query vectors x books x numbers
    return torch.einsum("qd,qnd->qn", asked, best).view(*query.shape[:2], count)


def add_up(query, words, stored, real):
    """Today's way: each word of the search takes its best match, and the matches are averaged."""
    best = best_matches(query, stored, real) * words[:, :, None]
    return best.sum(1) / words.sum(1)[:, None]


def conditions_fit(true, wanted, used):
    """How surely a book meets every condition, as the logarithm of a probability.

    `true`: searches x conditions x books, how surely each condition holds (as a logit). `wanted`: how surely it must
    be true and not false (as a logit). `used`: from 0 (no condition) to 1.
    """
    want = wanted[:, :, None]
    fits = torch.logaddexp(
        F.logsigmoid(want) + F.logsigmoid(true),
        F.logsigmoid(-want) + F.logsigmoid(-true),
    )
    return (used[:, :, None] * fits).sum(1)


class Tiny(nn.Module):
    def __init__(self, design, size):
        super().__init__()
        self.design, width = design, size["width"]
        self.slots = {"facts": size["slots"], "one": 1}.get(design.stores, 0)
        self.asks = size["conditions"] if design.conditions else int(design.stores == "one")
        self.words = nn.Embedding(4 + SLOTS + len(WORDS), width, padding_idx=PADDING)
        self.blocks = nn.ModuleList(
            Block(width, size["heads"], size["dropout"])
            for _ in range(size["layers"] + size["reader_layers"] * (design.stores == "reader"))
        )
        self.last = nn.LayerNorm(width)
        nn.init.normal_(self.words.weight, std=0.02)
        if design.stores == "reader":
            self.verdict = nn.Linear(width, 1)
            return
        self.vector = nn.Linear(width, size["vectors"], bias=False)
        if design.conditions:
            self.wanted, self.used = nn.Linear(width, 1), nn.Linear(width, 1)
            # A condition holds if a match is above a limit. Both the limit and the steepness are learned.
            self.steep, self.limit = (nn.Parameter(torch.tensor(value)) for value in (math.log(10.0), 0.0))
            # Halfway between "must be true" and "must not be", the two cancel out and nothing can be learned.
            nn.init.constant_(self.wanted.bias, 2.0)
            return
        self.scale = nn.Parameter(torch.tensor(math.log(20.0)))
        if design.lessons:
            self.lesson = nn.Parameter(torch.tensor([10.0, -5.0]))

    def think(self, x, real, places):
        mask, turns = real[:, None, None, :], angles(places, x.shape[2] // self.blocks[0].heads // 2)
        for block in self.blocks:
            x = block(x, mask, turns)
        return self.last(x)

    def encode(self, texts, mark, slots, first):
        """Read texts, with extra inputs in front. Returns what the model thinks at those, and at each word."""
        count, length = texts.shape
        front = torch.cat([texts.new_tensor([mark]), torch.arange(first, first + slots, device=texts.device)])
        front = front.expand(count, -1)
        real = torch.cat([torch.ones_like(front, dtype=torch.bool), texts > 0], 1)
        # The extra inputs all stand at place 0, just before the first word.
        places = torch.cat([texts.new_zeros(1 + slots), torch.arange(1, length + 1, device=texts.device)])[
            None
        ]
        out = self.think(self.words(torch.cat([front, texts], 1)), real, places)
        return out[:, 1 : 1 + slots], out[:, 1 + slots :]

    def store(self, texts):
        """The vectors kept for each book, and which of them are real."""
        slots, words = self.encode(texts, BOOK, self.slots, 4)
        kept, real = (words, texts > 0) if self.design.stores == "words" else (slots, None)
        vectors = F.normalize(self.vector(kept).float(), dim=2)
        return vectors, torch.ones(
            vectors.shape[:2], dtype=torch.bool, device=texts.device
        ) if real is None else real

    def ask(self, texts):
        slots, words = self.encode(texts, SEARCH, self.asks, 4 + SLOTS // 2)
        kept = slots if self.asks else words
        real = torch.ones(slots.shape[:2], dtype=torch.bool, device=texts.device) if self.asks else texts > 0
        out = {"vectors": F.normalize(self.vector(kept).float(), dim=2), "real": real}
        if self.design.conditions:
            out |= {
                "wanted": self.wanted(slots).float()[:, :, 0],
                "used": self.used(slots).float()[:, :, 0].sigmoid(),
            }
        return out

    def score(self, query, stored, real):
        """Every search against every book."""
        if not self.design.conditions:
            return add_up(query["vectors"], query["real"], stored, real)
        return conditions_fit(self.how_true(query, stored, real), query["wanted"], query["used"])

    def how_true(self, query, stored, real):
        """How surely each condition holds for each book, as a logit."""
        best = best_matches(query["vectors"], stored, real)
        return self.steep.exp().clamp(max=100) * (best - self.limit)

    @torch.no_grad()
    def settle(self, query, stored, real):
        """Put the limits between true and false at the average match, before the training.

        If every condition starts out true (or false) for every book, all vectors collapse into one direction.
        """
        if self.design.conditions:
            self.limit.fill_(best_matches(query["vectors"], stored, real).mean())
        elif self.design.lessons:
            self.lesson[1] = -self.lesson[0] * self.score(query, stored, real).mean()

    def to_compare(self, score):
        """Scores as the training compares them."""
        return score if self.design.conditions else score * self.scale.exp().clamp(max=100)

    def to_lesson(self, score):
        """How surely a single fact is true, as a logit."""
        if self.design.conditions:
            score = score.clamp(max=-1e-6)
            return score - torch.log(-torch.expm1(score))
        return self.lesson[0] * score + self.lesson[1]

    def read(self, searches, books):
        """The reader: search and book go in together, row by row."""
        front, middle = (searches.new_full((len(searches), 1), mark) for mark in (SEARCH, BETWEEN))
        both = torch.cat([front, searches, middle, books], 1)
        # A book starts at the same place after every search, however many empty places the search has.
        first = torch.arange(1 + searches.shape[1], device=books.device)
        second = torch.arange(books.shape[1] + 1, device=books.device) + LONGEST
        out = self.think(self.words(both), (both > 0), torch.cat([first, second])[None])
        return self.verdict(out[:, 0])[:, 0].float()


def truth_table(searches, device):
    """Which facts each search wants and refuses, and which searches are an OR."""
    wanted, unwanted = (torch.zeros(len(searches), len(FACTS)) for _ in range(2))
    for number, search in enumerate(searches):
        wanted[number, list(search.wanted)] = 1
        unwanted[number, list(search.unwanted)] = 1
    either = torch.tensor([search.type == "OR" for search in searches])
    return wanted.to(device), unwanted.to(device), either.to(device)


def sample(table, own, has, books, near, balanced=True):
    """For each search, one right book, then wrong ones, of which `near` break only one condition.

    `balanced`: each condition is broken equally often. Otherwise books that have an unwanted fact hardly ever come
    up, because far more books miss a wanted one, and the models learn to ignore "not".
    """
    wanted, unwanted, either = (part[own] for part in table)
    met = wanted @ has.T
    broken = wanted.sum(1, keepdim=True) - met + unwanted @ has.T
    right = torch.where(either[:, None], met > 0, broken == 0)
    first = torch.multinomial(right.float(), 1)
    almost = (broken == 1) & ~right & ~either[:, None]
    weight = almost.float()
    if balanced:
        without = 1 - has
        missed = wanted / (weight @ without).clamp(min=1)  # one, shared by all books that miss only this fact
        spoiled = unwanted / (weight @ has).clamp(min=1)
        weight = weight * (missed @ without.T + spoiled @ has.T)
    # If too few break only one condition, others fill up.
    second = torch.multinomial(weight + 1e-9 * ~right, near)
    rest = torch.multinomial((~right).float(), books - 1 - near)
    return torch.cat([first, second, rest], 1), right


def learn(design, size, settings, books, searches, seed, device, has=None, start=None):
    """Train one model. `has` replaces the true facts, for the check with shuffled answers.

    `start`: the parts of a trained model that stores words. Only the reader starts from one, as real rerankers start
    from a model that already knows the language; from nothing it hardly learns. Its last layers are new.
    """
    torch.manual_seed(seed)
    model = Tiny(design, size).to(device)
    if start is not None:
        shared = {name: part for name, part in start.items() if name.startswith(("words.", "blocks."))}
        assert not model.load_state_dict(shared, strict=False).unexpected_keys
    limits = [part for name, part in model.named_parameters() if name in ("steep", "limit", "lesson")]
    brought = [part for name, part in model.named_parameters() if start is not None and name in shared]
    apart = {id(part) for part in limits + brought}
    others = [part for part in model.parameters() if id(part) not in apart]
    rate = settings["rate"]
    groups = [
        {"params": [part for part in others if part.dim() > 1], "weight_decay": 0.01},
        {"params": [part for part in others if part.dim() <= 1], "weight_decay": 0.0},
        # Single numbers that must keep up with thousands of others.
        {"params": limits, "weight_decay": 0.0, "lr": 30 * rate},
        # What the reader brings along may not be forgotten while its new layers learn.
        {"params": brought, "weight_decay": 0.01, "lr": 0.1 * rate},
    ]
    optimizer = torch.optim.AdamW([group for group in groups if group["params"]], rate, fused=device != "cpu")
    steps, warmup = settings["steps"], settings["warmup"]
    pace = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda n: min(
            (n + 1) / warmup, 0.5 + 0.5 * math.cos(math.pi * min(1, max(0, n - warmup) / (steps - warmup)))
        ),
    )
    texts, questions = to_numbers(books.texts).to(device), to_numbers([s.text for s in searches]).to(device)
    has = torch.from_numpy(books.has if has is None else has).float().to(device)
    table = truth_table(searches, device)
    facts = to_numbers([f"books {asked(number)}" for number in LESSONS]).to(device)
    numbers = torch.tensor(LESSONS, device=device)
    losses = []
    for step in range(steps):
        own = torch.randint(len(searches), (settings["searches"],), device=device)
        picked, right = sample(
            table, own, has, settings["books"], settings["near"], settings.get("balanced", True)
        )
        flat = picked.flatten()
        with torch.autocast(device, torch.bfloat16, enabled=device != "cpu"):
            if design.stores == "reader":
                each = questions[own].repeat_interleave(settings["books"], 0)
                scores = model.read(each, texts[flat]).view(len(own), -1)
            else:
                stored, real = model.store(texts[flat])
                query = model.ask(questions[own])
        if design.stores == "reader":
            loss = F.cross_entropy(scores, torch.zeros(len(own), dtype=torch.long, device=device))
        else:
            if step == 0:
                model.settle(query, stored, real)
            scores = model.to_compare(model.score(query, stored, real))
            target = torch.arange(len(own), device=device) * settings["books"]
            also_right = right[:, flat].scatter(
                1, target[:, None], False
            )  # other right books don't count as wrong
            loss = F.cross_entropy(scores.masked_fill(also_right, -torch.inf), target)
        if design.lessons:
            lesson = torch.randperm(len(numbers), device=device)[: settings["lessons"]]
            with torch.autocast(device, torch.bfloat16, enabled=device != "cpu"):
                query = model.ask(facts[lesson])
            true = has[flat][:, numbers[lesson]].T
            error = F.binary_cross_entropy_with_logits(
                model.to_lesson(model.score(query, stored, real)), true, reduction="none"
            )
            # Few facts are true of a book, so true and false ones count half each.
            loss = loss + 0.5 * (error * true).sum() / true.sum().clamp(min=1)
            loss = loss + 0.5 * (error * (1 - true)).sum() / (1 - true).sum()
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        pace.step()
        losses.append(loss.detach())
    return model.eval(), torch.stack(losses).tolist()


@torch.inference_mode()
def read_scores(model, searches, books, device, batch=512):
    """Every search against every book, as a numpy table."""
    model, searches, books = model.eval(), searches.to(device), books.to(device)
    auto = torch.autocast(device, torch.bfloat16, enabled=device != "cpu")
    if model.design.stores == "reader":
        rows = []
        for search in searches:
            search = search[search > 0]
            with auto:
                rows.append(
                    torch.cat(
                        [model.read(search.expand(len(part), -1), part) for part in books.split(4 * batch)]
                    )
                )
        return torch.stack(rows).cpu().numpy()
    with auto:
        parts = [model.store(part) for part in books.split(batch)]
    stored, real = (torch.cat(part) for part in zip(*parts, strict=True))
    rows = []
    for part in searches.split(8 if model.design.stores == "words" else 128):
        with auto:
            query = model.ask(part)
        rows.append(model.score(query, stored, real))
    return torch.cat(rows).cpu().numpy().astype(np.float32)


def single_facts(scores, has, least=3):
    """How well searches for one fact each find its books, on average for each kind of fact.

    `scores`: a row per fact in LESSONS, a column per book. Facts of fewer than `least` books are left out.
    """
    found = {}
    for own, number in zip(scores, LESSONS, strict=True):
        if has[:, number].sum() >= least:
            found.setdefault(FACTS[number][0], []).append(found_share(own, has[:, number]))
    return {kind: float(np.mean(shares)) for kind, shares in found.items()}
