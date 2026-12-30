"""A language model reads the first results of a search (PLAN-18.md): the question, the new order and the time limit."""

import json
import time
from pathlib import Path

from mcr.knows import article

ASK_SEARCH = """{article}

Does this article fit the search "{search}"? Use the text and what you know. It can fit even if the text doesn't say so. Answer only yes or no."""


def whole(search, title, text):
    return ASK_SEARCH.format(article=article(title, text), search=search)


def new_order(ranked, sure, depth=None, alone=False):
    """The results again, after the model has read the first `depth`. sure: {document: how sure it is of yes}.

    A document's new place is the average of its place today and its place by the model's answers, or the second
    `alone`. With a tie, today's order stays. The other results stay behind them.
    """
    depth = min(len(ranked), len(sure) if depth is None else depth)
    head = ranked[:depth]
    by_model = {doc: place for place, doc in enumerate(sorted(head, key=lambda doc: -sure[doc]))}
    if alone:
        return sorted(head, key=by_model.get) + ranked[depth:]
    both = {doc: place + by_model[doc] for place, doc in enumerate(head)}
    return sorted(head, key=both.get) + ranked[depth:]


def draw(types, sizes, used, rng):
    """Random searches of each type that weren't used before. The first type comes first, the others mixed."""
    drawn = []
    for kind, size in sizes.items():
        free = sorted(id for id, own in types.items() if own == kind and id not in used)
        if len(free) < size:
            raise ValueError(f"only {len(free)} unused searches of type {kind}")
        drawn.append([free[i] for i in rng.permutation(len(free))[:size]])
    others = [id for own in drawn[1:] for id in own]
    return drawn[0] + [others[i] for i in rng.permutation(len(others))]


class OutOfTime(Exception):
    pass


class Clock:
    """Counts the seconds of all runs on the graphics card in one file, and says when the limit is reached."""

    def __init__(self, path, limit, now=time.time):
        self.path, self.limit, self.now, self.start = Path(path), limit, now, now()
        self.name = f"run {len(self._read()) + 1}"

    def _read(self):
        return json.loads(self.path.read_text()) if self.path.exists() else {}

    def add(self, name, seconds):
        used = self._read()
        used[name] = round(used.get(name, 0) + seconds, 1)
        self.path.write_text(json.dumps(used, indent=1) + "\n")

    def spent(self):
        """Seconds used so far by all runs, with this one."""
        return sum(own for name, own in self._read().items() if name != self.name) + self.now() - self.start

    def check(self, needed):
        """Save the time used so far. Stop if the next step, which takes `needed` seconds, would go over the limit."""
        used = self._read()
        used[self.name] = round(self.now() - self.start, 1)
        self.path.write_text(json.dumps(used, indent=1) + "\n")
        if self.spent() + needed > self.limit:
            raise OutOfTime(f"{self.spent():.0f} of {self.limit} seconds are used")
