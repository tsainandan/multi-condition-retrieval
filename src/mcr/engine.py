"""One search, as a list that gets better in steps (PLAN-7.md and PLAN-8.md)."""

import re
import time
from dataclasses import dataclass

import numpy as np

from mcr.fast import compare
from mcr.rerank import best_first, mix


@dataclass(frozen=True)
class Step:
    name: str  # "first", or "read 100" after the reranker has read 100 documents
    places: list  # places of the documents in the collection, best first
    seconds: float  # since the search began
    last: bool  # whether no better list follows
    more: bool  # whether a deep search could read more documents than this search will


class Engine:
    """The search model finds documents, the reranker reads the best ones and corrects their order."""

    def __init__(self, embedder, reranker, how, device):
        self.embedder, self.reranker, self.how, self.device = embedder, reranker, how, device
        self._read = None, {}  # the last query, and the reranker's score of each text it read for it

    def search(self, collection, query, deep=False):
        """Yield better and better lists. Stop asking for more to skip the slow steps. A deep search
        goes on where the normal one ends."""
        if not re.search(r"\w", query):
            raise ValueError("the search is empty: it has no words")
        start = time.perf_counter()
        words = self.embedder.queries([query], self.how["query_tokens"])[0]
        steps, deepest = self.how["steps"], self.how["deep"][-1]
        places, scores = self.first(collection, query, words, max(deepest, steps[-1]))
        more = not deep and len(places) > steps[-1]
        if deep:
            steps = steps + self.how["deep"]
        places, scores = places[: steps[-1]], scores[: steps[-1]]
        yield Step("first", places, time.perf_counter() - start, not places, more)

        read = []
        for upto in steps:
            new = places[len(read) : upto]
            if not new:
                return
            read += self.read(query, collection.texts(new))
            n = len(read)
            order, _ = best_first(places[:n], mix(scores[:n], read, self.how["weight"]))
            seconds = time.perf_counter() - start
            yield Step(f"read {n}", order + places[n:], seconds, n == len(places), more)

    def read(self, query, texts):
        """The reranker's scores. Those of the last query are kept, so searching deeper reads only
        what is new."""
        if self._read[0] != query:
            self._read = query, {}
        known = self._read[1]
        new = [text for text in dict.fromkeys(texts) if text not in known]
        if new:
            limits = self.how["max_doc_tokens"], self.how["token_budget"]
            known.update(zip(new, np.asarray(self.reranker.score(query, new, *limits)).tolist()))
        return [known[text] for text in texts]

    def first(self, collection, query, words, keep):
        """The best places by the search model alone, and their scores."""
        places = self.pick(collection, query, words)
        scores = compare(words, collection.vectors, places, self.device)
        best = np.argsort(-scores, kind="stable")[:keep]
        best = best[np.isfinite(scores[best])]  # a document without any word has no score
        return places[best].tolist(), scores[best].tolist()

    def pick(self, collection, query, words):
        """Places worth comparing in full, in rising order: all of a small collection, else what
        links and keywords find."""
        if collection.links is None:
            return np.arange(len(collection))
        by_links = collection.links.search(words, self.how["from_links"])
        by_keywords = collection.keywords.search(query, self.how["from_keywords"])
        return np.union1d(by_links, by_keywords)
