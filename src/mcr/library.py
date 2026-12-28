"""All collections of the search tool, and the two models they share (PLAN-7.md)."""

import json
import re
import time
from functools import cached_property
from pathlib import Path

from mcr.collection import Collection, connect, import_index, reading, update_folder
from mcr.data import Documents
from mcr.engine import Engine
from mcr.fast import build_links
from mcr.highlight import best_matches, excerpt

NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")


def models_here(how):
    """The settings with our trained models if both are on this computer, else with the published ones."""
    if all(Path(how[model]).is_dir() for model in ("search_model", "reranker")):
        return how
    return how | how["published"]


class Library:
    def __init__(self, config, device="cuda"):
        self.config, self.how, self.device = config, models_here(config["tool"]), device
        self.folder = Path(self.how["folder"])
        self._open = {}

    @property
    def published(self):
        """Whether it uses the published models, because our trained ones aren't on this computer."""
        return self.how["search_model"] == self.how["published"]["search_model"]

    def names(self):
        """Finished collections, in alphabetical order."""
        return sorted(path.parent.name for path in self.folder.glob("*/info.json"))

    def size(self, name):
        db = connect(self.folder / name)
        try:
            return db.execute("SELECT count(*) FROM passages").fetchone()[0]
        finally:
            db.close()

    def open(self, name):
        """A collection, read again if it was changed since."""
        if name not in self.names():
            known = ", ".join(self.names()) or "none yet"
            raise ValueError(f'there is no finished collection "{name}". Collections: {known}')
        if self._needs_links(name):
            raise ValueError(f'the collection "{name}" is not finished: run "mcr import" or "mcr add" again')
        stamp = (self.folder / name / "info.json").stat().st_mtime_ns
        if self._open.get(name, (None, None))[0] != stamp:
            self._open.pop(name, None)  # frees the old one first
            self._open[name] = stamp, Collection(self.folder / name, self.how["search_model"], self.device)
        return self._open[name][1]

    @cached_property
    def embedder(self):
        from mcr.models import WordEmbedder  # slow to load, and not needed to list collections

        return WordEmbedder(self.how["search_model"], self.device, self.how.get("search_revision"))

    @cached_property
    def engine(self):
        from mcr.models import PairReranker

        reranker = PairReranker(self.how["reranker"], self.device, self.how.get("reranker_revision"))
        return Engine(self.embedder, reranker, self.how, self.device)

    def load(self):
        """Load both models now, instead of during the first search."""
        return self.engine

    def warm_up(self):
        """Open every collection and do one search in each, because the first one is always slow."""
        for name in self.names():
            if not self._needs_links(name):
                for _ in self.engine.search(self.open(name), "warm up"):
                    pass

    def search(self, name, words, show, deep=False):
        """Yield every list as plain data: the best passages, with the words that match marked."""
        collection, engine = self.open(name), self.engine
        start = time.perf_counter()
        mark, shown = self._marker(collection, words), {}
        for step in engine.search(collection, words, deep):
            for place in step.places[:show]:
                if place not in shown:
                    shown[place] = mark(place)
            yield {
                "name": step.name,
                "seconds": round(time.perf_counter() - start, 2),  # until it can be shown
                "last": step.last,
                "more": step.more,
                "results": [shown[place] for place in step.places[:show]],
            }

    def _marker(self, collection, words):
        """A function that gives a passage as shown: title, place, file and an excerpt with marks."""
        limit = self.how["query_tokens"]
        query = self.embedder.queries([words], limit)[0]
        query_places = self.embedder.places(words, "query", limit)

        def mark(place):
            passage = collection.passages([place])[0]
            text = reading(passage["title"], passage["text"], collection.info["reads_title"])
            before = len(text) - len(passage["text"])
            vectors = collection.vectors.read([place])[0]
            places = self.embedder.places(text, "document", self.how["max_doc_tokens"])
            marks = {}
            if len(places) == len(vectors) and len(query_places) == len(query):
                found = best_matches(words, query, query_places, text, vectors, places)
                marks = {(a - before, b - before): word for (a, b), word in found.items() if a >= before}
            return {key: passage[key] for key in ("title", "place", "file")} | {
                "pieces": excerpt(passage["text"], marks)
            }

        return mark

    def import_stored(self, name):
        """Make a collection of a dataset whose vectors the experiments have stored. Can be continued."""
        if name not in self.names():
            index = self.how["indexes"][name]
            if not Path(index).is_dir():
                raise ValueError(
                    f'"mcr import {name}" needs {index}, which the experiments make. For your own files, use "mcr add"'
                )
            documents, reads_title = DATASETS[name](self.config)
            import_index(self.folder / name, documents, index, self.how["search_model"], reads_title)
        if self._needs_links(name):
            found = Collection(self.folder / name, self.how["search_model"], self.device)
            build_links(found.vectors, found.ids, self.folder / name, **self._link_settings())

    def add(self, source, name, say=print):
        """Make a collection of a folder of files, or bring it up to date."""
        if not NAME.fullmatch(name) or name in DATASETS:
            raise ValueError(f'"{name}" can\'t be a name: use letters, numbers, "-" and "_"')
        limits = self.config["indexes"]["words"]

        def embed(texts):
            return self.embedder.documents(texts, limits["max_tokens"], limits["texts_per_batch"])

        return update_folder(
            self.folder / name, source, embed, self.how["search_model"], self.how["compare_all"],
            self._link_settings(), say=say,
        )  # fmt: skip

    def _needs_links(self, name):
        """Whether a collection is too big to compare everything, and has no links yet."""
        return self.size(name) > self.how["compare_all"] and not (self.folder / name / "links").exists()

    def _link_settings(self):
        return self.how["links"] | {"seed": self.config["seed"], "device": self.device}


def quest(config):
    documents = Documents(Path(config["quest_dir"]) / "documents.jsonl")
    rows = (
        {"title": title, "place": "", "text": documents.text(i)} for i, title in enumerate(documents.titles)
    )
    return rows, True


def prosearch(config):
    """Paragraphs in the order of load_prosearch. The models never read the heading there."""

    def rows():
        for part in sorted(path.parent for path in Path("data/prosearch").glob("*/paragraphs.json")):
            for row in json.loads((part / "paragraphs.json").read_text()):
                doi = row["doi"].removesuffix(".tei").replace("_", "/", 1)
                place = f"{part.name.replace('_', ' ')}, doi {doi}"
                yield {"title": row["head"] or "", "place": place, "text": row["paragraph"]}

    return rows(), False


DATASETS = {"quest": quest, "prosearch": prosearch}
