"""Find documents quickly in a big collection (PLAN-7.md): pick a few, then compare only those in full."""

import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import bm25s
import numpy as np
import torch

from mcr.attention import attend, document_blocks, merge_best
from mcr.points import find_points, link, nearest_point
from mcr.words import no_results


class Vectors:
    """Word vectors in one file on disk. `first` and `count` say where each document's vectors are."""

    def __init__(self, path, offset, dim, first, count, readers=16):
        self.path, self.offset, self.dim = Path(path), offset, dim
        self.first, self.count = np.asarray(first, dtype=np.int64), np.asarray(count, dtype=np.int64)
        self._file = open(self.path, "rb")
        self._readers = ThreadPoolExecutor(readers)

    @classmethod
    def of_index(cls, folder, **options):
        """The vectors of an index made by build_index."""
        path = Path(folder) / "vectors.npy"
        docs = np.load(Path(folder) / "docs.npy", mmap_mode="r")
        first = np.searchsorted(docs, np.arange(int(docs[-1]) + 2))
        header = np.load(path, mmap_mode="r")
        return cls(path, header.offset, header.shape[1], first[:-1], np.diff(first), **options)

    def read(self, places):
        """The vectors of each of these documents."""
        return list(self._readers.map(self._read, places))

    def _read(self, place):
        row = self.dim * np.dtype(np.float16).itemsize
        size, start = int(self.count[place]) * row, self.offset + int(self.first[place]) * row
        found = os.pread(self._file.fileno(), size, start)
        if len(found) != size:
            raise ValueError(f"{self.path} is shorter than expected; build this collection again")
        return np.frombuffer(found, dtype=np.float16).reshape(-1, self.dim)


def compare(words, vectors, places, device, at_once=2000):
    """The full score of each of these documents: every query word looks for its best match in it."""
    words = torch.from_numpy(np.asarray(words, dtype=np.float32)).to(device)
    scores = []
    for start in range(0, len(places), at_once):
        found = vectors.read(places[start : start + at_once])
        doc = np.repeat(np.arange(len(found)), [len(f) for f in found])
        joined = torch.from_numpy(np.concatenate(found)).to(device).float()
        best = attend(words @ joined.T, torch.from_numpy(doc).to(device), len(found), temperature=0)
        scores.append(best.sum(0).cpu().numpy())
    return np.concatenate(scores) if scores else np.empty(0, dtype=np.float32)


def learn_points(vectors, sample, size, rounds, seed, device, block=5000):
    """Shared points of meaning, learned from the vectors of a sample of the documents."""
    docs = np.sort(np.random.default_rng([seed, 0]).permutation(len(vectors.count))[:sample])
    found = torch.from_numpy(np.concatenate(vectors.read(docs))).to(device)
    return find_points(found, min(size, len(found)), rounds, seed, block)


def link_documents(vectors, doc_of_vector, points, block=5000):
    """The points of each document, without repeats: matching lists of points and documents."""
    found = torch.from_numpy(np.array(vectors)).to(points.device)
    own = nearest_point(found, points, block).cpu().numpy()
    point, doc = link(own, doc_of_vector, len(points))
    return point.astype(np.uint16), doc


def build_links(vectors, ids, folder, sample, size, rounds, seed, device, docs_at_once=5000):
    """Learn points and link every document to them, by its number in `ids`. Finished blocks are kept,
    so a stopped run can continue."""
    partial = Path(folder) / f"partial_links_{len(ids)}_{vectors.count.sum()}"
    partial.mkdir(parents=True, exist_ok=True)
    if not (partial / "points.npy").exists():
        points = learn_points(vectors, sample, size, rounds, seed, device)
        np.save(partial / "new_points.npy", points.cpu().numpy())
        (partial / "new_points.npy").rename(partial / "points.npy")
    points, blocks = torch.from_numpy(np.load(partial / "points.npy")).to(device), []
    for start in range(0, len(ids), docs_at_once):
        blocks.append(partial / f"block_{start:08d}.npz")
        if not blocks[-1].exists():
            places = np.arange(start, min(start + docs_at_once, len(ids)))
            found = np.concatenate(vectors.read(places))
            point, doc = link_documents(found, np.repeat(ids[places], vectors.count[places]), points)
            np.savez(partial / "new_block.npz", point=point, doc=doc)
            (partial / "new_block.npz").rename(blocks[-1])
    found = [np.load(block) for block in blocks]
    point, doc = (np.concatenate([block[key] for block in found]) for key in ("point", "doc"))
    Links.save(Path(folder) / "links", points, point, doc)
    shutil.rmtree(partial)


class Links:
    """Which points of meaning each document has, sorted by document."""

    def __init__(self, points, point_of_link, doc_of_link, device):
        self.points = torch.as_tensor(points).to(device).float()
        self.doc_of_link = np.asarray(doc_of_link)
        self._point = torch.from_numpy(np.asarray(point_of_link).astype(np.int32)).to(device)
        self._doc = torch.from_numpy(self.doc_of_link.astype(np.int32)).to(device)
        self.device = device

    @staticmethod
    def save(folder, points, point_of_link, doc_of_link):
        """Replace the links as a whole, so that half of the new ones are never searched."""
        folder = Path(folder)
        partial = folder.with_name("partial_" + folder.name)
        shutil.rmtree(partial, ignore_errors=True)
        partial.mkdir(parents=True)
        for name, values in (
            ("points", points.cpu().numpy()),
            ("point", point_of_link),
            ("doc", doc_of_link),
        ):
            np.save(partial / f"{name}.npy", values)
        shutil.rmtree(folder, ignore_errors=True)
        partial.rename(folder)

    @classmethod
    def load(cls, folder, device):
        return cls(*cls.read(folder), device)

    @staticmethod
    def read(folder):
        return tuple(np.load(Path(folder) / f"{name}.npy") for name in ("points", "point", "doc"))

    def search(self, words, k, numbers_at_once=200_000_000):
        """The best k documents, when a document is only a list of points."""
        words = torch.from_numpy(np.asarray(words, dtype=np.float32)).to(self.device)
        similar = words @ self.points.T
        best = no_results(1, self.device)
        for start, end in document_blocks(self.doc_of_link, max(1, numbers_at_once // len(words))):
            docs = self._doc[start:end].long()
            first, n_docs = docs[0].item(), (docs[-1] - docs[0]).item() + 1
            matches = attend(similar[:, self._point[start:end].long()], docs - first, n_docs, temperature=0)
            ids = torch.arange(first, first + n_docs, device=self.device)[None]
            best = merge_best(best, (ids, matches.sum(0, keepdim=True)), k)
        return best[0][0].cpu().numpy()


class Keywords:
    """BM25 keyword search, kept on disk. The same settings as bm25_search."""

    def __init__(self, index):
        self._index = index

    @staticmethod
    def build(folder, texts):
        words = bm25s.tokenize(texts, show_progress=False)
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "empty").unlink(missing_ok=True)
        if not any(len(ids) for ids in words.ids):  # the library can't index texts without any word
            (folder / "empty").touch()
            return
        index = bm25s.BM25()
        index.index(words, show_progress=False)
        index.save(folder, show_progress=False)

    @classmethod
    def load(cls, folder):
        folder = Path(folder)
        if (folder / "empty").exists():
            return cls(None)
        return cls(bm25s.BM25.load(folder, mmap=True, load_vocab=True))

    def search(self, query, k):
        """The best k documents. Those sharing no words with the query are left out."""
        if self._index is None:
            return np.empty(0, dtype=np.int64)
        words = [
            w
            for w in bm25s.tokenize(query, return_ids=False, show_progress=False)[0]
            if w in self._index.vocab_dict
        ]
        if not words:
            return np.empty(0, dtype=np.int64)
        k = min(k, self._index.scores["num_docs"])
        found, scores = self._index.retrieve([words], k=k, show_progress=False)
        return np.asarray(found[0][scores[0] > 0], dtype=np.int64)
