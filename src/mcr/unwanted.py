"""Search for the wanted part of a search, and subtract how well a document matches the unwanted part (PLAN-12.md)."""

import os
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from mcr.words import _match, query_words

VERB = r"(?:are|is|were|was|do|does|did|have|has|had|should|must|can)"
MARKER = re.compile(
    rf"""[,;]?\s*
    \b(?:(?:but|and|yet|or|though|while)\s+)?          # ", but"
    (?:(?:that|which|who)\s+)?                         # "that"
    (?:
        (?:{VERB}\s+)?(?:not|never)\b                  # "are not"
        | {VERB}n['’]t\b                               # "aren't"
        | except(?:ing)?\b(?:\s+for\b)?
        | exclud(?:ing|es?)\b
        | (?:other|rather)\s+than\b
        | without\b | besides\b | minus\b
        | (?:apart|aside)\s+from\b
    )\s*
    (?:(?:any|those|ones|the\s+ones)\b\s*)?            # "those"
    """,
    re.IGNORECASE | re.VERBOSE,
)
NON = re.compile(r"\bnon[- ](?!fiction)(\w+)\s*", re.IGNORECASE)  # "non-Peruvian"; "non-fiction" is a genre


def marked_parts(query):
    """The wanted and the unwanted part, from QUEST's own marks. The last condition is the unwanted one."""
    *wanted, unwanted = query.conditions
    return " that are also ".join(wanted), unwanted


def split_search(text):
    """The same two parts, cut out of the search itself at words like "not". None if it has no such word."""
    text = text.strip().rstrip(".?!")
    found = MARKER.search(text)
    if not found:
        found = NON.search(text)
        rest = NON.sub("", text, count=1).strip()
        return (rest, found[1]) if found and rest else None
    before, after = text[: found.start()].strip(" ,;"), text[found.end() :].strip(" ,;")
    if not before:  # "Not comedies, but films from Peru"
        after, _, before = after.partition(",")
        before = re.sub(r"^\s*(?:but|and)\s+", "", before, flags=re.IGNORECASE).strip(" ,;")
    return (before, after) if before and after else None


def read_rows(vectors, starts, ends):
    """The rows from each start to its end. Plain reads are ten times faster here than going through mapped memory."""
    if not isinstance(vectors, np.memmap):
        return np.concatenate([vectors[start:end] for start, end in zip(starts, ends)])
    row = vectors.itemsize * vectors.shape[1]
    with open(vectors.filename, "rb") as file, ThreadPoolExecutor(8) as pool:

        def read(at):
            start, end = map(int, at)
            return os.pread(file.fileno(), (end - start) * row, vectors.offset + start * row)

        parts = list(pool.map(read, zip(starts, ends)))
    found = np.frombuffer(bytearray().join(parts), vectors.dtype).reshape(-1, vectors.shape[1])
    if len(found) != int(np.sum(np.asarray(ends) - np.asarray(starts))):
        raise OSError(f"could not read all of {vectors.filename}")
    return found


def match_documents(searches, vectors, doc_of_vector, docs, device):
    """How well each search matches each of `docs`: the average, over its words, of the best match in the document.

    `searches` holds one array of word vectors each. Returns searches x documents, in the order of `docs`.
    """
    # Another number type would make each lookup copy the whole list.
    docs = np.asarray(docs, dtype=doc_of_vector.dtype)
    order = np.argsort(docs)  # read the file from front to back
    starts = np.searchsorted(doc_of_vector, docs[order], "left")
    ends = np.searchsorted(doc_of_vector, docs[order], "right")
    if (starts == ends).any():
        raise ValueError("a document has no vectors")
    own = read_rows(vectors, starts, ends)
    place = torch.from_numpy(np.repeat(np.arange(len(docs)), ends - starts)).to(device)
    words, search_of_word = query_words(searches, device)
    totals = _match(words, search_of_word, len(searches), torch.from_numpy(own).to(device), place, len(docs))
    found = np.empty((len(searches), len(docs)), dtype=np.float32)
    found[:, order] = totals.float().cpu().numpy()
    return found / np.array([len(search) for search in searches])[:, None]


def subtract(docs, wanted, unwanted, weight):
    """The documents in their new order, with their scores."""
    scores = np.asarray(wanted) - weight * np.asarray(unwanted)
    order = np.argsort(-scores, kind="stable")
    return [docs[i] for i in order], scores[order].tolist()


def best_weight(recalls, part_of, part):
    """The weight that finds most for the searches of all other parts. The lower one wins ties.

    `recalls` maps a weight to {search: share found}.
    """
    average = {
        weight: np.mean([found for id, found in own.items() if part_of[id] != part])
        for weight, own in sorted(recalls.items())
    }
    return max(average, key=average.get)
