"""Mark the words of a result that match the search best (PLAN-7.md, step 5). A hint, not proof."""

import re
from bisect import bisect_right

import numpy as np
from bm25s.stopwords import STOPWORDS_EN

WORD = re.compile(r"\w+(?:[-'’]\w+|(?<=\d)\.\d\w*)*")  # "well-known", "isn't" and "3.5" are one word
MORE = (
    "about also been both but does from had has have her him his its more most one our she than them "
    "were what when where which who whose will without would you your"
)
LITTLE = set(STOPWORDS_EN) | set(MORE.split())


def meaningful(text):
    """Where the words of a text are, without little ones such as "the"."""
    return [(w.start(), w.end()) for w in WORD.finditer(text) if w.group().lower() not in LITTLE]


def best_matches(query, query_vectors, query_places, text, vectors, places):
    """{(start, end) of a word in the text: the word of the query it matches best}.

    `query_places` and `places` say where in its text each vector comes from. Each meaningful word
    of the query marks one meaningful word of the text.
    """
    words = meaningful(text)
    ends = [end for _, end in words]
    word_of = {}  # vector: the word it belongs to
    for i, (start, end) in enumerate(places):
        n = bisect_right(ends, start)
        if end > start and n < len(words) and words[n][0] < end:
            word_of[i] = words[n]
    if not word_of:
        return {}
    real, marks = list(word_of), {}
    alike = np.asarray(query_vectors, dtype=np.float32) @ np.asarray(vectors, dtype=np.float32)[real].T
    for start, end in meaningful(query):
        own = [i for i, (a, b) in enumerate(query_places) if a < end and b > start]
        if own:
            marks.setdefault(word_of[real[int(alike[own].sum(0).argmax())]], query[start:end])
    return marks


def excerpt(text, marks, size=320):
    """The part of the text with the most marks, as (piece, matching word of the query or None)."""
    begin, stop = len(text) - len(text.lstrip()), len(text.rstrip())
    starts = [begin] + [max(begin, start - size // 4) for start, _ in marks]

    def inside(first):
        return sum(first <= start and end <= first + size for start, end in marks)

    first = max(sorted(starts), key=inside)
    if first > begin:  # begin at a word
        space = text.find(" ", first)
        first = space + 1 if 0 <= space < first + 40 else first
    last = min(stop, first + size)
    if last < stop:
        space = text.rfind(" ", first, last)
        last = space if space > first + size // 2 else last
    pieces, at = [("… ", None)] if first > begin else [], first
    for (start, end), word in sorted(marks.items()):
        if start >= at and end <= last:
            pieces += [(text[at:start], None), (text[start:end], word)]
            at = end
    pieces += [(text[at:last], None)] + ([(" …", None)] if last < stop else [])
    return [(piece, word) for piece, word in pieces if piece]
