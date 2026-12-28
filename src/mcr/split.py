"""Cut a document into chunks or sentences without losing words."""

import re

SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])|\s*\n\s*")
MIN_SENTENCE_WORDS = 3


def chunks(text, size=100):
    """Pieces of `size` words, with no overlap."""
    words = text.split()
    return [" ".join(words[i : i + size]) for i in range(0, len(words), size)] or [""]


def sentences(text):
    """Split at sentence ends and line breaks. Very short fragments join the next sentence."""
    pieces, waiting = [], []
    for part in SENTENCE_END.split(text):
        waiting += part.split()
        if len(waiting) >= MIN_SENTENCE_WORDS:
            pieces.append(" ".join(waiting))
            waiting = []
    if waiting and pieces:
        pieces[-1] += " " + " ".join(waiting)
    elif waiting:
        pieces.append(" ".join(waiting))
    return pieces or [""]
