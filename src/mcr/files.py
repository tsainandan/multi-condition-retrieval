"""Read a folder of text, Markdown and PDF files, cut into passages (PLAN-7.md, step 4)."""

import os
import re
from pathlib import Path

from pypdf import PdfReader

TEXT = {".txt", ".md", ".markdown"}
KINDS = TEXT | {".pdf"}
# The models read about 512 word pieces of a passage. Both limits keep normal text below that.
MAX_WORDS, MAX_CHARACTERS = 300, 2000
WORD = re.compile(r"\S+")
# Where to cut, best first: after a paragraph, a sentence or line, a word.
BREAKS = [re.compile(pattern) for pattern in (r"\n\s*\n", r"(?<=[.!?])\s+|\n", r"\s+")]


def find_files(folder):
    """Files to read, and the reason for every other one. Hidden files and folders are passed over."""
    found, skipped = [], {}
    for place, folders, names in os.walk(folder):
        folders[:] = sorted(name for name in folders if not name.startswith("."))
        for name in sorted(names):
            path = Path(place) / name
            if name.startswith("."):
                continue
            if path.is_symlink():
                skipped[str(path.relative_to(folder))] = "a link to another place"
            elif path.suffix.lower() not in KINDS:
                skipped[str(path.relative_to(folder))] = "not text, Markdown or PDF"
            else:
                found.append(path)
    return found, skipped


def passages_of(path):
    """Title, place and text of each passage of a file."""
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        pages = enumerate(_pages(path), 1)
        found = [(f"page {number}", text) for number, page in pages for _, text in cut(page)]
    else:
        content = path.read_bytes()
        if b"\0" in content:
            raise ValueError("not text")
        found = [(f"line {line}", text) for line, text in cut(content.decode("utf-8", errors="replace"))]
    if not found:
        raise ValueError("no text in it")
    return [{"title": path.stem, "place": place, "text": text} for place, text in found]


def _pages(path):
    try:
        return [page.extract_text() for page in PdfReader(path).pages]
    except Exception as problem:  # a damaged PDF can fail in many ways, and must not stop the others
        raise ValueError(f"can't be read: {problem}") from problem


def cut(text, max_words=MAX_WORDS, max_characters=MAX_CHARACTERS):
    """Cut a text into passages, each with the number of its first line."""
    found, start, line, counted = [], 0, 1, 0
    while word := WORD.search(text, start):
        start = word.start()
        end = _end(text, start, max_words, max_characters)
        line, counted = line + text.count("\n", counted, start), start
        found.append((line, text[start:end].rstrip()))
        start = end
    return found


def _end(text, start, max_words, max_characters):
    """Where this passage ends: at the last good break in the second half of what fits."""
    limit = min(start + max_characters, len(text))
    for number, word in enumerate(WORD.finditer(text, start, limit), 1):
        if number == max_words:
            limit = word.end()
            break
    if not WORD.search(text, limit):
        return len(text)
    half = (start + limit) // 2
    for pattern in BREAKS:
        places = [m.start() for m in pattern.finditer(text, half, limit + 1)]
        if places:
            return places[-1]
    return limit
