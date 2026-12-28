"""Check the files that would become public (PLAN-10.md, section 6). It changes and sends nothing.

uv run python scripts/release_check.py            (needs QUEST in data/, about a minute)

It compares the numbers in the README and the article with the saved scores, and looks for private details,
copied QUEST texts, big files and broken links in every file that git would take, and in the git history.
"""

import json
import re
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

RUN = 12  # this many words in a row from a QUEST document count as copied
BIG = 100_000  # bytes
PRIVATE = {
    "email address": r"[\w.+-]+@[\w.-]+\.[a-z]{2,}",
    "personal folder": r"/home/\w+|/mnt/c/|[A-Z]:\\\\?Users",
    "key or token": r"\bhf_\w{20,}|\bgh[pousr]_\w{20,}|\bsk-[\w-]{20,}|\bAKIA\w{16}|BEGIN [A-Z ]*PRIVATE KEY",
}
# Where each number in the texts comes from: file of results, path to it, and how the texts write it.
# One value is a score; three are a difference in points and its interval.
SCORES = [
    ("test", "runs/B1/ALL/recall@100", "| Keyword search (BM25) | {} |"),
    ("test-final", "all/plain", "| LateOn, as published | {} |"),
    ("test-final", "all/trained", "| LateOn, trained on QUEST | {} |"),
    ("test-final-reranker", "all test queries/ALL/reranked at 100", "**{}** (63.3 to 66.3)"),
]
ARTICLE = [
    ("full", "comparisons/B6-average minus B3c/AND", "| the whole search at once | {} |"),
    ("full", "comparisons/B4 minus B3/AND", "| 100-word chunks | {} |"),
    ("full", "comparisons/C-links minus B10/AND", "| the same reranker without links | {} |"),
    ("full", "comparisons/F-learned minus E-reranked/AND", "| the same reading without learning | {} |"),
    ("full", "comparisons/G-conditions minus E-reranked/AND", "| judging the whole search only | {} |"),
    ("full-components", "runs/meaning-32/AND/minus unmerged", "| all its vectors, about 306 | {} |"),
    ("full-shared", "groups/AND/N-chosen/minus J-trained", "| the same search without them | {} |"),
    ("extra", "groups/AND/reading 1000, recall@100/gain", "| the reranker without them | {} |"),
    ("full", "comparisons/B3 minus B2/AND", "chunks found {0} points more"),
    ("full", "comparisons/D-words minus D-one-vector/AND", "instead of one per document:** {0} points"),
    ("test-final", "all/gain", "example searches:** {0} points"),
    ("test-final", "shares no condition with training/gain", "gain less, {0} points"),
    ("test-final-reranker", "all test queries/ALL/gain at 100", "A trained reranker:** {0} points more"),
    (
        "full-untrained",
        "groups/ALL/gain at 100 from/the published reranker on the trained LateOn",
        "gives {0} of the",
    ),
    ("full-reranker", "groups/ALL/M-reranked/gain at 100", "of the {0} points"),
    ("deeper", "groups/ALL/reading 1000/gain at 100", "instead of 300:** {0} points"),
    ("full-shared", "groups/AND/N-only-65536/minus J-trained", "({0} points, {1} to {2})"),
    ("full-shared", "groups/ALL/N-only-65536/minus J-trained", "they lose {0} points"),
    (
        "prosearch-elsewhere",
        "groups/ALL/recall@100/trained-pair minus plain-pair",
        "only by {0} points ({1} to {2})",
    ),
    ("prosearch-elsewhere", "groups/ALL/recall@100/keywords", "| Keyword search | {} |"),
    ("prosearch-elsewhere", "groups/ALL/recall@100/plain-pair", "| Published models | {} |"),
    ("prosearch-elsewhere", "groups/ALL/recall@100/trained-pair", "| Our trained models | **{}** |"),
    ("limit-elsewhere", "groups/ALL/recall@100/keywords", "| 47.9% | **{}** |"),
    ("limit-elsewhere", "groups/ALL/recall@100/plain-pair", "| 71.6% | {} |"),
    ("limit-elsewhere", "groups/ALL/recall@100/trained-pair", "| **74.3%** | {} |"),
]
PAIRS = [
    (
        "published LateOn + published reranker",
        "| Both models as published | {} |",
        "the published pair found {}",
    ),
    ("trained LateOn + published reranker", "| LateOn trained, reranker as published | {} |", None),
    ("trained LateOn + trained reranker", "| Both trained | **{}** |", "and the trained pair {}"),
]


def saved(file, path):
    value = json.loads(Path(f"results/{file}.json").read_text())
    while path:  # some names contain a slash or a space, so try the longest name first
        name = max((key for key in value if path == key or path.startswith(key + "/")), key=len)
        value, path = value[name], path[len(name) + 1 :]
    return value


def written(value, how):
    """The number as the texts write it."""
    if not isinstance(value, list):
        return how.format(f"{100 * value:.1f}%")
    points = [f"{100 * v:+.1f}" for v in value]
    if "{}" in how:
        return how.format(f"{points[0]} ({points[1]} to {points[2]})")
    return how.format(*points)


def numbers():
    """Every sentence with a number must stand in the text exactly as the saved scores give it."""
    missing, count = [], 0

    def check(name, options):
        nonlocal count
        count += 1
        text = Path(name).read_text()
        if not any(option in text for option in options):
            missing.append(f"{name} doesn't say: {options[0]}")

    for file, path, how in SCORES:
        value = saved(file, path)
        value = value[0] if isinstance(value, list) else value
        for name in ("README.md", "ARTICLE.md"):
            check(name, [written(value, how)])
    for file, path, how in ARTICLE:
        value = saved(file, path)
        if "minus" not in path and "gain" not in path:
            check("ARTICLE.md", [written(value[0], how)])
            continue
        text = written(value, how)
        plain = (
            how.format(*(f"{abs(100 * v):.1f}" for v in value)) if "{0}" in how else text
        )  # without a sign
        check("ARTICLE.md", [text, plain])
    low, high = saved("test-final-reranker", "all test queries/ALL/reranked at 100, 95% interval")
    for name in ("README.md", "ARTICLE.md"):
        check(name, [f"({100 * low:.1f} to {100 * high:.1f})"])
    for which, article, readme in PAIRS:
        value = saved("full-untrained", f"groups/ALL/recall@100/{which}")[0]
        check("ARTICLE.md", [written(value, article)])
        if readme:
            check("README.md", [written(value, readme)])
    return count, missing


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def runs_of(text):
    found = words(text)
    return {hash(tuple(found[i : i + RUN])) for i in range(len(found) - RUN + 1)}


def copied(lines):
    """Titles of the documents in this block that share a run of words with a public file."""
    found = []
    for line in lines:
        row = json.loads(line)
        if not OURS.isdisjoint(runs_of(row["text"])):
            found.append(row["title"])
    return found


def blocks(path, size=2000):
    block = []
    with open(path) as file:
        for line in file:
            block.append(line)
            if len(block) == size:
                yield block
                block = []
    yield block


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout


def main():
    global OURS
    files = [Path(name) for name in git("ls-files", "-co", "--exclude-standard").splitlines()]
    texts = {path: path.read_text(errors="replace") for path in files}
    print(f"{len(files)} files, {sum(path.stat().st_size for path in files) / 1e6:.1f} MB")
    problems = []

    count, missing = numbers()
    print(f"{count} numbers compared with results/")
    problems += missing

    history = git("log", "--all", "--format=%an %ae %cn %ce%n%B", "-p")
    for name, text in [*((str(path), text) for path, text in texts.items()), ("git history", history)]:
        for what, pattern in PRIVATE.items() if name != "scripts/release_check.py" else ():
            for found in sorted(set(re.findall(pattern, text))):
                if not found.endswith("@users.noreply.github.com"):
                    problems.append(f"{name}: {what}: {found}")
        if "[[TODO" in text and name != "scripts/release_check.py":
            problems.append(f"{name}: something is still to do")
    for name in ("data", "indexes", "runs", "collections", "CLAUDE.md"):
        if any(path.parts[0] == name for path in files):
            problems.append(f"{name} would become public")
    for path in files:
        if path.stat().st_size > BIG:
            print(f"big file: {path}, {path.stat().st_size / 1000:.0f} KB")

    public = {str(path) for path in files} | {str(folder) for path in files for folder in path.parents}
    for path in files:
        if path.suffix == ".md":
            for link in re.findall(r"\]\(([^)#]+)", texts[path]):
                target = (path.parent / link).resolve()
                inside = target.is_relative_to(Path.cwd()) and str(target.relative_to(Path.cwd())) in public
                if not link.startswith("http") and not inside:
                    problems.append(f"{path}: broken link to {link}")

    counting = "one two three four five six seven eight nine ten eleven twelve"  # stands in a test
    OURS = set().union(*(runs_of(text) for text in texts.values())) - runs_of(counting)
    everything = " " + " ".join(words(" ".join(texts.values()))) + " "
    for split in ("train", "val", "test"):
        path = Path(f"data/quest/{split}.jsonl")
        for line in path.read_text().splitlines() if path.exists() else ():
            query = " ".join(words(json.loads(line)["query"]))
            if query.count(" ") >= 4 and f" {query} " in everything:
                problems.append(f"a query of QUEST's {split} set stands in a public file: {query}")
    with Pool(6) as pool:  # each process starts with a copy of OURS
        titles = [
            title
            for some in pool.imap_unordered(copied, blocks("data/quest/documents.jsonl"))
            for title in some
        ]
    problems += [f"{RUN} words in a row from the QUEST document {title}" for title in titles[:20]]

    print("\n".join(problems) or "no problems found")
    sys.exit(bool(problems))


if __name__ == "__main__":
    main()
