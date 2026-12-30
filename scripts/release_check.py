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
    ("full-shared", "groups/AND/N-chosen/minus J-trained", "| the same search without them | {} |"),
    ("extra", "groups/AND/reading 1000, recall@100/gain", "| the reranker without them | {} |"),
    ("full", "comparisons/B3 minus B2/AND", "chunks of 100 words found {0} points more"),
    ("full", "comparisons/D-words minus D-one-vector/AND", "than searches with *and* ({0})"),
    ("full", "comparisons/D-words minus D-one-vector/ONE", "one condition even more ({0} points)"),
    ("full", "comparisons/D-words minus D-one-vector/ALL", "not one per document | {} |"),
    ("full", "comparisons/B6-average minus B3c/AND", "each one separately lost {0} points"),
    (
        "full-untrained",
        "groups/ALL/gain at 100 from/the published reranker on the published LateOn",
        "the first 300 results | {} |",
    ),
    ("full-untrained", "groups/ALL/gain at 100 from/all training", "your own example searches | {} |"),
    ("test-final", "all/gain", "LateOn gained {0} points from training"),
    ("test-final", "shares no condition with training/gain", "but only {0} on searches that share"),
    ("deeper", "groups/ALL/reading 1000/gain at 100", "results** instead of 300 | {} |"),
    ("more", "groups/alone, AND/recall@100/gain", "| LateOn trained without them | {} |"),
    ("reader", "groups/alone, AND/recall@100/gain", "| adding up word matches | {} |"),
    ("reader", "groups/alone, ALL/recall@100/gain", "the network gained {0}, and"),
    ("reader", "groups/with the reranker, ALL/recall@100/gain", "and {0} with the reranker on top"),
    ("full-shared", "groups/AND/N-only-65536/minus J-trained", "({0} points, {1} to {2})"),
    ("full-shared", "groups/ALL/N-only-65536/minus J-trained", "Over all searches they lose {0} points"),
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
# Results that are saved in percent: file, path, and the row of the article (and of the README, if it has one).
PERCENT = [
    ("plan16-unsaid", f"count/AND/{group}", f"| {row} | {{share}}% | {found} |")
    for group, row, found in (
        ("says all, in the part that is read", "Say every condition", "**{in the first 100}%**"),
        (
            "says all, some only after the cut",
            "Say every condition, but partly beyond the point where the models stop reading (512 word pieces)",
            "{in the first 100}%",
        ),
        ("one unsaid", "Leave one condition unsaid", "{in the first 100}%"),
        ("two or more unsaid", "Leave two or three unsaid", "**{in the first 100}%**"),
    )
] + [
    ("plan16-cause", f"found in the first 100, one document changed at a time/AND, {group}", row)
    for group, row in (
        ("says everything", "delete the key words of the search | {as it is}% | **{hide}%** |"),
        ("says everything", "delete as many other words | {as it is}% | {hide others}% |"),
        ("one unsaid", "write that condition into it | {as it is}% | **{write}%** |"),
        ("one unsaid", "write in a condition from another search | {as it is}% | {write another}% |"),
    )
]
PAIRS = [
    (
        "published LateOn + published reranker",
        "They reach {} on the development searches",
        "the published pair found {}",
    ),
    ("trained LateOn + trained reranker", "training brings that to {}", "and the trained pair {}"),
]


KINDS = ("ONE", "OR", "AND", "NOT")
GROUPS = ("says all, in the part that is read", "two or more unsaid")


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
    for file, path, how in PERCENT:
        check("ARTICLE.md", [how.format(**saved(file, path))])
    written_in = saved("plan16-cause", "recall@100, all changed at once/AND")
    check("ARTICLE.md", [f"would find {written_in['write'][0]}% instead of {written_in['as it is'][0]}%"])
    lost = saved("plan16-ladders", "recall@100, before, after and gain/AND")[2:]
    check(
        "ARTICLE.md",
        [f"found {-lost[0]:.1f} points less ({-lost[2]:.1f} to {-lost[1]:.1f} less)"],
    )
    check(
        "ARTICLE.md",
        [f"won back {100 * saved('silent', 'exam A, gaps/won back'):.1f}% of what deleting had cost"],
    )
    exam = saved("silent", "exam B, gaps/groups/AND")
    gained = "{:.1f} points, {:.1f} to {:.1f}".format(*(100 * v for v in exam["gain"]))
    check(
        "ARTICLE.md",
        [
            f"On {exam['searches']} real searches with *and*, kept aside for such checks, it gained nothing ({gained})"
        ],
    )
    for which in ("count", "count, more endings"):
        unsaid = sum(
            saved("plan16-unsaid", f"{which}/AND/{g}")["documents"] for g in ("one unsaid", GROUPS[1])
        )
        every = sum(row["documents"] for row in saved("plan16-unsaid", f"{which}/AND").values())
        check("ARTICLE.md", [f"{100 * unsaid / every:.0f}%"])
        if which == "count":
            check("ARTICLE.md", [f"about {100 * unsaid / every:.0f}% of the correct documents leave out"])
    asked = saved("knows", "stage 1/a correct document stands above a wrong one")
    better = saved("knows", "stage 1/against the reranker/large, full")
    check(
        "ARTICLE.md",
        [
            f"in {asked['large, full'][0]}% of the pairs, and our best search in {asked['reranker'][0]}% "
            "({:+} points, {} to {})".format(*better)
        ],
    )
    check("ARTICLE.md", [f"With only the title it managed {asked['large, title'][0]}%"])
    facts = saved("knows", "stage 2/gain at 100/with facts")
    check("ARTICLE.md", ["changed recall@100 by {} points ({} to {:+})".format(*facts)])
    down = saved("knows", "stage 2/an unsaid condition is written down/correct documents")
    check("ARTICLE.md", [f"Only {down[0]:.0f}% of the unsaid conditions had been written down"])
    for run, row in (("B1", "Keyword search (BM25)"), ("D-words", "LateOn, as published")):
        both = [100 * saved("test", f"runs/{run}/ALL/recall@{k}") for k in (100, 20)]
        check("ARTICLE.md", ["| {} | {:.1f}% | {:.1f}% |".format(row, *both)])
    ours = saved("test-final-reranker", "all test queries/ALL")
    both = [100 * ours[f"trained LateOn at {k}"] for k in (100, 20)]
    check("ARTICLE.md", ["| LateOn, trained on QUEST | {:.1f}% | {:.1f}% |".format(*both)])
    check("ARTICLE.md", [f"(63.3 to 66.3) | **{100 * ours['reranked at 20']:.1f}%** |"])
    rows = saved("plan16-unsaid", "count/AND")
    missed = {group: row["documents"] * (100 - row["in the first 100"]) for group, row in rows.items()}
    silent = [group for group in rows if "unsaid" in group]
    shares = [
        100 * sum(d[g] for g in silent) / sum(d.values())
        for d in ({group: row["documents"] for group, row in rows.items()}, missed)
    ]
    check(
        "ARTICLE.md", ["hold {:.0f}% of the correct documents, and {:.0f}% of those that our".format(*shares)]
    )
    lost = saved("full-components", "runs/meaning-32/AND/minus unmerged")
    lost = [-100 * v for v in lost]
    check("ARTICLE.md", [f"searches lost {lost[0]:.1f} points ({lost[2]:.1f} to {lost[1]:.1f})"])
    kinds = [100 * saved("test-final-reranker", f"all test queries/{k}/reranked at 100") for k in KINDS]
    sentence = "finds {:.1f}% of the correct documents for one condition, {:.1f}% with *or*, {:.1f}% with *and*, and {:.1f}%"
    check("ARTICLE.md", [sentence.format(*kinds)])
    checked = saved("judge-why", "NOT/5. what the model adds to today, in the same searches/searches")
    check("ARTICLE.md", [f"In a small check on {checked} searches"])
    for run, how in (("Wanted only, marks", "slightly more"), ("Subtract, marks", "hardly helps**")):
        gain = [100 * v for v in saved("unwanted", f"runs/{run}/gain at 100")]
        check("ARTICLE.md", ["{} ({:+.1f} points, {:.1f} to {:.1f})".format(how, *gain)])
    page = saved("judge", "step 2/NOT/recall@20/mixed/gain")
    searches = saved("judge", "step 2/NOT/searches")
    check("ARTICLE.md", ["({:+} points, {} to {}, on {} searches)".format(*page, searches)])
    asked = {kind: saved("full-untrained", f"groups/{kind}/queries") for kind in ("ALL", "AND")}
    tested = saved("test-final-reranker", "all test queries/ALL/queries")
    check("ARTICLE.md", [f"on {asked['ALL']:,} development searches.** The {tested:,} test searches"])
    for how in ("of the {} development searches that join", "on the {} development searches with *and*"):
        check("ARTICLE.md", [how.format(asked["AND"])])
    for searches in (
        f"On {saved('knows', 'stage 2/searches')} searches, that changed",
        f"On {saved('judge', 'step 2/AND/searches')} searches, that brought the",
    ):
        check("ARTICLE.md", [searches])
    first = saved("judge", "step 2/AND/recall@20/mixed/gain")
    check(
        "ARTICLE.md",
        [
            "held {} points more of the correct documents ({} to {}), for about {:.0f} seconds more".format(
                *first, saved("judge", "step 2/seconds per search")
            )
        ],
    )
    stuck = saved("judge-why", "AND/2. searches where no order of the first 100 could be better")
    check("ARTICLE.md", [f"In {stuck} of the {saved('judge-why', 'AND/searches')} searches no new order"])
    both = [saved("plan16-unsaid", f"count/AND/{g}")["in the first 100"] for g in GROUPS]
    check("README.md", ["finds {}% of the correct documents that say all of them, and {}% of".format(*both)])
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

    # This file holds the patterns themselves, and the "+" or "-" before a changed line is not part of an address.
    people = git("log", "--all", "--format=%an %ae %cn %ce%n%B")
    changes = git("log", "--all", "--format=", "-p", "--", ".", ":!scripts/release_check.py")
    history = people + re.sub(r"(?m)^[+-]", "", changes)
    for name, text in [*((str(path), text) for path, text in texts.items()), ("git history", history)]:
        for what, pattern in PRIVATE.items() if name != "scripts/release_check.py" else ():
            for found in sorted(set(re.findall(pattern, text))):
                if not found.endswith(("@users.noreply.github.com", "noreply@anthropic.com")):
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
