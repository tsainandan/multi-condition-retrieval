# Plan 7: a local search tool

Status: **finished on 2026-12-26. The deciding rule passed, and the tool works.** The owner approved all six steps the same day. Section 10 has the results, and [TOOL.md](../TOOL.md) is the guide. The owner tried it and found it okay.

## 1. What you would get

A search tool that runs only on this laptop. You type a search with several conditions, and it shows the documents that fit best. For example (the result is made up; the times are the ones measured on QUEST, section 2):

```
$ mcr search "electrolytes with phosphoric acid tested by cyclic voltammetry" --in prosearch

 1. Electrochemistry, paragraph 48211
    "Cyclic voltammetry was performed in 0.1 M phosphoric acid ..."
 2. ...

 First list after 1.1 s. Best 100 reread after 3.3 s. All 300 after 6.9 s.
```

The same search also works in a small web page that only this computer can open. There, the first list appears at once and improves while you look at it.

**It uses our best search, unchanged:** LateOn and the reranker, both trained on QUEST.

**The goal** is a tool you can really use, with the quality we measured. **It is not** a product for many users, a chat assistant, or a new experiment to raise scores.

## 2. The problem to solve: speed

Our experiments compare a search with every word of every document. For QUEST that means reading 25 GB, which takes almost 3 minutes. That was fine for 540 searches at once, but not for one.

So the tool needs a fast first step that picks about 2,000 promising documents. Only those are then compared in full.

**Your idea of linked components does this well, if keyword search helps it.** In [PLAN-5.md](PLAN-5.md), every document was linked to shared points of meaning. Those links alone missed too much on searches with one condition or OR. Keyword search finds many of those documents.

I checked this on saved results of the 1,620 development queries. The numbers are the share of correct documents in the 300 that the reranker would read:

| Queries | Full search, 25 GB | Links alone | **Links + keywords, then full comparison** |
|---|---|---|---|
| **AND** | 63.1% | 63.4% | **64.4%** |
| One condition | 83.9% | 74.4% | **84.0%** |
| OR | 74.0% | 64.4% | **73.9%** |
| Contains NOT | 55.5% | 53.5% | **56.4%** |
| **All** | 67.0% | 62.5% | **67.6%** |

The last column is as good as the full search on every type; over all queries it is 0.6 points higher (0.3 to 1.0). It takes the best 1,000 from the links and the best 1,000 from keywords. I tried 300, 500 and 1,000 of each. On all queries together, 500 did about as well (68.2%), but 1,000 keeps more of what the full search finds.

**Time for one search** on QUEST's 325,427 documents, the middle of 7 searches after one to warm up:

| Step | Seconds | Total so far |
|---|---|---|
| Find 1,000 documents by links | 0.2 | |
| Read the full vectors of 2,000 documents, and compare | 0.8 | **1.1: first list** |
| Reread the best 100 with the reranker | 2.1 | **3.3: good first page** |
| Reread the other 200 | 3.6 | **6.9: final list** |

- **Not measured yet:** the time of keyword search itself. In this check, 1,000 random documents stood in for its results.
- **Starting takes about half a minute,** because two models and the links must be loaded. So the tool keeps running between searches.
- **The first 100 matter most for the first page.** Rereading 100 puts 2.8 correct documents in the first 10, rereading 300 puts 2.9 there, and rereading none 2.1. The full 300 matter for finding more: they raise recall@100 from 53% to 61%.

These numbers come from throwaway scripts, for planning only. Step 2 measures them again with a saved script.

## 3. Three ways to build it

| | **A. Our own index** (recommended) | B. [NextPlaid](https://github.com/lightonai/next-plaid) | C. [Qdrant](https://qdrant.tech/documentation/tutorials-search-engineering/using-multivector-representations/) |
|---|---|---|---|
| **What it is** | Links + keywords + full vectors, with the code we have | A search engine for word vectors, by the makers of LateOn. Apache 2.0 | A well-known vector database |
| **For** | Measured above: loses nothing we can see. Most of the code exists and is tested | Compresses vectors to 2 or 4 bits, so much less disk. Adding, deleting and filters are built in | Filters, updates and many users are built in |
| **Against** | 25 GB for QUEST. We maintain it ourselves | Its page doesn't say how close it comes to a full search. A separate server, and our trained model may need converting | Its guide uses word vectors to reorder the results of another search, so we would still need our own first step. It also needs a running server |

**I recommend A.** It keeps the quality we measured, and disk space isn't a problem here (659 GB free). **B is the fallback** if A fails rule 1, or if size starts to matter. PLAN-2.md suggested C, but its strengths are for bigger systems with many users.

For a small collection, up to about 20,000 passages, the tool skips the links and compares everything. That is exact and should still be fast, about 1.5 GB to compare.

## 4. What it can search

1. **The two collections we have:** QUEST's Wikipedia documents and ProSearch's science paragraphs. Their full vectors are already stored.
2. **A folder of your own files:** text, Markdown and PDF. Long files are cut into passages of about 300 words, because the models read only the start of a long text. A result names the file and the passage.

**About your own files:**
- They stay on this laptop. The tool sends nothing anywhere, and its indexes are never committed.
- I only build and test with public files. What you put in is your choice, but keep the project's rule: **no employer data.**
- Scanned PDFs without text can't be read. The tool lists the files it skipped.

## 5. Rules

Fixed by approval, before any score.

| Question | Rule |
|---|---|
| **1. Is the fast search as good?** (decides) | On the 1,620 development queries, with all 300 reread, recall@100 against the full search. Passes if it surely loses less than 2 points on AND queries and over all queries, and less than 3 on each other query type |
| **2. Is it fast enough?** | On QUEST, half of the searches show a reread first page within 4 seconds, and 9 in 10 within 6. Starting up doesn't count |
| **3. Is it the same search?** | With the fast step switched off, the tool gives the same top 100 as the experiment code, on 20 queries |

- **If rule 1 fails, I stop and tell you,** and we decide about NextPlaid.
- **If only rule 2 fails,** the tool still works, and I report what is slow.
- **Rule 1 isn't independent proof.** I chose "1,000 of each" after looking at the same queries. What is still unknown is the score after the reranker.
- **My guess:** rule 1 passes (85%), rule 2 passes (75%; keyword search is the unknown).

**ProSearch, without scores:** I also compare the fast list with the stored full list there, and report how many of the top 100 are the same. That uses no correct answers, so nothing is tuned on that dataset.

## 6. Steps

1. **Smallest working tool.** 500 documents, everything compared, searched from the command line. Includes the check for rule 3.
2. **The fast first step,** checked with rules 1 and 2. **Stop here if rule 1 fails.**
3. **Both big collections.** Build the links and the keyword index for QUEST and ProSearch.
4. **Your own folder.** Read text, Markdown and PDF, cut long files, add new files and remove deleted ones without starting over. Tested with public files.
5. **The web page.** A search box, the list that improves, and the words that matched best marked in each result, so you can see where each condition was found. The marks are a hint, not proof that a condition holds.
6. **Check and write up.** A short guide, the measured speed, and EXPERIMENTS.md. **Then you try about 10 searches of your own** and tell me what is wrong.

Each step ends with working code and tests, so we can stop after any of them.

## 7. Cost

| Part | GPU-hours | Disk |
|---|---|---|
| Rule 1: 1,620 searches, and about 60,000 new pairs for the reranker | about 0.9 | small |
| Links for QUEST and ProSearch | about 0.4 | about 1 GB |
| ProSearch comparison, speed and tests | about 0.4 | small |
| **Total** | **about 2** | about 1 GB more. The vectors it uses, 41 GB, are already there |

- **Your own files:** roughly 0.1 GB for each 1,000 passages.
- **One new library:** `pypdf`, to read PDFs (BSD licence, to be checked when I add it).
- **While it runs,** the tool keeps both models on the graphics card. Close it before a long experiment.

## 8. What it won't do well

- **It is not right about every condition.** Even our best search finds only 61% of the correct documents of AND queries in its top 100, on QUEST's test set. Expect wrong results among the first 10.
- **It is trained on QUEST.** On science papers, training helped by only 2.7 points. On your own files nobody has measured anything.
- **Searches that repeat a document's exact words** may do better with plain keyword search, as on LIMIT+. Here, keywords only help to pick the 2,000 documents. Letting them count in the final order is a possible next test, on development queries only.
- **It needs the graphics card.** Without one, rereading would be far too slow.

## 9. What approval covers

Steps 1 to 6, for about 2 GPU-hours.

**Not covered:**
- Publishing the code or the trained models. QUEST doesn't state a licence for its data, so that needs its own check first.
- Another run on QUEST's test set, scoring ProSearch or LIMIT+ again, or training anything.
- NextPlaid or Qdrant.
- Opening the page to other computers.

## 10. Results (2026-12-26)

| Rule | Result |
|---|---|
| **1. Is the fast search as good?** (decides) | **Passed.** It loses nothing we can measure on any query type |
| **2. Is it fast enough?** | **Passed.** Half of the searches show the reread first page within 3.5 seconds, 9 in 10 within 3.9 |
| **3. Is it the same search?** | **Not fully.** 19 of 20 searches gave the same top 100, the other shared 99 documents. The cause is rounding, not a mistake |

**Rule 1,** recall@100 on the 1,620 development queries:

| Queries | Full search | **The tool** | Difference, points | Allowed loss |
|---|---|---|---|---|
| **AND** (484) | 0.558 | **0.567** | +0.9 (+0.2 to +1.7) | 2 |
| One condition (218) | 0.810 | 0.806 | -0.3 (-1.0 to +0.2) | 3 |
| OR (474) | 0.687 | 0.686 | -0.1 (-0.5 to +0.3) | 3 |
| Contains NOT (444) | 0.471 | 0.477 | +0.6 (+0.2 to +1.1) | 3 |
| **All** (1,620) | 0.606 | **0.610** | +0.4 (+0.1 to +0.7) | 2 |

- **The small gains are not a discovery.** I chose "1,000 of each" after looking at the same queries. The safe reading is: the tool is as good as the full search.
- **Rule 3, explained.** The tool reads one search at a time and the experiments read many together, which rounds differently. With the experiments' batches, all 20 searches gave the same top 100.
- **One search is read differently on purpose.** The experiments cut a search after 32 word pieces, the tool after 128. That changes 1 of the 1,620.

**ProSearch, without correct answers** (1,515 searches): on average, 99.5% of the full search's top 10 and 97.5% of its top 100 are also in the fast list, before the reranker.

**Your own files,** tried with 278 public text, Markdown and PDF files (2,227 passages): adding them took 47 seconds, and updating after a small change 23. A new note was found, and a removed PDF disappeared from the results.

**What I would tell a user:**
- It takes about a minute to start with all three collections, and uses about 3 to 4 GB of memory while it runs.
- NOT is still its weak spot. "Novels set in Kenya that are not written by men" put a novel by a man first.
- Copies of the same text appear as separate results.

**Cost:** about 2.7 GPU-hours, more than the 2 planned: ProSearch's comparison took half an hour and rule 3 ran three times. The collections take 3 GB of disk.
