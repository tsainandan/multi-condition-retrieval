# Plan 10: publish the code and an honest write-up

Status: **finished. The owner approved step 7, and the repository became public on 2026-12-29 (section 12).** Not approved: posting the article anywhere else, asking QUEST's authors, and publishing the models.

## 1. The goal

Put the project where others can read, check and reuse it: **a public code repository on GitHub with a short article in it.** Not a research paper yet (section 7).

**Who it's for:** people who build search for questions with several conditions, and want to know what helps and what doesn't.

## 2. What the article says

| Claim | Evidence | What we must say next to it |
|---|---|---|
| **A trained search model plus a trained reranker finds 64.8% of the correct documents in its top 100** (63.3 to 66.3) | One run on QUEST's 1,727 test queries | The best published score we found is 49.5%, but most published scores come from search alone, without a second model that rereads the results. Our keyword search also scores 3.5 points higher than the QUEST paper's, so our setup may be worth a few points |
| **Several natural ideas failed.** Searching each condition separately, splitting documents into sentences instead of longer chunks, linking documents, and merging word vectors | The first round, and tests C, F, G, K and N, which had rules set beforehand | Development queries, one dataset, mostly short documents. Chunks did beat whole documents. LLM-written facts were never tested |
| **For AND queries, links to shared points find about as much as 25 GB of vectors** and would need about 0.15 GB | Test N: -0.5 points (-2.6 to +1.7) | The 0.15 GB is calculated, not built. Over all query types it loses 6.8 points, so it doesn't replace the full index |
| **Outside QUEST, training helps a little** | +2.7 points on ProSearch, no clear difference on LIMIT+ | We did not show that we beat ProSearch's best published score. On LIMIT+, keyword search beats everything |

- **PLAN-9 doesn't change the first line.** It uses development queries only. If it passes, the article reports it as a development result, unless you approve another test-set run.
- **The article also says** that nobody checked the labels by hand, that the final system was trained once, and that Claude wrote the code and the text while you made the decisions.
- **We can't prove our rules came first.** Nothing was committed while the work went on, so outsiders have to take our word for it. The article says that too.

## 3. One gap to close first

**Readers will ask how much of the 64.8% comes from training. We can't answer that on QUEST,** because we never ran this reranker untrained there. Two runs on the development queries would settle it:

| Run | What it shows |
|---|---|
| Published LateOn + published reranker | What anyone gets without training, and so what the public tool will find |
| Trained LateOn + published reranker | How much of the gain comes from training the reranker |

Both read the best 300 documents of all 1,620 queries, like our trained system. They cost about **4.5 GPU-hours**. There's no pass or fail: the article reports whatever comes out.

## 4. What becomes public

| Public | Not public |
|---|---|
| Code, tests and settings | QUEST's documents and queries. The download script fetches them |
| Scores in `results/` | The trained models, until QUEST's authors say whether that's fine |
| REPORT.md, EXPERIMENTS.md, TOOL.md | CLAUDE.md, which is about working on this laptop |
| BRIEF.md and the plans, without quotes from your messages | Indexes, collections and saved runs (about 200 GB) |

- **Why hold back the models?** QUEST's page puts "all code and models" under Apache 2.0 and says nothing about the data. The two models we started from are Apache 2.0, so only QUEST is unclear. I would write a question for its authors, and you would decide whether to post it.
- **The tool must work without our models.** Today it needs them. I would add settings that use the two published models instead, so anyone can search their own folder after installing.
- **Licence for our code:** Apache 2.0, the same as the models. ProSearch and LIMIT (both CC BY 4.0) and Wikipedia (CC BY-SA 4.0) get credit.

## 5. What I would do

1. **Close the gap** (section 3).
2. **Make the tool work with the published models,** with tests.
3. **Write** a README (what it is, the main table, the limits, how to start) and the article, about 1,200 words. Add the licence.
4. **Clean up:** remove quotes from your messages, and move the plans into their own folder.
5. **Check everything** (section 6).
6. **Show you the result.** You read it on this computer, exactly as others would see it.
7. **Publish only after a second, separate yes from you.**

## 6. It's ready only if all of these hold

| Check | How |
|---|---|
| **Every number is right** | Each number in the README and the article is compared with the saved scores by a separate script |
| **It works for a stranger** | In a fresh copy: install, run the fast tests, and search a small folder with the published models |
| **Nothing private is in it** | Search all files and the git history for email addresses, folder paths, keys and quotes. The one existing commit uses GitHub's no-reply address |
| **No QUEST documents and no trained models are in it** | Compare every file with QUEST's texts, and list all files over 100 KB |
| **"The best published score we found" is still true** | Search again in the same week, and name the date in the article |

**The check of private details already paid off:** two leftover files from my own checks were in the code folder and would have been published. I have moved them out.

## 7. Why not a paper now

- **The method isn't new.** Both models and the way we combine them are known.
- **A fair race is missing.** Other methods would have to run in our setup, with a second reading step too.
- **More evidence is needed:** several training runs, and a clear win on a second dataset.
- **arXiv,** the usual place for such papers, needs a recommendation for first-time authors: an institution's email address or [an author in the field who vouches for you](https://info.arxiv.org/help/endorsement.html).

The article doesn't block a paper later.

## 8. Cost

About 4.5 GPU-hours for section 3, and about an hour of my work for the rest. No money.

## 9. What approval covers

Steps 1 to 6, with my choices above: GitHub, Apache 2.0, plans included without quotes, models held back. Tell me if you want any of them changed.

**Not covered, each needs its own yes:** making the repository public, posting the article anywhere, asking QUEST's authors, publishing the models, and any further test-set run.

**One thing only you can decide:** which name appears as the author.

## 10. Result of steps 1 to 6

**The gap of section 3 is closed.** On the 1,620 development queries:

| Search | Correct documents in the top 100 |
|---|---|
| Both models as published | 50.6% |
| LateOn trained, reranker as published | 57.6% |
| Both trained | 60.6% |

Training adds 9.9 points (8.9 to 11.0), and 2.9 of them come from the reranker. Details are in [EXPERIMENTS.md](../EXPERIMENTS.md), entry 22.

| Check of section 6 | Result |
|---|---|
| Every number is right | `scripts/release_check.py` compares 40 numbers in the README and the article with the saved scores. All agree |
| It works for a stranger | In a fresh copy, installing, the fast tests, adding a small folder, searching and the page all work with the published models. The two models came from this computer's cache, so the download itself was not tried again |
| Nothing private is in it | No email address, folder path, key or quote, also not in the git history |
| No QUEST documents or trained models | No 12 words in a row from any QUEST document, and no QUEST query. Three files are over 100 KB: two with scores and the list of libraries |
| The best published score | Searched again on 2026-12-27: still 49.5%. To be repeated if publishing takes more than a week |

- **The fresh copy found a real fault.** With the published models, the tool asked huggingface.co for news at every start, and got stuck without internet. Now it loads them from this computer, and a search works with the network cut off.
- **The article gained a caveat:** the paper with the 49.5% doesn't say which of QUEST's queries it used.
- **The release check was itself tested:** it found all 11 mistakes planted in a copy.
- **Cost:** 3.7 GPU-hours, plus a few minutes of tests.

## 11. Final edit of the article (2026-12-29)

After PLAN-11 to PLAN-18 the article had grown to 2,764 words, with its main finding in the middle. The owner asked to finish it, read it, and then asked to put the goal and the advice first.

- **The order now:** the goal and the result, what you can do (with the gain and price of each step), why it is still hard, what didn't work, other datasets, how we tested, earlier work, limits.
- **New in it, asked for by the owner:** why embeddings don't solve the problem, dilution (one vector for a whole document blurs its facts), searches with "not", what the brackets mean, and the scores in the first 20 results. The published paper reports 26.6% there.
- **Two facts were corrected:** the gain from training on development searches came from about 900 example searches, not 1,300. And the result for facts written in advance is estimated from a sample.
- **Length:** about 2,800 words with the tables, or about 10 minutes. That is more than the 1,200 planned in section 5, because it covers eight more plans.
- **Numbers:** `scripts/release_check.py` now compares 82 of them with the saved scores. To test it, one digit of every number in the article was changed, one number at a time. It noticed every changed score. It doesn't cover dates, names, settings, sizes, times and numbers from other papers. Those were compared with the report and the log.

## 12. Ready to publish? (2026-12-29)

| Check of section 6 | Result |
|---|---|
| Every number is right | 82 numbers agree with the saved scores |
| It works for a stranger | A new copy with only the files that git would take: installing, all 442 fast tests, adding a small folder, searching it in the terminal and on the page all work with the published models. As before, the two models came from this computer's cache, so the download itself was not tried |
| Nothing private is in it | No email address, folder path or key. No file repeats seven words in a row from the owner's messages |
| No QUEST documents or trained models | No 12 words in a row from any QUEST document. Four files are over 100 KB: two with scores, the log and the list of libraries |
| The best published score | Searched again: still 49.5%. Also read: LogiCoL (42.1% on the original test searches) and RVR (30.5%, over a different collection). Three papers were added to the article |

- **Author:** the owner chose the GitHub username, tsainandan. It is in the article, the README and the licence.
- **The owner approved committing, pushing and making the repository public** on 2026-12-29.
