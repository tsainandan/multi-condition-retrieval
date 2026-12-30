# Plan 15: a small network that reads every stored document

Status: **finished on 2026-12-28. The deciding rule failed** (section 11): +2.0 points on AND, where it asked for 5. Other types gained more.

## 1. The idea

Today's search has two steps, and each has a problem:

- **LateOn sees all 325,000 documents, but only shallowly.** It stores one vector (128 numbers) per word piece. For each word of the search, it takes the best match in a document and adds these up.
- **The reranker understands a document, but sees only a few.** It reads the text again for every search, 57 documents per second. So it gets 300 to 1,000 of them.

**The idea: a third kind of search, which reads the stored vectors with attention.** Attention is how an LLM looks back at what it has already read. A small network, the **reader**, lets the search look at a stored document, think about what it found, and look again. The text itself is never read again, so it can check every document.

This is the owner's idea from [PLAN-2.md](PLAN-2.md): store documents the way an LLM keeps what it has read, and search with attention. That plan only tested attention without training, "a smarter average". This is the first test in which the attention is learned, and in which the stored vectors are trained for it.

## 2. Why it could work

**The stored vectors know more than today's search gets out of them.** This is from an earlier check ([EXPERIMENTS.md](../EXPERIMENTS.md), entry 24), on 120 AND searches, among documents that LateOn found:

| Way of searching | Correct documents in the best 10% |
|---|---|
| Today: add up the best matches | 58.5% |
| The reranker, which reads the text | 68.7% |
| An ideal search, using the same stored vectors as today | 76.0% |

The ideal search learned from correct answers, which a real search doesn't have. So 76% is an upper limit, not a promise.

**It is fast enough.** An untrained reader of the planned size read 68,000 stored documents per second here, about 1,200 times as many as the reranker. All 325,000 would take about 5 seconds for one search, not counting the time to load them from disk.

**Simple fixes don't get there.** I had said that a strong match on one condition hides a miss on another. **I checked that, and it is mostly wrong.** Making the weakest condition count more gains 0.2 points on AND at best. The wrong documents in the first 100 look to LateOn as if they met every condition. So the reader has to judge each condition better, not just combine them better.

## 3. What speaks against it

- **Few examples.** Each part has about 870 QUEST searches to learn from. The reader starts from nothing, so it may learn them by heart.
- **Others gained little.** [LITE](https://arxiv.org/abs/2406.17968) replaced the adding-up with a small learned network and went from 0.383 to 0.393 on a standard web search test. Its searches are mostly simple ones.
- **Changing only the search side did nothing before** (entry 24, check 2). The gain of test J sits in the document vectors. That is why stage 2 trains those too.

## 4. What exists already

I searched only briefly, and an agent read these papers partly through summaries.

| Work | What it does | What is different here |
|---|---|---|
| [PreTTR](https://arxiv.org/abs/2004.14255), 2020 | Stores half-read documents and finishes reading them for each search | Only reorders a short list |
| [LITE](https://arxiv.org/abs/2406.17968), 2024 | Learns how to add up word matches | Only reorders a short list, one look |
| [Hypencoder](https://arxiv.org/abs/2502.05364), 2025 | Turns the search into a small network and searches everything | One vector per document |
| [MICE](https://arxiv.org/abs/2602.16299), 2026 | A slimmed-down reranker that could use stored documents | Only reorders a short list |
| [Signed MaxSim](https://arxiv.org/abs/2607.05803), 2026 | Lets word matches count against a document, for "not" | Tested on made-up data |

**The parts are known. I found nobody who lets such a reader search a whole collection, or trains it on "and", "or" and "not".** If it works, that claim needs a proper search of the literature first.

## 5. Steps

**The reader starts as today's search.** Its score is LateOn's score plus a learned part that is zero at first. So it can only move away from today's results by learning.

**Stage 1: the reader alone, on today's stored vectors**

1. Code and tests, then a small run with a few searches.
2. **Examples:** QUEST's own training searches, its 5,000 extra ones, and "and", "or" and "not" searches made from those. Their lists give the answers: "A but not B" is list A without list B. About 700 "and" and 1,000 "not" searches can be made this way.
3. **Wrong examples:** what test J's model finds *now* for these searches in all documents, not what an untrained model found. That was the flaw behind [PLAN-13.md](PLAN-13.md).
4. **Four versions for each part:** one look or three, with or without the extra searches. The best one is chosen on the searches kept aside. One look or three also shows whether looking again matters.

**Stage 2: train the storage for the reader**

5. LateOn and the reader learn together, for 400 steps in each of the three parts, starting from test J's model and the reader of stage 1.
6. **Early check** on the 643 searches kept aside, in a random eighth of all documents. This check would have caught the failure of PLAN-13 ([PLAN-14.md](PLAN-14.md), section 4).

**Stage 3: the real test**

7. Store all documents with the new models. The reader reads all of them for the 1,620 development searches.
8. Today's reranker reads the first 300 of the reader's lists.
9. Write up, whatever comes out.

Every search is scored by models that never saw its conditions.

## 6. Rules

Fixed by approval, before any score. The bar is higher than before, because this should be a big step. "Surely" means the whole 95% interval.

| Question | Rule |
|---|---|
| **Stop after stage 1?** | If the reader gains nothing on the searches kept aside |
| **Stop after stage 2?** | If the reader gains less than 3 points there over today's LateOn |
| **1. Does the reader find more on AND searches?** (decides) | At least 5 points more than LateOn's 48.4%, and surely more than 0 |
| **2. Is the whole search better?** | With the reranker, at least 3 points more than today's 55.8% on AND, and surely more than 0 |
| **3. Does it do no harm?** | No type of search surely loses |

I also report "not" searches on their own, one look against three, and what the new stored vectors find without the reader. The last one shows whether the reader helps, or only the extra training.

| Result | Next step |
|---|---|
| **All pass** | A real step forward. I suggest a proper search of the literature, one test-set run, and an article built around it |
| **1 passes, 2 fails** | The reader may still replace minutes of reading with seconds. We decide together |
| **1 fails, or it stops early** | Your idea had a fair test and didn't work with this many examples. I suggest finishing the article |

**My guesses:** rule 1 passes with 25%, rule 2 with 15%. It stops early with about 55%.

## 7. Cost

| Part | GPU-hours | Total so far |
|---|---|---|
| Small run | about 0.2 | 0.2 |
| Collecting wrong examples | about 1.2 | 1.4 |
| Training and choosing the reader | about 1.2 | **2.6, end of stage 1** |
| Training storage and reader together | about 1.3 | 3.9 |
| Check on the searches kept aside | about 0.5 | **4.4, end of stage 2** |
| Storing all documents, three parts | about 2.5 | 6.9 |
| Reading all documents for all searches | about 1.0 | 7.9 |
| Reranker | about 0.5 | **about 8.5** |

Storing, the joint training and the reranker are based on earlier runs. The times for the reader are estimates from the speed test and could be off by a factor of two. It needs 75 GB of disk (568 GB are free) and can continue after a stop. The laptop must stay plugged in, with the lid open.

## 8. Limits

- **One search in the tool would still wait for the disk.** The 25 GB of vectors don't fit on the graphics card. In the tool, the reader would first get a shorter list, for example 20,000 documents. This plan doesn't build that.
- **QUEST's labels miss correct documents,** so some training examples teach the wrong thing.
- **It isn't independent proof.** I chose this test after many looks at the same development searches.
- The labels weren't checked by hand.

## 9. What approval covers

Stages 1 to 3, for at most 10 GPU-hours, with the two stops above. On 2026-12-28, during stage 2, the owner raised the limit to 11.5 GPU-hours, because training and checking were slower than estimated.

**Not covered:** a test-set run, changing the tool, other training data, and publishing anything.

The speed and the check in section 2 come from `scripts/planning/reader_facts.py` and are saved in `results/plan15-reader-facts.json`.

## 10. Details fixed while writing the code

All fixed on 2026-12-28 before any score of a trained reader on real searches, except in the small run that checked the code. They are in `configs/reader.yaml`.

- **What the reader starts from:** each word of the search, its best match in the document, and how good that match is. Then it looks one or three times.
- **How much today's score counts at the start** is read off the extra searches: the value that fits them best. A test in a tiny made-up world showed that a value that is too large keeps the reader from learning.
- **Stage 1 training:** 1,500 steps of 16 searches, each with 4 correct and 20 wrong documents. The documents of the other searches in a step count as wrong too, unless they are correct. With the extra searches, half of each step is QUEST's own and half is one condition, AND, OR and NOT in equal parts.
- **Checks after each third** of the training. So "the best version" of a part is the best of 12: four versions at three points. That makes the gain at the end of stage 1 look a little better than it is. Stage 2 is checked in another random eighth, but on the same searches.
- **Stage 2 training:** each search gets 2 correct and 6 wrong documents, as in test J. For QUEST's own searches, 3 of the wrong ones are the reader's own mistakes in a random eighth of all documents. LateOn learns at half of test J's rate.
- **Checks of the code:** an untrained reader finds the same first 100 documents as today for 16 searches of all documents. Joint training starts with the loss of today's training. In a tiny made-up world, the reader learns "not", which adding up matches gets wrong.

One change was made later, during stage 2: the check after the joint training and the storing of all documents each got their own process, because the first run used too much memory. The numbers stayed the same.

## 11. Results

Recall@100 on the 1,620 development searches. The full tables are in [EXPERIMENTS.md](../EXPERIMENTS.md), entry 30.

| Rule | Asked for | Result | |
|---|---|---|---|
| **1. The reader alone on AND** (decides) | +5 points, surely above 0 | 48.4% to 50.4%, **+2.0** (+0.3 to +3.7) | **failed** |
| 2. With the reranker on AND | +3 points, surely above 0 | 55.8% to 57.2%, +1.4 (-0.1 to +3.0) | failed |
| 3. No type surely loses | | none does | passed |

| Type | Reader alone | With the reranker |
|---|---|---|
| ONE | +2.0 | +0.0 |
| OR | **+6.0** | **+3.2** |
| NOT | **+7.4** | **+4.0** |
| All | **+4.7** (+4.0 to +5.4) | **+2.4** (+1.8 to +3.0) |

**What I read from this**

- **It isn't the breakthrough we wanted.** AND was the goal, and it gained least together with ONE.
- **It is still our best search before the reranker.** The gains on OR and NOT are far from chance.
- **It didn't learn the logic.** If the "not" part is left out, the reader finds just as much. So it learned to ignore the unwanted part, not to exclude it. Swapping "and" and "or" changes little.
- **On AND, the reader itself adds nothing sure.** Of its 2.0 points, 1.3 come from the newly trained vectors, and the 0.7 on top could be chance. In section 2, an ideal search on the stored vectors got much more out of them. That search saw correct answers for the same search, and the reader's training didn't replace that.
- **My early checks had a gap.** They mixed all types, so they couldn't warn about AND.

**Next step, by the rule in section 6:** your idea had a fair test and didn't reach the goal with this many examples. I suggest finishing the article, with this result in it. Before it says that the reader is new, the literature needs a proper search.

It took about 10.6 GPU-hours.
