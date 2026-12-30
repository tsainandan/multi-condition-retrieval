# Plan 13: teach the search model more facts

Status: **finished on 2026-12-28. Rule 1 failed** (section 9).

## 1. The question

LateOn, our search model, learned from about 870 QUEST searches per part. That gave our largest gain so far: from 38.7% to 48.4% on AND searches. **Does it find more if it first learns from 5,000 more searches?**

QUEST's authors published these extra searches. Each has one condition and a list of up to 20 correct documents. They barely helped our reranker (+0.2 points, [PLAN-9.md](PLAN-9.md)), but LateOn never saw them.

## 2. Why it could work for LateOn when it didn't for the reranker

- **LateOn was still learning when we stopped.** From 200 to 400 training steps, it gained 0.6, 1.1 and 1.2 points in the three parts, on searches kept aside. The reranker changed by +0.1, +0.3 and -0.1.
- **The reranker can't fix what LateOn misses.** A normal search gives it 300 documents to read, and those hold only 63% of the correct ones for AND searches.
- **The gain sits in the document vectors** ([EXPERIMENTS.md](../EXPERIMENTS.md), entry 24). The extra lists contain 32,274 different documents, against 12,345 in our development searches.

**A correction.** I said AND may be hard mostly because LateOn misses single facts, since its AND scores are close to its single-condition score multiplied by itself. That isn't a general pattern:

| Search | One condition | Multiplied by itself | Real score, 2 conditions |
|---|---|---|---|
| One vector per document | 58.3% | 33.9% | 38.0% |
| LateOn, untrained | 71.2% | 50.7% | 43.8% |
| LateOn, trained | 75.8% | 57.5% | 53.1% |

Training on QUEST also raised AND by about 10 points and single conditions by only 5. So combining conditions matters too, and step 2 trains that as well.

## 3. What others found

- [LogiCoL](https://arxiv.org/html/2505.19588v1) trains on searches that share conditions at the same time. On QUEST, that gained 1 to 2 points over ordinary training (for example 40.0% to 42.1%). It uses one vector per document.
- [A study that repeats such results](https://arxiv.org/html/2605.03824v1) got 41.9% for LogiCoL on QUEST, but only 1.7% on LIMIT+, a very different dataset. Its authors suspect that the model fits QUEST too closely.
- I found nobody who tried this on a word-level model like LateOn, but I searched only briefly.

**So this isn't a new idea.** It would be a known method applied to a stronger model.

## 4. Steps

1. **Code and tests,** then a small run with a few searches.
2. **First training: the extra searches.** 1,000 steps of 16 searches, one model for all three parts.
   - 5,000 searches with one condition, plus 796 AND searches that we made from them for PLAN-9.
   - **New:** each AND search is trained together with the single searches it is made of. LateOn then sees documents that meet only one of the conditions, and learns that they are wrong for the AND search.
   - Wrong documents come from untrained LateOn's first 300, which are already saved.
3. **Second training: QUEST's own searches,** exactly as before: 400 steps for each of the three parts, at the learning rate that all three chose last time.
4. **Early stop.** Compare all three parts with today's LateOn on the 643 searches kept aside. If the average gain is below 1 point, stop.
5. **Search all documents** for the 1,620 development searches.
6. **Reranker.** Today's reranker reads the first 300 documents of the new lists, with today's settings. Most of them are already scored.
7. **Write up,** whatever comes out.

Every search is scored by a model that never saw its conditions. None of the extra searches shares a condition with any QUEST search, going by their names.

## 5. Rules

Fixed by approval, before any score. Recall@100 is the share of correct documents in the first 100. "Surely" means the whole 95% interval.

| Question | Rule |
|---|---|
| **1. Does LateOn alone find more on AND searches?** (decides) | At least 3 points more than today's 48.4%, and surely more than 0 |
| **2. Does the full search get better?** | With the reranker, at least 2 points more than today's 55.8% on AND, and surely more than 0 |
| **3. Does it do no harm?** | No type of search surely loses, with or without the reranker |

| Result | Next step |
|---|---|
| **All pass** | More examples help. I suggest putting the model into the tool, and write a plan for a much larger source: Wikipedia's own categories |
| **1 passes, 2 or 3 fails** | We decide together |
| **1 fails or the early stop ends it** | More examples of this kind help neither model. I suggest ending the experiments and finishing the article |

**I also report** the gain on correct documents that are in none of the extra lists. 21% of the correct documents of AND searches are in one, so part of a gain could be remembered documents.

**My guesses:** rule 1 passes with 35%, rule 2 with 25%. The early stop ends it with about 40%.

## 6. Cost

| Part | GPU-hours | Total so far |
|---|---|---|
| Small run | about 0.1 | 0.1 |
| First training | about 1.0 | 1.1 |
| Second training, three parts | about 1.2 | 2.3 |
| Check on the searches kept aside | about 0.6 | **2.9, early stop** |
| Storing and searching all documents, three parts | about 2.5 | 5.4 |
| Reranker | about 0.5 | **about 6** |

The times come from the logs of earlier runs. It fits in one night, can continue after a stop, and needs 75 GB of disk (645 GB are free). Nothing is downloaded. The laptop must stay plugged in, with the lid open.

## 7. Limits

- **It isn't independent proof.** I chose this test after many looks at the same development searches. A public number would need a test-set run.
- **Wikipedia's lists have gaps,** so some documents trained as wrong are actually right. That was also true for all earlier trainings.
- **It may fit QUEST more closely** without getting better elsewhere, as the second paper warns.
- The labels weren't checked by hand.

## 8. What approval covers

Steps 1 to 7, for at most 7 GPU-hours.

**Not covered:** using Wikipedia's categories, changing the tool, any run on the test sets of QUEST, ProSearch or LIMIT+, and publishing anything.

## 9. Results

**All three rules fail. The extra searches didn't help LateOn, and nothing changes in the tool.** Numbers are in [EXPERIMENTS.md](../EXPERIMENTS.md), entry 28.

| Found in the first 100 | LateOn alone, today | New | Gain, in points | With the reranker, today | New | Gain, in points |
|---|---|---|---|---|---|---|
| **AND** | 48.4% | 48.3% | **-0.1 (-2.1 to +1.8)**, 3 were needed | 55.8% | 55.3% | **-0.4 (-2.3 to +1.4)**, 2 were needed |
| ONE | 75.8% | 73.5% | **-2.4 (-4.0 to -0.8)** | 81.0% | 79.3% | -1.7 (-3.7 to +0.3) |
| OR | 60.9% | 59.9% | **-1.0 (-2.1 to -0.0)** | 68.7% | 68.3% | -0.4 (-1.3 to +0.5) |
| NOT | 38.2% | 38.1% | -0.2 (-1.3 to +1.0) | 47.1% | 47.7% | +0.5 (-0.5 to +1.6) |

On the correct documents that are in none of the extra lists, LateOn alone lost 0.7 points on AND.

Deeper down it found a little more: in the first 1,000 documents, 2.0 points more on AND (0.3 to 3.6). I had set no rule for that.

**The early stop let it through by mistake.** It saw a gain of 1.3 points on the searches kept aside. But it only searches a small pool: the documents that untrained LateOn found, plus the correct ones. The same effect shows on the development searches: 2.4 points better in such a pool, 0.7 worse in all documents.

**Why it failed.** I looked this up after the results, so it is an explanation, not a test:

- **Training creates mistakes of a new kind.** Of the first 100 results on AND searches, 53 are wrong documents that untrained LateOn didn't have in its first 300. With the extra training, it is 63.
- **The training never corrects them.** All its wrong examples come from untrained LateOn's first 300. The model gets better at telling those apart, and other wrong documents move up.
- **More of the same made that worse.** The model learned its training searches better (loss 0.80 instead of 0.97) and found no more.
- **This was already so in test J,** our best training. I took the wrong examples from untrained LateOn there, and never refreshed them.

**A correction to section 2:** "LateOn was still learning when we stopped" came from the same small pool, so it was weak evidence.

**What I suggest.** The rule said: end the experiments and finish the article. More searches of this kind did fail, for both models. But the reason points to something we haven't tried: wrong examples taken from the trained model's own mistakes. That is a known method, not a new idea. It needs a plan and approval of its own.

**Details fixed while writing the code, before any score:** two of the 16 searches in each step of the first training are AND searches, joined by the single searches they are made of. The first training saves its progress every 100 steps. Documents that the reranker had read before kept their old scores.
