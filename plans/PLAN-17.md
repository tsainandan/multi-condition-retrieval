# Plan 17: does a free language model know what documents leave out?

Status: **finished on 2026-12-29. Rule 1 passed, rule 2 failed: the models know much of what is missing, but only when asked (section 10).**

## 1. The question

Most correct documents don't say everything they are searched for. That is the main reason why our best search misses them, and [PLAN-16.md](PLAN-16.md) showed that extra vectors learned from the collection don't fix it.

A **language model** is the kind of program behind ChatGPT and Claude. It has read a large part of the internet. Smaller, free ones run on this laptop. This plan asks two things, on a small sample:

1. **Does it know?** Asked "does this document fit Flora of Kenya?", can it tell correct documents from the wrong ones near the top?
2. **Does it say so without being asked?** A search tool would let the model write down facts about each document once, before anyone searches. So it has to write "grows in Kenya" without knowing that somebody will look for it.

The first is the easier one. If it fails, the second can't work, and the plan stops.

You dropped facts written by a language model on 2026-12-24. Back then, the question was how to split documents. This is a different use: adding what the text doesn't say.

## 2. What we know already

**I have to correct something.** After PLAN-16 I said that the missing facts probably have to come from outside the document. That was too strong. QUEST had people rate about half of these documents: is the text enough evidence that the document fits the search?

| Correct AND documents that people rated | Complete evidence | Partial or none |
|---|---|---|
| Say every condition | 82% | 18% |
| **Leave a condition unsaid** (838) | **54%** | 46% |

So in about half of the cases, a careful reader sees it anyway. A text that says "native to New Guinea" is enough for "Flora of Papuasia". Our search finds 66% of those documents, against 89% of the ones that say everything and are rated complete.

**How far to trust this:** one person rated each document, and the rated ones are easier. The search finds only 34% of the unrated ones that leave something unsaid.

**What the model has to beat.** I drew 120 AND searches. For each, I took the correct documents that leave something unsaid and 20 random wrong ones, all from the first 300 results. How often does a correct one stand above a wrong one? 50% is a coin toss.

| Today | Correct above wrong |
|---|---|
| The search alone | 72.1% (67.8 to 76.4) |
| **Our trained reranker** | **86.5% (83.8 to 89.0)** |

The numbers come from `scripts/planning/evidence.py` and are in `results/plan17-evidence.json`. The labels weren't checked by hand.

## 3. The two models

| | Small | Large |
|---|---|---|
| Name | [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | [Gemma 4 12B, compressed by Google](https://huggingface.co/google/gemma-4-12B-it-qat-w4a16-ct) |
| Made by | Alibaba | Google |
| Licence | Apache 2.0, reuse allowed | Apache 2.0, reuse allowed |
| Download | 9.3 GB | 10.3 GB |
| Why | Could write for all documents in about a day | The largest I found that fits the graphics card |

Two models from two makers, because PLAN-16 tested only one small model and couldn't say more than that. If the large one doesn't run here, [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) replaces it (19.3 GB, same licence).

Neither gets any training. Both run on this laptop, and nothing is sent anywhere.

## 4. Steps

**Small run:** code, tests, and 20 documents from no development search. I read the answers, fix the wording of the questions, and measure the speed. After that the wording doesn't change.

**Stage 1: does it know?** About 2,700 documents and 7,000 questions.

1. Each model gets a document and one condition, and answers yes or no. How sure it is gives a score. A document's scores for all conditions are multiplied, because all of them must hold.
2. **Reading or remembering?** The small model answers again in two ways: with only the title, and with the text but without the document's name. The large one does the first of these.

The second step matters for your own files. A model may remember a Wikipedia page, but it has never seen your documents. Only what it works out by reading would carry over.

**Stage 2: does it say so by itself?** Only if stage 1 passes. It uses 100 AND searches, drawn at random.

3. The model writes up to 15 short facts per document that a reader could conclude but the text doesn't say: what kind of thing it is, larger places, time, subjects, and who made it. It doesn't see any search. It writes for the correct documents and for one in ten of the wrong ones, all from the first 1,000 results: about 10,000 documents.
4. The facts are stored as extra vectors next to the document's own, which stay as they are. Then the first 1,000 results are sorted again.
5. **Control:** the same with facts swapped between documents of the same search. If that helps as much, the facts aren't the reason.

The small model writes if it passes stage 1, because only it is fast enough for all documents. Otherwise the large one writes, for half of the searches.

## 5. Rules

Fixed by approval, before any score. "Surely" means the whole 95% interval.

| Question | Rule |
|---|---|
| **1. Does it know?** (stop if not) | At least one model puts correct above wrong at least as often as our reranker on the same documents (86.5%) |
| **2. Does it say so by itself?** (decides) | Recall@100 on AND rises by at least 5 points over the search alone, and surely by more than 0 |
| **3. Would it carry over to other files?** | Without the document's name, the small model loses at most 5 points in stage 1 |

Rule 1 is strict on purpose. A model that knows less than our reranker has little to add.

| Result | Next step |
|---|---|
| **1 and 2 pass** | I write a plan to let it write for all documents. Rule 3 decides whether it could go into your tool or only helps on Wikipedia |
| **1 passes, 2 fails** | It knows when asked but doesn't write it down. It could still read the first results of each search, which is slow and close to what others do. We decide together |
| **1 fails** | The free models that fit this laptop don't know enough. Then I suggest we stop looking for a better search and finish the article |

**My guesses:** rule 1 passes with 50%, rule 2 with 20%. The writing is the hard part: "found in the Americas" would have to become "Nicaragua", among many other countries.

## 6. Cost

| Part | GPU-hours | Total |
|---|---|---|
| Small run | about 0.2 | 0.2 |
| Stage 1, small model, three ways | about 0.8 | 1.0 |
| Stage 1, large model, two ways | about 1.2 | **2.2, end of stage 1** |
| Stage 2 | about 1.0 | **3.2** |

These are estimates from the speed of a smaller model, so I ask for **at most 4 GPU-hours**. About 99 have been used so far. It needs about 20 GB of disk and can continue after a stop.

**What a success would cost later:** writing for all 325,000 documents would take the small model about 25 GPU-hours. That is a rough estimate, and the small run will give a better one. It isn't part of this plan.

## 7. Limits

- **The models have read Wikipedia,** and perhaps QUEST itself. A good result could be partly memory. Rule 3 looks at that, but can't rule it out.
- **Some wrong documents may be right.** The labels come from Wikipedia's categories, which have gaps, and weren't checked by hand.
- **Stage 2 only sorts the first 1,000 results again.** Correct documents further down count as missed, and wrong ones further down can't push in. The first makes the result look worse, the second better.
- **The kinds of facts in step 3 fit an encyclopedia.** Other files would need other kinds.
- **It isn't independent proof.** I have looked at these development searches many times.
- **It isn't a new idea.** Letting a model add text to documents goes back to [Doc2query](https://arxiv.org/abs/1904.08375) in 2019, and [ImpliRet](https://arxiv.org/abs/2506.14407) already argues that unsaid facts should be worked out when documents are stored. If it works, the new part is our measurement of how much is lost and won.

## 8. What approval covers

The small run and stages 1 and 2, for at most 4 GPU-hours, with the stop after stage 1. It includes these downloads, all from Hugging Face:

- Qwen3.5-4B, 9.3 GB
- Gemma 4 12B compressed, 10.3 GB, or Qwen3.5-9B, 19.3 GB, if that one doesn't run
- one small library to read the compressed model, kept apart from the project's own ones

**Not covered:** writing facts for all documents, training a language model, a test-set run, changing the tool, and publishing anything.

## 9. Details fixed while writing the code

All before any score on a development search:

- **One in 25 of the wrong documents gets facts, not one in ten,** because writing was slower than planned. That made 4,258 documents instead of about 10,000, and the estimates rougher.
- The models read the first 512 word pieces of a document, like today's search. An answer in stage 2 stops after 128 word pieces.
- **Hiding the name** replaces the title, names in bold, a Latin name in brackets, and rare words of the title with "[name]".
- **I reworded the request for facts** after reading answers about practice documents, because the small model mostly repeated names from the text. I compared two new wordings on 12 of them and kept one.
- Both planned models ran. The large one needed our own small loader instead of the extra library, because the usual one unpacks it to 24 GB. On four layers the loader gives exactly what the official library gives.

## 10. Results (2026-12-29)

**Both models tell correct from wrong documents at least as well as our reranker when asked. When the small one writes facts in advance, the search doesn't get better.**

| Rule | Asked for | Result |
|---|---|---|
| **1. Does it know?** | at least as good as the reranker (86.5) | **passed:** small 88.8, large 90.0 |
| **2. Does it say so by itself?** | at least +5 points on AND | **failed: -4.0 (-8.9 to +1.0)** |
| 3. Would it carry over? | at most 5 points lost without the name | **passed:** +0.1 (-0.9 to +1.1) |

**Stage 1,** 120 searches, 2,734 documents, 6,990 questions. How often a correct document that leaves something unsaid stands above a wrong one:

| | Correct above wrong | Against the reranker |
|---|---|---|
| The search alone | 72.1 (67.8 to 76.4) | |
| Our trained reranker | 86.5 (83.8 to 89.0) | |
| Small model | 88.8 (86.2 to 91.3) | +2.4 (-0.2 to +5.0) |
| Small model, name hidden | 88.9 (86.2 to 91.4) | +2.4 (-0.1 to +5.0) |
| Small model, title only | 62.1 (58.1 to 66.2) | -24.4 (-29.0 to -19.7) |
| **Large model** | **90.0 (87.3 to 92.4)** | **+3.5 (+0.7 to +6.3)** |
| Large model, title only | 62.2 (58.1 to 66.3) | -24.2 (-29.1 to -19.3) |

- **They read, they don't just remember.** The title alone gives little, and the name isn't needed.
- **Only the large model is surely better** than our reranker. The small one passes the rule, but the difference could be chance.
- **The gain comes mostly from documents that nobody rated:** 90.3 for the large model against 83.6 for the reranker. On those rated complete it is no better (92.5 against 92.8). These groups are small, so this is only a hint.

**Stage 2,** 100 searches, 4,258 documents, 15 facts each, written by the small model. Recall@100, guessed from the sample:

| | Recall@100 | Change |
|---|---|---|
| The search alone | 47.9 | |
| **With the document's facts** | **43.9** | **-4.0 (-8.9 to +1.0)** |
| Control: with the facts of another document | 19.4 | -28.5 (-34.9 to -22.1) |

**Why the facts didn't help** (`scripts/planning/knows_why.py`, looked up afterwards):

- **They are rarely the facts that are searched for.** One of a document's facts states an unsaid condition in 7.2% of cases for correct documents, and 3.4% for wrong ones. If all facts of a document count as one text, it is 21.3% against 7.1%.
- **What we read was often true, but beside the point.** For a moth searched as "Insects of Iceland", the model wrote about pests, crops and Hawaii.
- **About half of the facts (53%) only repeat words of the text,** although the model was told not to.
- **Every fact shakes the order a little.** The scores of the first 1,000 results lie close together: they spread by 0.012, and correct documents are ahead by 0.027. Facts add 0.048 to correct and 0.043 to wrong ones, with a spread of 0.016. The small advantage drowns in that. This also explains the big loss with swapped facts.

**A first sign for the top of the results.** This wasn't a rule, and it is a rough guess, because one wrong document in the sample stands for about 14. Of the correct documents that leave something unsaid, this many would have fewer than 20 wrong ones above them:

| Sorted by | Fewer than 20 wrong ones above | Against the reranker |
|---|---|---|
| Our reranker (52.0 when counted with all documents) | 53.5 | |
| Small model | 64.5 | +11.0 (+2.9 to +19.2) |
| Large model | 68.7 | +15.2 (+7.2 to +23.3) |

For fewer than 100 wrong ones, neither is surely better alone (+2.1 and +4.1). Correct documents that say every condition weren't asked about, so this isn't a result for whole searches.

**Checks:** separate code gives the same numbers for stage 1. It scored 95 of the 100 searches of stage 2 again on the processor; the other five have no correct document in the first 1,000. Today's search agrees on all 95, the one with facts on 92, and the average is the same. A steadier measure, how often a correct document stands above a wrong one, says the same: 84.3 without and 81.3 with facts (-3.0, -6.2 to +0.2). The real recall@100 on these searches is 51.8. Guessing it this way gives 50.3 on average, and this draw gave 47.9.

**What went wrong:**

- **I went over your limit.** You allowed 4 GPU-hours, and it took about 4.6: 4.0 for the run and about 0.6 for loading, practice and speed tests. I had estimated 1.2 hours for writing, and it took 1.9. The run had no stop for the limit, and it should have.
- About 10 minutes of that were lost when a practice run filled the graphics card and crawled.

**My guesses were** 50% for rule 1 and 20% for rule 2.

**Limits:** 30 searches are in both stages. One wording per model. Only the small model wrote facts. The models have read Wikipedia and perhaps QUEST. The labels weren't checked by hand. Nothing was run on the test set.

**Next:** the table in section 5 says that we decide together. The one open path is to let a model read the first results of each search. That is a known method and slow: for the first 100 results, about 50 seconds per search with the small model and over 2 minutes with the large one.

**Cost:** about 4.6 GPU-hours, about 104 in total.
