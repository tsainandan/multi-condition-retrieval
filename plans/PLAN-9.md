# Plan 9: a better order, from more training searches

Status: **finished on 2026-12-27. The deciding rule failed** (section 8). Approved the same day. Sections 1 to 7 were written before any score of this test.

## 1. The question

The reranker is the model that reads each document next to the search and gives it a score. It learned from about 900 searches (1,297 for the version in the tool). **Does it order documents better if it also learns from 5,000 more?**

## 2. Why documents rank too low

This is where the correct documents end up in a deeper search, on the 1,620 development queries:

| Queries | In the top 100 | At 101 to 200 | At 201 to 1,000 | Not read |
|---|---|---|---|---|
| **AND** | 59.6% | 7.9% | 13.4% | 19.0% |
| One condition | 82.1% | 4.1% | 5.0% | 8.8% |
| OR | 71.1% | 6.6% | 8.2% | 14.1% |
| Contains NOT | 50.3% | 9.7% | 14.5% | 25.5% |
| **All** | 63.4% | 7.5% | 11.1% | 18.0% |

So a perfect order could add 21 points on AND queries. **In practice it's less, because many of these documents don't say everything the search asks for:**

- **QUEST's annotators** rated 202 of the 527 low-ranked documents of AND queries. Only 49% showed every condition in full. In the top 100 it's 65%.
- **I read 30 of the short ones in full.** 5 clearly state every condition, and 5 more do if you know, for example, that the Philippines belong to the region "Malesia". The other 20 leave something out. One search asks for 1997 novels, and the page of a correct novel never gives its year.

My estimate is that better reading can win back a third to a half of the 21 points, so roughly **7 to 11 points at most**.

**Long documents aren't the main cause.** The reranker reads only the first 512 word pieces, about 400 words. But of the correct documents it reads for AND queries, 72% of the longest ones (over 1,000 pieces) reach the top 100, and 73% of the shortest (under 250). In between it's 65% to 72%.

**Cheap fixes bring almost nothing.** I tried five on the saved scores, each with several settings. This is the best setting of each, picked after seeing the scores, so the real gain would be smaller:

| Fix | AND, points | All, points |
|---|---|---|
| Another balance between the two models | +0.4 | +0.4 |
| Keyword search counts in the final order | +0.2 | +0.2 |
| Our old reranker as a second opinion (first 300 only) | +0.4 | not measured |
| Your graph idea: a document moves up if its 10 closest neighbours score well | +0.4 | +0.2 |
| A document moves up if it resembles the 10 best results | +0.8 | +0.6, but the first 20 results lose 1.0 |

What is left is a better reader. The numbers in this section come from saved results and throwaway scripts, for planning only.

## 3. Why more training searches

- **Training on the same searches for longer didn't help.** Between 200 and 400 steps, the score on the queries kept aside changed by +0.1, +0.3 and -0.1 points in the three parts. That suggests it needs new examples, not more repetition.
- **They already exist.** QUEST's authors published [5,000 extra training searches](https://github.com/google-research/language/tree/master/language/quest), and we never used them. Each is one Wikipedia category, with the documents in it. [Their paper](https://arxiv.org/abs/2305.11694) says none of these categories is part of a QUEST search.
- **It's a fair comparison.** The paper's best model (47.6%) learned from them too. So far we have used less data than it did.

**The weak point:** each extra search has only one condition, and AND queries decide. The model could get better at judging single conditions without getting better at combining them. Step 1 tries to reduce this.

**What I left out:** a [larger reranker](https://huggingface.co/blog/ettin-reranker) of the same family. In its makers' tests it scores only slightly higher (0.724 against 0.719) and reads less than half as fast.

## 4. What I would do

1. **Get and check the searches.** Download one file of 5.7 MB from QUEST's own storage.
   - Remove every extra search whose condition appears in any QUEST search, including test searches. For that I compare the names of the conditions only, and look at no scores.
   - If many document lists stop at the same length, they were cut short. I leave those out, because the missing documents would count as wrong ones.
   - Where two or three lists share 2 to 20 documents, make an AND search from them, as QUEST's authors did, up to 2,000. The file is small, so the lists are probably short and there may be few.
2. **Small run** on a few searches, to check the code.
3. **First training: the extra searches.** 1,250 steps of 8 searches. The wrong documents come from the top 300 of plain LateOn, our search model before any training on QUEST. One model serves all three parts, because it saw none of their conditions.
4. **Second training: QUEST's own searches,** 400 steps for each part, exactly as before. The step and the balance between the two models are again chosen on queries kept aside.
5. **Stop early if it doesn't help.** After the first part, compare it with today's reranker on that part's 181 queries kept aside. If it isn't better on average, stop.
6. **Score AND queries (484)** with 1,000 documents read. If rule 1 fails, stop. Otherwise score the other 1,136.
7. **If all rules pass, put it into the tool.** Train the final model the same way, on the training queries only. It replaces today's reranker only if it finds more on average on the 323 validation queries, which neither model learned from.
8. **Write up,** whatever the result.

Every query is still scored by models that never saw its conditions.

## 5. Rules

Fixed by approval, before any score. Everything is compared with today's reranker on the same documents. Recall@100 is the share of correct documents in the top 100. "Surely" means the whole 95% interval.

| Question | Rule |
|---|---|
| **1. Does it find more on AND queries?** (decides) | At least 2 points more recall@100 in a deeper search (1,000 read), and surely more than 0 |
| **2. Does it hold in general?** | Surely more than 0 over all 1,620 queries, and no query type surely loses |
| **3. Do the normal search and the first page stay good?** | Recall@100 with 300 read, and the first 20 results with 1,000 read, don't surely lose on AND queries or over all queries |

- **If rule 1 passes but rule 2 or 3 fails,** I don't put it into the tool, and we decide together.
- **If it fails,** I would stop working on the order. The reranker is then probably close to what it can do with these labels.
- **I also report** whether it only remembers documents: the gain on documents that aren't correct for any extra search.
- **My guess:** +1.5 points on AND queries, and a little more on searches with one condition. Rule 1 passes with 40%. **So it's more likely to fail than to pass,** but the early stop limits the cost.

**Not independent proof.** I chose this test after looking at the same development queries. A test-set run would be needed to claim a number publicly.

## 6. Cost

| Part | GPU-hours | Total so far |
|---|---|---|
| Finding wrong documents for the extra searches | about 0.5 | 0.5 |
| First training | about 2.5 | 3.0 |
| Second training and check, first part | about 1.4 | **4.4, early stop** |
| The same for the other two parts | about 2.8 | 7.2 |
| Reading for AND queries, 484,000 pairs | about 2.2 | **9.4, stop if rule 1 fails** |
| Reading for the others, 1,136,000 pairs | about 5.4 | 14.8 |
| Final model for the tool, and its check | about 1.3 | **about 16** |

The times come from the logs of earlier runs. It takes about two nights and can be continued after a stop. The laptop must stay plugged in, with the lid open. A search with the new model takes as long as today.

## 7. What approval covers

Steps 1 to 8, for about 16 GPU-hours, including the download of `train_aug.jsonl` (5.7 MB) from `storage.googleapis.com/gresearch/quest`. The file has no stated licence for its data, like the rest of QUEST, so I won't commit or republish it.

**Not covered:** another run on QUEST's test set, scoring ProSearch or LIMIT+ again, training the search model LateOn on the extra searches, and publishing anything.

**If it passes,** training LateOn on the same searches would be the natural next plan. It could reach the 19% of correct documents that no reranker gets to read.

## 8. Result

**It failed.** On AND queries, the reranker with 5,000 more training searches finds +0.2 points more (-1.3 to +1.6). Rule 1 asked for at least 2, and surely more than 0. So the run stopped there, and the tool keeps its reranker.

| 484 AND queries, 1,000 documents read | Correct documents in the top 100 |
|---|---|
| Today's reranker | 59.6% |
| With the extra searches | 59.8% |

- **My plan had a flaw.** I chose the balance between the two models with 300 documents read, but the rule judges 1,000. Two of the three parts then left LateOn out, which costs about 2 points when 1,000 are read.
- **At today's balance the gain would have been +1.7 points** (+0.3 to +3.0). I looked at that only after the result, and it is still below 2, so it doesn't change the verdict. The extra searches probably help a little.
- **Decision, as planned:** stop working on the order.
- **Cost:** 9.9 GPU-hours. Details are in [EXPERIMENTS.md](../EXPERIMENTS.md), entry 21.
