# Plan 5: train the reranker, then shared points, then compare

Status: **the owner asked for both on 2026-12-25**. **Both are finished. M passed, N failed** (section 7). Sections 1 to 6 were written before any score of either test, except for the raised limit below. The owner then approved **option A of section 8** on 2026-12-26. That test, P, is finished too: **the small index can't replace the full one** (section 10). On 2026-12-26 the owner approved **option B**, one test-set run of test M's reranker, and removed the GPU limit for this project. Section 11 fixes its rules. **It passed both** (section 12): 60.9% on AND queries and 64.8% over all test queries. The other options aren't approved.

**Limits:** development queries only, no test set, at most 9 GPU-hours for both (the owner raised it from 8.5 while test M ran, because the reranker reads real documents more slowly than in the speed test). About 33 of the 45 are used.

## 1. The two tests

| | Test M: train the reranker | Test N: shared points |
|---|---|---|
| **Idea** | A **reranker** reads a query and a document together and gives a better order. Teach one with QUEST | A **shared point** stands for one meaning. Documents that say the same thing link to the same point, which makes a graph |
| **Why** | The top 300 of our best search holds 63% of the correct documents of AND queries, but the top 100 holds 48% | The owner's idea. Rare points and points that good documents share could lead to documents we miss |
| **Can't fix** | Documents outside the top 300 | Facts that a document doesn't state |

Both start from **J-trained**, our best search so far: LateOn trained on QUEST (test J). It finds 48.4% on AND queries and 53.0% on all.

**Keeping it honest.** The same three parts as in test J: whatever scores a query never saw one of its conditions. Settings are chosen on the queries kept aside inside each part, never on the scored ones.

## 2. Rules

| Test | Rule |
|---|---|
| M and N | **Passes if** it beats J-trained on AND queries by 3 points of recall@100 or more, with the whole 95% interval above zero |
| M, after the first part | Stop if the average gain over all its queries is zero or less |
| N, second question | Points can replace word vectors if the loss on AND queries is surely under 3 points, as in test K. That would shrink 25 GB to about 0.2 GB |
| Comparison | M against N on the same queries, with a 95% interval |
| Together | Only if both pass: rerank N's results with M's reranker |

## 3. Test M: exact details

- **Model:** [ettin-reranker-400m](https://huggingface.co/blog/ettin-reranker) (May 2026, Apache 2.0). In published tests it scores a little higher than our current 600M reranker (0.609 against 0.594). On this laptop it reads 81 documents per second against 36.
- **Lists:** each part's trained LateOn searches for its own training queries, so the reranker learns on the kind of list it will get.
- **Training:** 400 steps of 8 queries, each with 2 correct documents and 10 wrong ones drawn at random from the top 300. Each correct one should score above all the wrong ones. Learning rate 0.00001. Documents are cut at 512 word pieces.
- **Chosen on the queries kept aside:** the model after 200 or 400 steps, and how much its score counts against LateOn's: 0, 25, 50, 75 or 100%. At 0% nothing changes, so training can lose.
- **Score:** the top 300 of J-trained, reordered, for all 1,620 queries.
- **Cost:** about 5.5 GPU-hours, at most 6.5.

## 4. Test N: exact details

1. **Find the points.** Group the 99.6 million word vectors into 65,536 points, so that similar vectors share one (k-means: 10 rounds on a random sample of 8,000 documents). Also 4,096 and 16,384, to see the trend.
2. **Link.** Each document links to the point nearest to each of its vectors.
3. **Use the points in three ways:**

| Way | What it does | Settings to choose from |
|---|---|---|
| **Points only** | Forget the vectors and search only the links | None. It answers the second question |
| **Rarity** | A query word counts more when few documents link to its point | Strength 0.5 or 1 |
| **Walk** | Search, take the best documents, find the points they share that are rare elsewhere, and search again with those added | 3 or 10 documents; 8, 16 or 32 points; weight 0.1, 0.3 or 0.7 |

- Rarity and walk use the points as extra knowledge and keep the exact vectors for scoring, so they don't pay for lost detail.
- **Chosen on the queries kept aside:** the best of all rarity and walk settings. Plain J-trained is a choice too.
- **Rarity of a point:** log(all documents / documents linked to it).
- **How the walk picks points:** by the number of best documents that link to a point, times its rarity. What it adds to the query is the average of those documents' vectors at that point.
- **Control for the walk:** the same number of points, picked at random from the same documents. Without a gain over this, the sharing isn't what helps.
- **Cost:** about 1.5 GPU-hours, at most 2.

The walk follows [PLAID-PRF](https://arxiv.org/abs/2607.18626) (July 2026). On web search it raised recall@1000 on one of three test sets by 3 points, on one by 1, and lowered it on the third. So points as a graph aren't new, but we found nobody who tried this on QUEST.

## 5. My guesses

- **M:** 3 to 5 points. About 60% likely to pass. LateOn gained 9.7 from the same training data, but the QUEST paper's own trained reranker didn't help it find more.
- **N:** points only loses 3 to 8 points. The best way gains 0 to 2. About 15% likely to pass. Tests C and F were also about using good documents to find more, and both failed.

## 6. What this can't show

- **Neither shows it works beyond QUEST.** That needs a second dataset.
- **Some "wrong" documents are really correct.** QUEST's authors checked a sample of their system's mistakes and judged 29% of them relevant. Training on those can hold both back.
- **A pass isn't proof yet.** Confirming it takes a test-set run, which needs its own approval. About 3.5 of the 45 hours would be left.

## 7. Results

| Test | Result on AND queries | Verdict |
|---|---|---|
| **M: trained reranker** | **+7.4 points** (5.6 to 9.2), from 48.4% to 55.8% | **Passes** |
| **N: shared points, to find more** | +0.3 (-0.7 to +1.4) | **Fails** |
| **N: links instead of vectors** | -0.5 (-2.6 to +1.7) | **Passes for AND only.** Over all query types they lose 6.8 points |
| **M against N** | M is 7.1 points better (5.2 to 8.9) | M wins clearly |

- **M is our best search so far:** 60.6% over all 1,620 development queries, against 53.0% without it.
- **What N shows about the components idea:** linking documents to shared points doesn't find documents we miss. But it stores the meaning in about 0.15 GB instead of 25, with almost no loss on AND queries. For its size, it does far better than merging inside each document (test K), where 32 components needed more space and lost 19 points.
- **Where links fall short:** searches with one condition lose 14 points, and OR searches 13.
- **The combination wasn't run,** because the rule asked for both to pass.
- **Cost:** 7.1 + 1.9 GPU-hours, just under the raised limit of 9. About 42.5 of 45 are used.

Details are in [EXPERIMENTS.md](../EXPERIMENTS.md), sections 14 and 15.

## 8. What could come next. Only option A was approved

Written before test P. Section 10 has the current options.

About 2.5 of the 45 GPU-hours are left.

| Option | Why | Cost |
|---|---|---|
| **A. Small index + reranker.** Rerank the top 300 found by links alone | On AND queries, links alone bring as many correct documents into the top 300 as the full vectors (63.4% and 63.1%). If the reranker does the rest, the index shrinks about 170 times. Over all query types they bring fewer (62.5% and 67.0%), so a loss is likely there | About 1.1 hours on development queries, since many pairs are already scored |
| **B. Test-set run of the reranker** | Confirms the gain, and shows how far we are above the best published result | About 4 hours: training one model, a safety check, then 1,727 queries. It needs a higher limit, about 47 |
| **C. A second dataset** | Shows whether any of this helps outside QUEST | Not estimated |
| **D. Rerank deeper than 300** | The gain was still growing at 300 | About 9 seconds per query at 500 |

**I recommend A first, then B.** A fits in the limit and is the owner's own idea. It also decides which system is worth a look at the test set, which we should use as rarely as possible.

## 9. Test P: small index + reranker

Written on 2026-12-26, before any score of this test. (There is no test O, because it looks like a zero.)

**Question:** can the small index of test N, about 0.15 GB, replace the 25 GB of vectors in front of the trained reranker?

| Step | Detail |
|---|---|
| **Search** | Links alone with 65,536 points, already done in test N. Take the top 300 |
| **Rerank** | Test M's reranker for the same part of the queries, so it never saw their conditions |
| **Mix** | 75% reranker and 25% link score, as all three parts chose in test M. Nothing is tuned here |

**Rules:**

| Question | Rule |
|---|---|
| **Can it replace the full index?** (decides) | Yes, if it loses surely less than 3 points of recall@100 against M-reranked, **both** on AND queries and over all 1,620 queries. "Surely" means the whole 95% interval |
| Is it better than our best search without a reranker? | Yes, if it beats J-trained on AND queries and over all queries, with both intervals above zero |

This time the rule covers all query types. In test N it only looked at AND, which hid large losses elsewhere.

- **My guess:** it loses 0 to 2 points on AND and 3 to 5 over all types, so it probably fails the first rule (75% likely) and passes the second (90% likely).
- **Cost:** about 1.1 GPU-hours, at most 1.5. Pairs that test M already scored are reused.
- **What it can't show:** the speed and size of a real system. Test N's search reads whole files, and the reranker still needs the documents' text.

## 10. Result of test P, and what could come next

| Question | Result | Verdict |
|---|---|---|
| **Can the small index replace the full one?** (decides) | +0.5 points on AND queries (-1.3 to +2.3), but **-4.2 over all types** (-5.2 to -3.3) | **No** |
| Is it better than J-trained, our best search without a reranker? | +7.9 on AND queries (5.7 to 10.0), +3.4 over all types (2.3 to 4.5) | Yes |

- **For AND queries we measured no loss,** with an index about 170 times smaller.
- **Searches with one condition lose 9.7 points and OR searches 9.0.** The links miss those documents before the reranker can read them.
- **Test M stays our best search:** 60.6% over all development queries, against 56.4% with the small index.
- **Cost:** about 1.2 GPU-hours. About 43.7 of 45 are used.

Details are in [EXPERIMENTS.md](../EXPERIMENTS.md), section 16.

**Options. None is approved:**

| Option | Why | Cost |
|---|---|---|
| **B. Test-set run of test M** (full index + reranker) | Confirms the gain, and shows how far we are above the best published result | About 4 hours: training one model, a safety check, then 1,727 queries. The limit would have to rise from 45 to 48 |
| **C. A second dataset** | Shows whether any of this helps outside QUEST | Not estimated |
| **D. Rerank deeper than 300** | On AND queries, J-trained's top 300 holds 63.1% of the correct documents. Reading about 437 instead would hold 69.4% | Not estimated. About 9 seconds per query at 500 |

**I recommend B.** Its rules would be written down before the run. The small index isn't worth a look at the test set, since it failed its own rule.

## 11. One test-set run of the trained reranker. Approved on 2026-12-26

Written before any score of this run.

**Question:** does the reranker's gain hold on queries that played no part in any choice?

### What runs

1. The LateOn that learned from QUEST's 1,297 training queries (PLAN-3.md, section 15) searches for those same queries. That gives the reranker lists to learn from, as in test M.
2. Train one reranker on them: 400 steps, which two of test M's three parts chose, and a weight of 75%, which all three chose. Nothing is chosen anymore.
3. **Check it on the 323 validation queries first.** If reranking doesn't beat the trained LateOn there with the interval above zero, something is broken: stop, and leave the test set closed.
4. Rerank the trained LateOn's top 300 once for all 1,727 test queries. Those lists are saved from the last run.

### Rules

| Claim | Holds if |
|---|---|
| **The reranker's gain is real** (decides) | On AND queries it beats the trained LateOn by 3 points of recall@100 or more with the interval above zero, as in test M, **and** over all 1,727 queries the interval is above zero |
| It beats the best published result we found | The whole 95% interval over all test queries is above 49.5% |

- **Also reported:** each query type, recall@20 and @50, and test queries that share no condition with a training query.
- **The 49.5% was checked again before the run.** We found nothing higher, including a [2026 study](https://arxiv.org/abs/2605.03824) that repeated several methods on QUEST; its best was about 42%.
- **Once only.** Nothing changes after seeing the scores. The test set was used twice before, and those scores chose nothing here.
- **My guess:** +5 to +8 points on AND and +6 to +8 over all queries, so 62 to 64% over all. 90% likely that the first claim holds.
- **Cost:** about 4 GPU-hours. There is no limit anymore, but every cost is still reported.

### What it can't show

- **Whether training made the difference.** We never ran this reranker untrained.
- **Whether it helps outside QUEST.**
- **A fair race with published results.** They searched without a second reading step, except where they say so, and our setup may be worth a few points.

## 12. Result of the test-set run

Both rules of section 11 hold. The full table is in [EXPERIMENTS.md](../EXPERIMENTS.md), entry 17.

| Claim | Needed | Got | Verdict |
|---|---|---|---|
| **The reranker's gain is real** (decides) | AND: 3 points or more, interval above zero. All queries: interval above zero | AND **+8.8** (+6.9 to +10.7). All **+8.8** (+8.1 to +9.6) | **Holds** |
| It beats the best published result we found | Whole interval over all queries above 49.5% | **64.8%** (63.3 to 66.3) | **Holds** |

- **The check on validation queries came first** and passed: +8.7 points (+7.2 to +10.2).
- **New conditions gain less, but clearly:** 6.9 points where no condition was seen in training, 10.2 where one was.
- **My guess was slightly low.** I expected 62 to 64% over all queries.
- **Still open:** how much comes from training, and whether any of it helps outside QUEST. [PLAN-6.md](PLAN-6.md) tested both on other data: training helps there too, by 2.7 points (section 10).
- **Cost:** 4.0 GPU-hours, about 47.7 in total.
