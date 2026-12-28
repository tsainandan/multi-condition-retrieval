# Next plan: beat the standard, from first principles

Status: **the owner approved round 1 (tests F, G and H) and a limit of 45 GPU-hours on 2026-12-24.** The owner removed that limit on 2026-12-26. Section 9 fixes the details. **F and G failed** and **H passed** (section 10). The owner approved **training LateOn** (test J) on 2026-12-25, and it **passed** (section 14). The owner approved **one test-set run** of it the same day (section 15), and **bar 2 is met: 56.0%** (section 16). Section 13 holds an idea for later, not approved yet.
Results so far: [REPORT.md](../REPORT.md). Earlier plan: [PLAN-2.md](PLAN-2.md). Rules: [BRIEF.md](../BRIEF.md).

## 1. What "better than the standard" means

It needs a number, or we can't tell when we've passed it. Recall@100 is the share of correct documents found in the top 100.

| Bar | Number to beat | Where we are |
|---|---|---|
| **1. The usual setup:** keyword and vector search, then a reranker. That is our B10 | 36.9% on development AND queries. The target stays 10 points above it: 46.9% | 43.2%: ahead, but below the target |
| **2. The best published result we found:** T5-Large, trained on QUEST | [47.6%](https://arxiv.org/abs/2305.11694) on all 1,727 test queries | LateOn alone: 46.1% (44.5 to 47.6), measured on 2026-12-24. That is 1.5 points short |

**Correction, 2026-12-25:** we later found a higher published score, 49.5%. See section 16.

**The goal is bar 2:** a test score over all query types whose whole 95% interval is above 47.6%.

**What we can't claim:** that we beat paid services such as OpenAI's or Cohere's. Our rules allow no paid APIs, so they stay untested.

## 2. Starting from first principles

To find a document, four things must all go right. This is where LateOn reranked loses the correct documents on the 484 development AND queries (43.2% are found):

| Step | What goes wrong today | Share lost |
|---|---|---|
| 1. The stored document must contain the answer | Some documents don't state it. QUEST's annotators found only partial evidence for about 30% of the matches they rated | part of the rows below |
| 2. The search must bring it near the top | Beyond LateOn's top 1,000 | 30.1% |
| 3. Something must read it closely | At rank 301 to 1,000, so the reranker never sees it | 16.7% |
| 4. The reader must judge it right | Read by the reranker, but ranked below 100 | 9.9% |

**Most of the loss comes before the reranker reads anything.** We search once, with one fixed question, and never learn from what comes back. A person wouldn't work that way.

Merging LateOn with our other searches won't fix it: that raises the share inside the 300 from 53.2% to 54.1% at best.

## 3. What other fields do

| Field | How they find everything | What we do today | Idea for us |
|---|---|---|---|
| **Legal and medical document review.** Missing one document is costly | Read a few, mark them right or wrong, learn from that, search again | One search, no learning | **F. Learn while searching** |
| **Databases** | Check every condition separately, then keep rows that pass all | One overall score | **G. Check each condition** |
| **Database design** | Fill in useful columns before anyone asks | Store only the text | **I. Notes on each document** |
| **Machine learning** | Practise on examples of the real task | Nothing is trained | **J. Train LateOn** |
| **Expert judges** | Compare candidates side by side | Each document is scored alone | Later, if ranking becomes the main loss |

## 4. Round 1: search smarter

No training and nothing new to store. The baseline is LateOn reranked (E-reranked).

### F. Learn while searching

1. **First look:** the reranker reads LateOn's top 150.
2. **Learn:** fit a tiny model for this one search, using the reranker's scores as right-or-wrong marks and DenseOn's stored vectors.
3. **Second look:** that model scores all 325,427 documents, and the reranker reads its best 150 new ones.

- **The cost per search stays the same:** 300 documents are read, as in E.
- **There is something to learn from:** in 73% of queries the first 150 hold at least one correct document. Those queries account for 67% of all correct documents missing from the first 150.
- **Control:** the same with the marks shuffled. If that does as well, nothing was learned.
- **Evidence:** legal review has used this for years. A close relative, [ReFIT](https://arxiv.org/abs/2305.11744), raised average recall@100 by about 1.4 points over plain reranking with an older one-vector model. One small test with a word-level model showed no gain. We found no test on QUEST.
- **How it differs from our failed test C:** C followed fixed links between similar documents. F learns, for each search, which differences matter, from wrong documents as well as right ones.

### G. Check each condition

The reranker also scores each condition alone. The final score is the average of the whole-query score and the average condition score.

This is your original idea, moved to where it has the best chance. Splitting hurt the first search because one condition matches thousands of documents. Here the list is already short. A [2026 study](https://arxiv.org/abs/2606.08577) gained 6 to 8 points this way (measured on the order of the top 10), but only for four or more conditions. It left queries with two or three unsplit, so ours is an open question as far as we know.

### H. Rerank every query type

Bar 2 covers all query types, and we've only reranked AND. This reranks LateOn's top 300 for the other 1,136 development queries.

### Rules, fixed now

| Test | Keep it if | GPU-hours |
|---|---|---|
| F | It beats E on AND by 3 points or more with the 95% interval above zero, and beats its shuffled control | about 1 |
| G | It beats E on AND by 3 points or more with the interval above zero | about 2.3 |
| H | It beats LateOn alone over all queries with the interval above zero | about 2.2 |

If F and G both pass, they are combined and tested once more under the same rule, against the better of the two.

## 5. Round 2: change what is stored or learned

Each needs its own approval after round 1.

- **I. Notes on each document.** A small local LLM writes down what each document implies, such as its type, place, period and themes, and we search those notes too. This targets step 1 in section 2, which nothing else here does. It is related to the LLM-written facts we dropped, but adds missing information instead of splitting what is there. **Trap:** QUEST's answers come from Wikipedia categories, and an LLM has probably read Wikipedia. It could remember answers that it couldn't work out for private documents. A small trial would measure the cost and the gain first.
- **J. Train LateOn on QUEST.** Training raised [E5-base from 31.0% to 40.0%](https://arxiv.org/abs/2505.19588) and GTE-base from 31.8% to 39.6%. LateOn starts much higher, so expect less. This changes our rule that nothing is trained. **Trap:** 51% of validation queries share a condition with a training query, so a trained model can score well by remembering. The gain must also hold on queries whose conditions never appear in training.

Brute force is the fallback: reranking 1,000 documents instead of 300, or a larger reranker. Both make a search several times slower.

## 6. Keeping it honest

- **More tries mean more lucky wins.** So each test has one fixed rule, no tuning after seeing its score, and failures are logged. F's few settings are chosen on four fifths of the queries and scored on the rest, in rotation, as in stage 1.
- **The test set decides at the end.** Only the final method runs there, once. Scores of the run on 2026-12-24 won't be used to choose anything.
- **When to stop:** if F and G both fail, I'll recommend either I or J, not both. If that fails too, stop and report.

## 7. What needed approval (given on 2026-12-24)

| Item | Change |
|---|---|
| Round 1 | Run tests F, G and H, starting with the 20-query pilot |
| Time limit | From 24 to 45 GPU-hours. About 18 will be used after the test run. Round 1 needs about 6, round 2 up to 14, and a final test run about 5 |

## 8. What I expect

Guesses, written down so we can check them later:

- **F:** 1 to 4 points. It can't help the searches whose first look finds nothing correct.
- **G:** 0 to 3 points, more with three conditions than with two.
- **H:** a clear gain, and around 50% over all types on development queries. That would put bar 2 within reach.

## 9. Round 1: exact details, fixed before any result

The same reranker, instruction and 512-token limit as in B10 and E. Same 484 development AND queries (all 1,620 for H), seed 0. Reranker scores saved by earlier runs are reused.

**F. Learn while searching** (run F-learned)

- **First look:** LateOn's top 150. Their marks are the reranker's scores, between 0 and 1.
- **The tiny model:** ridge regression, a straight-line fit that is held back from extreme answers. It learns one weight for each of the 768 numbers in DenseOn's document vectors. QUEST's correct answers are never used as marks.
- **Second look:** its best 150 documents that weren't read yet, out of the whole collection. The final order of all 300 comes from the reranker alone.
- **Settings to choose from (18):**
  - how strongly the fit is held back: 0.03, 0.3 or 3
  - how much it starts from DenseOn's own query vector: 0, 1 or 4
  - whether its list is merged with the rest of LateOn's list: yes or no
- **How they are chosen:** by the share of correct documents among the 300 read, on four fifths of the queries, then used on the remaining fifth, in rotation. This needs no reranking, so only the chosen settings are reranked.
- **Control** (run F-shuffled): the same, choosing its own settings, but with the 150 marks shuffled within each query.

**G. Check each condition** (run G-conditions)

- LateOn's top 300, as in E. The reranker scores each of QUEST's marked conditions alone, in QUEST's wording.
- Final score = (whole-query score + average of the condition scores) / 2. Nothing is tuned.

**H. Every query type** (run H-all-types)

- LateOn's top 300 for all 1,620 development queries. The AND queries are the same as in E.

**Also reported for each:** recall@20 and recall@50, and 2 and 3 conditions separately. For F, also the share of correct documents among the 300 read.

## 10. Results of round 1

| Test | Recall@100 | Against E-reranked | Verdict |
|---|---|---|---|
| F. Learn while searching | 0.430 | -0.2 points (-1.4 to 0.9) | **Fails** |
| G. Check each condition | 0.419 | -1.3 points (-2.2 to -0.5) | **Fails** |
| H. Rerank every query type | 0.492 over all types, 0.456 for LateOn alone | not comparable: +3.6 points over LateOn alone (2.9 to 4.4) | **Passes** |

Details are in [EXPERIMENTS.md](../EXPERIMENTS.md), sections 9 and 10.

## 11. Train LateOn (test J). Approved on 2026-12-25

F and G tried to use the same models more cleverly. Both failed, so the limit is the models themselves. Section 6 says to recommend one of I and J. **I recommend J.**

### Why J and not I

- **Documents that state everything are missed too.** On AND queries, 40% of the correct documents rated as complete evidence are still outside our top 100. Notes can't fix those, because the text already says enough.
- **Notes do have some room.** Correct documents without complete evidence are found less often: 38%, against 60%. So I stays the next option if J fails.
- **Training has worked on this dataset.** It added about 8 to 9 points to two smaller models (section 5). The best published score also comes from a model trained on it.

### How it works

1. Show LateOn a QUEST query, its correct documents, and wrong documents that it ranks high. Adjust it so the correct ones score higher.
2. Store all documents again with the trained model, then search and rerank as before.

### Keeping it honest

- **Trap:** QUEST reuses conditions. 51% of validation queries and 57% of test queries share one with a training query, so a model could score well by remembering.
- **Fix:** split the 1,620 development queries into three parts that share no conditions. Train on two parts, score on the third, and rotate. Every score then comes from a model that never saw that query's conditions.
- **Also reported:** the gain on correct documents that were never an answer in training.
- **Not every document is labelled.** Some "wrong" documents are really correct, and training on them can hurt.

### Rules, fixed by approval

| Step | Rule |
|---|---|
| 1. Pilot: 20 queries, 500 documents | It runs end to end, and we measure the time |
| 2. First of the three parts | Stop if trained LateOn doesn't beat plain LateOn over all query types with the 95% interval above zero |
| 3. All three parts | Keep it if trained LateOn beats plain LateOn on AND queries by 3 points or more with the interval above zero |
| 4. Rerank | Only if step 3 passes. It must beat E-reranked on AND queries with the interval above zero |

- **Cost:** about 7 GPU-hours, or 2 if it stops at step 2. About 23 of 45 are used once H is done. A final test-set run would take about 5 more, and needs its own approval.
- **It changes one of our rules.** BRIEF.md says we train nothing.
- **My guess:** 2 to 6 points for LateOn alone. It starts much higher than the models that gained 8 to 9.

## 12. Test J: exact details, fixed before any score

- **Three parts:** 541, 540 and 539 queries, with 162, 161 and 161 AND queries. No two parts share a condition.
- **Learning and choosing:** while one part is scored, a sixth of the other two is kept aside to choose settings. It shares no conditions with the queries learned from. That leaves about 850 to 900 queries to learn from.
- **Each training step:** 16 queries, each with 2 correct documents and 6 wrong ones, drawn at random from plain LateOn's top 300. Documents of the other 15 queries count as wrong too, unless they are labelled correct.
- **What is adjusted:** all of LateOn's weights, so that each correct document scores above all the wrong ones. Correct documents don't compete with each other. Score scale and optimizer (AdamW) are those of [LateOn's own fine-tuning](https://arxiv.org/abs/2607.27178).
- **Amount:** 400 steps, so each query comes up about 7 times. Text is cut at 512 word pieces, as in the search.
- **Settings to choose from:** learning rate 0.000005 or 0.00002, after 200 or 400 steps. Plain LateOn is a fifth choice, so training can lose.
- **How they are chosen:** by recall@100 on the queries kept aside. To save time, that search covers only the documents plain LateOn found for those queries, plus their correct ones. This flatters the trained models a little, so it is used for choosing only.
- **The score:** the chosen model stores all 325,427 documents again, and the search covers all of them.

**A warning found while preparing.** The [guide to the training library](https://huggingface.co/blog/train-multi-vector-encoder) fine-tuned the finished LateOn on medical questions, and it got slightly worse at every learning rate. That test used no hard wrong documents and started at a much higher score. Two finished models did gain on QUEST (section 5). So I now think failing is about as likely as passing.


## 13. Idea for later: break the embedding into components

The owner's idea, 2026-12-25. **Nothing here is approved.** Step 1 is now planned in detail in [PLAN-4.md](PLAN-4.md).

**The idea.** One vector is one point in space. A document that says many things gets a blurred point, so its meaning is diluted. Store each component separately, link them in a graph, and search the components.

### What our results say

Share of correct documents found in the top 100, all 1,620 development queries, by document length. Both models are the same size and were trained the same way (test D). Added after seeing the results, so treat it as a hint.

| Document length | One vector per document | One per word piece | Gain, in points |
|---|---|---|---|
| Up to 100 words | 44.0% | 47.0% | +3.1 (1.2 to 4.9) |
| 100 to 200 | 39.9% | 51.2% | +11.3 (9.5 to 13.1) |
| 200 to 400 | 36.7% | 46.6% | +9.9 (8.3 to 11.6) |
| Over 400 (partly cut off) | 31.9% | 38.7% | +6.9 (5.7 to 8.2) |

- **Dilution looks real.** Splitting the vector helps little on short documents, which say few things, and much more on longer ones.
- **It affects documents more than queries.** Splitting queries by condition didn't help (REPORT.md).
- **LateOn is already an extreme version:** one component per word piece, about 300 per document. But those pieces have no names and no links between documents.
- **Links need meaning.** Linking documents that are merely similar made results worse (test C).

### What others found

| Work | Finding |
|---|---|
| [mFAR](https://arxiv.org/abs/2410.20056), 2025 | Documents stored as separate named fields, with the query deciding which fields matter. Recall@20 rose from 56.9% to 66.2% against one field with the same trained model. Its documents already had fields; ours are plain text |
| [PRISM](https://aclanthology.org/2026.findings-emnlp.613/), 2026 | An LLM extracts several "perspectives" per document, and the query weighs them. The closest to this idea. Only its abstract has been read |
| [Proof of the limits of one vector](https://arxiv.org/abs/2508.21038), 2025 | With a fixed vector size, some sets of results can't be returned by any query. Whether that is the main cause in practice is [disputed](https://arxiv.org/abs/2603.29519) |

### What could be new

Components that are **shared between documents**. "Found in Belgium" would be one point linked to every document it's true of. AND then means documents linked to both points, OR to either, and NOT means removing the linked ones. We found no paper that does this on QUEST, after a short search.

### Smallest steps, in order

1. **How many components does a document need?** Merge LateOn's stored vectors into 1, 2, 4, 8, 16 or 32 groups per document and measure recall. No training and no LLM. It could also shrink the 25 GB.
2. **Do named, shared components help?** On a few hundred documents, compare them with the same number of unnamed groups, and with random links.
3. **Only if step 2 wins:** build the storage.

### Honest limits

- **A new database won't find more by itself.** It makes a good method fast. What we store and how we score it decide what is found, so the database comes last.
- **Components must come from somewhere:** an LLM that reads every document (slow, and it may remember Wikipedia) or a trained model.
- **"Any kind of search" is too much to promise.** If a document doesn't state a fact, no way of storing it helps. QUEST can only show whether it works for AND, OR and NOT.

## 14. Results of test J

Recall@100 on development queries. Every query was scored by a model that never saw its conditions.

| Step | Result | Verdict |
|---|---|---|
| Trained LateOn against plain LateOn, AND queries | 0.484 against 0.387: +9.7 points (7.0 to 12.4) | **Passes** |
| The same, reranked | 0.492 against 0.432: +6.0 points (4.0 to 7.9) | **Passes** |

- **Bar 1 is met on development queries.** Trained LateOn alone is 11.5 points above B10 (8.7 to 14.5). The target was 10.
- **Bar 2 can't be judged yet.** Over all query types it scores 53.0% (51.4 to 54.6), against 47.6% for the best published result. But that one is measured on test queries.
- **The reranker is no longer worth its time.** It adds 0.8 points to the trained model (-1.3 to 2.9).

Details are in [EXPERIMENTS.md](../EXPERIMENTS.md), section 11.

## 15. One test-set run of the trained model. Approved on 2026-12-25

**Question:** does LateOn trained on QUEST beat 47.6% over all 1,727 test queries?

### What would run

1. Train one LateOn on QUEST's 1,297 training queries that have correct documents. The settings are those all three parts chose: learning rate 0.00002, 400 steps. Nothing is chosen anymore.
2. Store all documents with it.
3. **Check it on the 323 validation queries first.** If it doesn't beat plain LateOn there with the interval above zero, something is broken: stop, and leave the test set closed.
4. Search once for all 1,727 test queries.

**No reranker.** It added nothing certain on development queries, and it would take hours.

**Why only the training queries?** To compare fairly. The [47.6% model](https://arxiv.org/abs/2305.11694) learned from QUEST's 1,307 training queries plus 5,000 made-up ones, and used the validation queries only to choose settings. We would learn from less.

### Rules

| Claim | Holds if |
|---|---|
| **We beat the best published result we found** (decides) | The whole 95% interval over all 1,727 queries is above 47.6% |
| Training helps on unseen queries | Trained beats plain LateOn, with the interval above zero |
| The original target is met | On AND queries it is 10 points or more above B10, with the interval above zero |

- **Also reported:** each query type, and test queries that share no condition with a training query. 57% do share one. The published model had the same advantage.
- **Once only.** Nothing changes after seeing the scores. The test set was opened once before, for B10, LateOn alone and LateOn reranked. Those scores chose nothing here.
- **Cost:** about 1.5 GPU-hours and 25 GB. About 30 of 45 are used.

### What it can't show

- **The comparison is rough.** Our keyword search scores 3.5 points higher than the paper's on the same test queries, so differences in setup can be worth a few points. A score above about 51% would beat 47.6% by more than that.
- **It is still one dataset.** Someone else's documents would need their own training queries, or the gain may be smaller.
- **Plain LateOn may have seen some of QUEST's Wikipedia text.** Its makers don't publish the final training data.

## 16. Result of the test-set run

Recall@100 on QUEST's test queries. The model first beat plain LateOn on the validation queries by 10.9 points (8.1 to 13.6), so the test set was opened.

| Claim | Result | Verdict |
|---|---|---|
| **We beat the best published result we found** (decides) | **56.0% (54.4 to 57.5)** over all 1,727 queries, against 47.6% | **Holds** |
| Training helps on unseen queries | +9.9 points over plain LateOn (8.8 to 11.0) | Holds |
| The original target is met | AND queries: 52.1% against 37.4% for B10, +14.8 points (11.7 to 17.8) | Holds |

- **The bar should have been 49.5%.** After the run we found [Bool-BERT-large](https://arxiv.org/abs/2503.01753) (2025), which reports that score. Our whole interval is above it too, even after taking off the 3.5 points that differences in setup might be worth. The paper doesn't say which queries it was scored on.
- **On conditions never seen in training, the gain is smaller but certain:** 6.8 points (5.3 to 8.4), against 12.2 on the rest.
- **What we can say:** on QUEST, this beats every published result we found. **What we can't say:** that it beats paid services, or that it works as well on other documents.

Details are in [EXPERIMENTS.md](../EXPERIMENTS.md), section 12.

### What could come next. Nothing here is approved

About 13 of the 45 GPU-hours are left.

| Option | Why | Risk |
|---|---|---|
| **Components** (section 13, step 1) | The owner's idea. Merging stored vectors shows how many components a document needs, and could shrink the 25 GB | May only save space, not find more |
| **Train the reranker** | On AND queries the top 1,000 holds 83% of the correct documents and the top 100 holds 52%, so better ordering could gain a lot | Slow, and the untrained reranker no longer helps |
| **A second dataset** | Shows whether the trained model helps anywhere but QUEST | It may not |
