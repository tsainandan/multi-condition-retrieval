# Plan 18: let a language model read the first results

Status: **finished on 2026-12-29. Rule 1 failed narrowly: +4.2 points in the first 20 results on AND, where the rule asked for 5.** Rules 2 and 3 passed (section 10). It used 1.8 of the 2.5 approved GPU-hours.

## 1. The question

[PLAN-17.md](PLAN-17.md) showed that a free language model knows much of what documents leave unsaid, but only when asked. So this plan asks it at the only moment when we know the question: during the search.

Our best search finds and sorts documents as today. Then the small language model from PLAN-17 (Qwen3.5-4B) reads the first 100 results and says for each whether it fits. **Do the first 20 results get better?**

I look at the first 20 because they are what you see. Since the trained reranker, nothing we tried improved them by even half a point.

**This is a known method, not a breakthrough.** [This paper](https://arxiv.org/abs/2310.09497) compares it with other ways of sorting results with a language model. The point is to learn whether it fixes the loss we found, and whether it is worth having in your tool.

## 2. What we know already

From saved results of the development searches (`scripts/planning/first_page.py`, no GPU). The numbers say how many of the correct documents are among the first 20 results:

| Searches | Number | Today | If the first 100 were in perfect order |
|---|---|---|---|
| **AND** | 484 | **38.3%** | **55.8%** |
| One condition | 218 | 68.4% | 81.0% |
| OR | 474 | 48.9% | 68.7% |
| NOT | 444 | 24.6% | 47.1% |

- **There is room:** up to 17.5 points on AND. A perfect order needs the correct answers, so nobody reaches it.
- **A third of the AND searches (34%) show no correct document in the first 20.**
- **For comparison,** our trained reranker brought 9.1 points here.
- **What I expect:** in PLAN-17, 11 points more of the correct documents that leave something unsaid had fewer than 20 wrong ones above them with the small model. In an average search those are about half of the correct documents (49%), so 4 to 7 points overall is my rough guess.

## 3. What is different from PLAN-17

PLAN-17 asked about each condition separately, and took the conditions from QUEST's data. Your own searches don't come with a list of conditions. So this plan first tries the simple way:

> Does this article fit the search "..."? Answer only yes or no.

That is one question per document instead of about 2.6, so it is faster. It also works for OR and NOT. **NOT is interesting:** all our models so far ignore the "not" part, and a language model may understand it.

## 4. Steps

**Step 1: which question?** (about 10 minutes) The small model gets the whole search for the same 2,734 documents as in PLAN-17, where its answers for single conditions are already saved (88.8% correct above wrong). The whole search is used if it loses at most 2 points. Otherwise the main test asks about single conditions, and only on AND searches.

These 120 searches are used only for this choice.

**Step 2: the main test.** The first 100 results of searches that PLAN-17 never touched, drawn at random:

| Searches | Whole search | Single conditions |
|---|---|---|
| **AND** | **150** | 120 |
| NOT | 60 | |
| OR | 40 | |
| One condition | 40 | |

**The new order** is fixed now: the average of a document's place in today's order and its place by the model's answer. Results after the first 100 stay where they are. I also report the model's order alone, and what reading only 20 or 50 results would give. Neither counts for the rules.

## 5. Rules

Fixed by approval, before any score. "Surely" means the whole 95% interval.

| Question | Rule |
|---|---|
| **1. Is the first page better?** (decides) | On AND, the first 20 results hold at least 5 points more of the correct documents (recall@20), and surely more than 0 |
| **2. Does it harm other searches?** | None of the other three types surely loses in the first 20 |
| **3. Is it fast enough to use?** | At most 30 seconds more per search on this laptop, on average |

With the whole search as one question, I expect about 21 seconds. Asking about single conditions would take about 53 and fail rule 3.

I ask for 5 points because a wait of 20 seconds or more should buy about half of what the reranker brought. With 150 searches, the interval will be about 4 points to each side.

| Result | Next step |
|---|---|
| **All three pass** | I write a plan to add it to your tool as an option, and suggest one confirming run on the test set. Each needs your approval |
| **1 passes, 2 or 3 fails** | We decide together. It could be an option for AND searches only |
| **1 fails** | We stop looking for a better search and finish the article |

**My guesses:** rule 1 passes with 45%, rule 2 with 80%, rule 3 with 85%.

## 6. Cost

At the speed measured in PLAN-17, 4.85 questions per second:

| Part | Whole search | Single conditions |
|---|---|---|
| Practice and tests | 0.1 | 0.1 |
| Step 1 | 0.2 | 0.2 |
| Step 2 | 1.7 (AND 0.9, the others 0.8) | 1.8 |
| **Total, GPU-hours** | **about 2.0** | **about 2.1** |

I ask for **at most 2.5 GPU-hours**. Last time I went over your limit, so **this time the script counts every run, practice included, and stops by itself at 2.5.** AND searches come first. If it stops early, I judge the finished searches and say so.

This is more than the 1.5 hours I mentioned, because it also covers the other types of search. AND alone would take about 1.2. About 104 GPU-hours have been used so far. Nothing has to be downloaded.

## 7. Limits

- **Only the small model.** The large one was a little better, but takes about 2.6 times as long. If the small one narrowly fails, the large one would need a new approval.
- **It can't find anything new.** Only 55.8% of the correct AND documents can reach the first 20 this way.
- **It doesn't fit next to your tool yet.** The model needs 8.5 GB on the graphics card and the tool about 4, and the card has 12. A smaller packed version would be needed, which this plan doesn't test.
- **Some wrong documents may be right.** The labels come from Wikipedia's categories and weren't checked by hand. The model may be punished for documents it judges correctly.
- **The model has read Wikipedia.** Hiding the names changed nothing in PLAN-17, but memory can't be ruled out.
- **It isn't independent proof.** I have looked at the development searches many times.

## 8. What approval covers

Steps 1 and 2 with the small model, for at most 2.5 GPU-hours including practice.

**Not covered:** the large model, a test-set run, changing the tool, any download, training, and publishing anything.

## 9. Details fixed before any score

- **The wording.** My first question to the model said that every part of the search has to hold. In practice that was too strict: a clear match got 0.49. I compared three wordings on 40 made-up searches with known answers. They separated right from wrong about equally well (97.8 to 98.5% of the pairs). I kept the one closest to section 3, which also got the most answers right (38 of 40).
- **Ties.** If two documents have the same average place, today's order stays.
- **The clock.** It counts every run from before the model is loaded, and saves the time after each search. The script stops before a search that would go over the limit.

## 10. Results

**Step 1.** For the 120 searches of PLAN-17, asking about the whole search puts a correct document above a wrong one in 88.4% of the pairs, against 88.8% for single conditions (-0.4, -1.8 to +1.0). It lost less than 2 points, so the main test used the whole search.

**Step 2.** All 290 searches were finished. Recall@20, in percent:

| Searches | Number | Today | With the model | Change |
|---|---|---|---|---|
| **AND** | 150 | 34.9 | **39.1** | **+4.2 (+1.5 to +7.3)** |
| NOT | 60 | 22.8 | 24.2 | +1.5 (-3.0 to +4.7) |
| OR | 40 | 47.6 | 48.8 | +1.2 (-1.8 to +4.3) |
| One condition | 40 | 66.1 | 67.3 | +1.3 (-2.2 to +4.8) |

| Rule | Result |
|---|---|
| **1. The first page is better:** at least +5 on AND, surely more than 0 | **Failed.** +4.2, surely more than 0 |
| 2. No other type surely loses | Passed |
| 3. At most 30 seconds more per search | Passed: 19.7 on average, 25.6 at most |

**It is a real gain, but smaller than I asked for.** It is the first thing since the trained reranker that improves the first 20 results on AND. The true gain could be 5 or more, but a rule that bends after the result is no rule.

Not rules, AND only:

| | Change in recall@20 | Change in recall@10 |
|---|---|---|
| Mixed order, 100 read | +4.2 (+1.5 to +7.3) | +2.2 (-0.3 to +4.7) |
| Mixed order, 50 read | +2.9 (+0.8 to +5.4) | +2.9 (+0.7 to +5.2) |
| Mixed order, 20 read | 0 (the same 20 documents) | +2.9 (+1.2 to +4.7) |
| The model's order alone | +1.0 (-3.4 to +5.5) | +0.3 (-3.8 to +4.4) |

**Why it isn't more** (`scripts/planning/judge_why.py`, looked up afterwards):

- **More than half of the AND searches can't get better this way.** In 38 of 150, none of the first 100 results is correct. In 47, all correct ones among them are in the first 20 already. Of the other 65, 27 got better, 7 worse and 31 stayed the same.
- **Among the first 100, the model alone is only about as good as today's order.** It puts a correct document above a wrong one in 80.7% of the pairs, and today's order in 79.0%. PLAN-17 compared with wrong documents from the first 300, which are easier. The two make different mistakes, so mixing them helps (82.4%).
- **It says yes too often:** to 88% of the correct documents, but also to 37% of the wrong ones. Some of those may be right, because nobody checked the labels.
- **It helps where we hoped.** Of the documents that moved into the first 20, 25 correct ones leave a condition unsaid, and 8 such moved out. For correct ones that say everything, it is 6 in and 4 out.
- **A few searches carry the gain.** Without the five that gained most, it would be 1.6 points.

**A different balance wouldn't have settled it.** If the model's place counted 60% instead of 50%, the gain would be 5.1. At 40%, 70% and 80% it is 3.1 to 4.3. Picking the best of nine after seeing them would be choosing by the score, so this doesn't count.

**It seems to understand "not".** In the NOT searches, we compared correct documents with wrong ones that say the unwanted part. The model put the correct one first in about 10 points more of the pairs than today's order (+10.2, +4.3 to +16.2). For the other wrong ones it was +3.5 (-1.0 to +7.9), and the difference between the two is surely above zero (+6.7, +1.9 to +11.5). None of our own models did that. This is from 45 searches with a simple word check, looked up afterwards, and it only moved the first page by 1.5 points, which could be chance.

**Checks:** separate code with its own sorting, recall and intervals gives the same numbers for both steps. The model kept to the form: on average, 99.6% of its next-word chances were on yes or no.

**My guesses were** 45% for rule 1, 80% for rule 2 and 85% for rule 3. The gain I expected was 4 to 7 points.

**Limits:** those of section 7. Nothing was run on the test set, and the tool wasn't changed.

**Next:** the table in section 5 says that we stop looking for a better search and finish the article. The large model is the one variant left. It takes about 2.6 times as long, so about 50 seconds per search, which would fail rule 3. It needs a new approval. **The owner chose to finish the article** (2026-12-29).

**Cost:** 1.8 GPU-hours, practice included. About 106 in total.
