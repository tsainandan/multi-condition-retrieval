# Plan 14: train the search model on its own mistakes

Status: **set aside on 2026-12-28.** The owner chose the bolder idea instead ([PLAN-15.md](PLAN-15.md)), which reuses sections 2 and 4. Nothing has been trained.

## 1. The question

LateOn, our search model, learned from correct and wrong documents. All the wrong ones came from what it found *before* any training. **Does it find more if it also learns from the wrong documents it finds now?**

This is a known method, not a new idea. I should have done it in test J, our best training.

## 2. Why it could work

I call a wrong document in the first 100 a **new mistake** if untrained LateOn didn't have it in its first 300 for the same search. Training almost never showed it to the model as wrong.

- **More than half of today's first 100 results on AND searches are new mistakes:** 53 of 100. The extra training of [PLAN-13.md](PLAN-13.md) raised that to 63.
- **How many must go?** I took some of them out of today's lists at random, and changed nothing else:

| New mistakes removed | Found on AND, first 100 | Gain, in points |
|---|---|---|
| None (today) | 48.4% | – |
| 10% | 49.0% | +0.6 |
| 20% | 49.9% | +1.5 |
| 30% | 50.7% | +2.3 |
| 50% | 53.4% | +5.0 |

To gain 3 points, the training has to remove about a third of them without pushing correct documents down. That is possible, but not easy.

- **They really are wrong, more often than the old ones.** The trained reranker puts 6% of the new mistakes above a typical correct document, against 19% of the old ones. So they should be cleaner examples to learn from.

## 3. What others found

I read summaries of these papers, not the full texts.

- [ANCE](https://arxiv.org/abs/2007.00808) takes wrong documents from the model being trained and refreshes them again and again.
- [Zhan and others](https://arxiv.org/abs/2104.08051) found that fixed wrong documents soon become too easy and can't replace fresh ones.
- [ColBERTv2](https://arxiv.org/abs/2112.01488), a word-level model like LateOn, was also trained on what the model itself found, refreshed once.
- **A warning:** the authors of [ANCE-Tele](https://arxiv.org/abs/2210.17167) saw models forget 20 to 30% of the training searches they had already learned after a refresh. So half of our wrong documents stay the old ones.

## 4. A check that isn't blind

Last time, the early check showed a gain of 1.3 points, but the search had got worse. It only searched what untrained LateOn had found, so new mistakes couldn't show up.

**The new check searches a random eighth of all documents.** A correct document counts as found if at most 12 wrong ones of that eighth are above it, which stands for the first 100 in all documents.

I tried this on the saved lists of PLAN-13, with 20 different random eighths. The real change was -0.7 points. The new check says -0.5 on average, between -0.8 and -0.1, so it would have stopped that run every time.

## 5. Steps

1. **Code and tests,** then a small run with a few searches.
2. **Collect today's mistakes.** Each part's model from test J searches all documents for the searches it learned from. Its document vectors are already saved.
3. **Round 1:** 200 more training steps for each part, starting from test J's model. Each search gets 2 correct documents, 3 wrong ones from the old source and 3 new mistakes. The learning rate is half of test J's, since the model is already trained. I chose that without testing it.
4. **Collect the newest mistakes.** The model after round 1 searches a random eighth of all documents.
5. **Round 2:** 200 more steps with those.
6. **Early stop.** The new check compares today's model, round 1 and round 2 on the 643 searches kept aside. It uses another random eighth than step 4. All three parts use the same round, the one with the higher average. If it gains less than 1 point, stop.
7. **Search all documents** for the 1,620 development searches.
8. **Reranker.** Today's reranker reads the first 300 documents of the new lists, with today's settings.
9. **Write up,** whatever comes out.

Every search is scored by a model that never saw its conditions. The mistakes come only from each part's own training searches.

## 6. Rules

Fixed by approval, before any score. They are the same as in PLAN-13. "Surely" means the whole 95% interval.

| Question | Rule |
|---|---|
| **1. Does LateOn alone find more on AND searches?** (decides) | At least 3 points more than today's 48.4%, and surely more than 0 |
| **2. Does the full search get better?** | With the reranker, at least 2 points more than today's 55.8% on AND, and surely more than 0 |
| **3. Does it do no harm?** | No type of search surely loses, with or without the reranker |

I also report how many new mistakes are left in the first 100. That shows whether the explanation was right, even if the rules fail.

| Result | Next step |
|---|---|
| **All pass** | I suggest one test-set run, then putting the model into the tool |
| **1 passes, 2 or 3 fails** | We decide together |
| **1 fails or the early stop ends it** | No more changes to how we train these models. What is left is a different kind of search (section 9) or finishing the article |

**My guesses:** rule 1 passes with 30%, rule 2 with 25%. The early stop ends it with about 45%.

## 7. Cost

| Part | GPU-hours | Total so far |
|---|---|---|
| Small run | about 0.1 | 0.1 |
| Collecting mistakes, twice | about 0.5 | 0.6 |
| Two rounds of training, three parts | about 1.2 | 1.8 |
| Checks on the searches kept aside | about 0.8 | **2.6, early stop** |
| Storing and searching all documents, three parts | about 2.6 | 5.2 |
| Reranker | about 0.5 | **about 6** |

The times come from the logs of PLAN-13. The run can continue after a stop and needs 75 GB of disk (568 GB are free). The laptop must stay plugged in, with the lid open.

## 8. Limits

- **QUEST's labels miss correct documents.** While looking at seven random AND searches, I saw at least three documents that count as wrong but clearly meet both conditions, going by their own text. I haven't measured how common that is. It lowers all our scores, and it means that some training examples teach the wrong thing.
- **The judge of "really wrong" is our own reranker.** It learned from the same kind of labels.
- **It isn't independent proof.** I chose this test after many looks at the same development searches.
- The labels weren't checked by hand.

## 9. What this plan is not

It repairs a training that we already have. It isn't a new way to search. A bolder approach needs a plan of its own, but could use two parts of this one: the search for the model's own mistakes, and the check that isn't blind.

## 10. What approval covers

Steps 1 to 9, for at most 7 GPU-hours.

**Not covered:** a test-set run, changing the tool, other training data, and publishing anything.

The numbers in sections 2 and 4 come from `scripts/planning/own_mistakes.py` and are saved in `results/plan14-own-mistakes.json`.
