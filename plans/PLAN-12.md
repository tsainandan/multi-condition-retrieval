# Plan 12: subtract what a search doesn't want

Status: **finished on 2026-12-28. Rule 1 failed** (section 7).

## 1. The question

Searches with "not" are the weakest kind on QUEST. On the 444 development searches with NOT, our trained LateOn finds 38.2% of the correct documents in its first 100 results, and 47.1% after the reranker.

LateOn gives each word of a search its best match in a document and adds the matches up. **That rewards what a document has, but has no direct way to punish it.** In the made-up world, 99.5% of the wrong books on "not" searches had the unwanted fact ([PLAN-11.md](PLAN-11.md), section 13).

**Do we find more if we search for the wanted part and subtract how well a document matches the unwanted part?** Nothing is trained.

*Example:* "Spy novels set in Norway but not about sailing" becomes the match with "spy novels set in Norway" minus a part of the match with "novels about sailing".

## 2. The runs

All use trained LateOn, the 444 development searches with NOT, and the first 1,000 documents LateOn finds today.

| Run | Score of a document |
|---|---|
| **Today** | Match with the whole search |
| **Wanted only** (control) | Match with the wanted part, "not" part left out |
| **Subtract** | Wanted match minus weight × unwanted match |

- **The weight** is one number from a fixed list: 0, 0.1, 0.2, 0.3, 0.5, 0.7 or 1. LateOn was trained in three parts that share no conditions. For each part, the weight is chosen on the other two.
- **The two parts of a search** come from QUEST's own marks. A real search box doesn't have those, so step 3 also tries a simple split at words like "not", "except" and "excluding".

## 3. Steps

1. Code with tests on small hand-worked examples, then a small run with 20 searches.
2. The three runs, search alone.
3. The simple split instead of QUEST's marks.
4. If rule 1 passes: the trained reranker reads the first 300 of "Subtract", as it does today.
5. Write up whatever comes out.

## 4. Rules

| Question | Rule |
|---|---|
| **1. Does subtracting help the search?** | "Subtract" finds at least 3 points more than "Today" in the first 100, with the 95% interval above 0, and more than "Wanted only" |
| **2. Is it still better after the reranker?** | At least 2 points more than today's 47.1%, with the 95% interval above 0 |

- **Both pass:** I suggest adding it to the search tool.
- **Only rule 1 passes:** it helps only a search without a reranker. We decide together.
- **Rule 1 fails:** we drop it.

**My guesses:** rule 1 passes with 40%, rule 2 with 20%. The reranker already understands "not" quite well.

## 5. What it can't do

- **It doesn't help AND searches,** which decide this project. NOT searches are 27% of the development searches, so 3 points there are 0.8 points over all.
- **The idea isn't new.** [Signed MaxSim](https://arxiv.org/html/2607.05803) does something similar. As far as I can tell, it was tested on made-up data only.
- The labels weren't checked by hand.

## 6. Cost and approval

About 1.5 GPU-hours at most, half of it for the reranker in step 4. Approval covers steps 1 to 5.

**Not covered:** training anything, Wikipedia's categories, any run on the test sets of QUEST, ProSearch or LIMIT+, changing the tool, and publishing.

## 7. Results

**Rule 1 fails, so step 4 (the reranker) wasn't run and nothing changes in the tool.** Numbers are in [EXPERIMENTS.md](../EXPERIMENTS.md), entry 27.

| Run, search alone | Found in the first 100 | Gain, in points |
|---|---|---|
| Today | 38.2% | – |
| Wanted only | 39.6% | +1.4 (+0.2 to +2.5) |
| **Subtract** | 39.9% | **+1.7 (+0.3 to +3.1)**, 3 were needed |

**Why:** the unwanted part is usually close to the wanted one, such as a neighbouring region. So correct documents match it slightly better than wrong ones do, and subtracting pushes some of them down too.

**A detail fixed while writing the code, before any score:** a match is the average over the words of a part, not the sum, so that long and short parts count the same.
