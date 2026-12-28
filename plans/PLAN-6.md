# Plan 6: does it work outside QUEST?

Status: **approved on 2026-12-26, on one condition:** it starts only if the test-set run of [PLAN-5.md](PLAN-5.md), section 11, passes its deciding rule. **It passed** (section 12 there), so this plan started the same day. **It is finished:** training on QUEST helps a little outside QUEST and doesn't break down (section 10). Sections 1 to 8 were written while the test-set run was still going, and section 9 before any score of this plan.

## 1. The question

Everything so far was trained and tested on QUEST: Wikipedia documents and one style of query. **Does a search trained on QUEST also work better on other documents, or only on QUEST?**

There is a real reason to doubt it. A [2026 study](https://arxiv.org/abs/2605.03824) took LogiCoL, a search model trained on QUEST-style queries:

| Recall@100 (share of correct documents in the top 100) | On QUEST | On LIMIT+, another dataset |
|---|---|---|
| LogiCoL, trained on QUEST-style queries | 42% | **2%** |
| Keyword search (BM25) | 20% | **84%** |
| A model of the same kind as LateOn, not trained on QUEST | 29% | 73% |

Ours could fail the same way. That is worth knowing before we build a tool on it.

## 2. Two datasets

| | **ProSearch** (decides) | **LIMIT+** (stress test) |
|---|---|---|
| **What it is** | Paragraphs from science papers that describe experiments. From [October 2026](https://arxiv.org/abs/2610.41396) | Made-up people and what they like |
| **Documents** | 358,178, in six fields | 50,000 |
| **Queries** | 1,515 | 700 |
| **Conditions** | Mostly 3 to 5, and **all must hold** | 1 to 3, joined by AND, OR and NOT |
| **Correct documents per query** | About 4 to 10 | About 37 |
| **Example** | "Find cyclic voltammetry experiments targeting DCF in phosphoric acid electrolyte." | "Who likes Thin Mints but not the Los Angeles Rams?" |
| **Who decided what is correct** | An LLM. Experts agreed with 89% of a sample | Worked out exactly |
| **Licence** | CC BY 4.0 | The documents: CC BY 4.0. The study's code has no licence, so we make the queries with our own script, from its description |

- **Why ProSearch:** it asks exactly our question, on text very different from Wikipedia. It is about the size of QUEST, so it fits on this laptop. It is newer than our models, so they are unlikely to have learned from it.
- **Why LIMIT+ too:** it is small and its answers are exact. It is also where a model trained on QUEST broke down.

**Looked at and not chosen:**

| Dataset | Why not |
|---|---|
| [STaRK](https://arxiv.org/abs/2404.13207), Amazon part | About 0.9 million long product texts, so roughly 90 GB for each model. A good next step if this one works |
| [Clinical trials](https://www.trec-cds.org/2021.html) | Judged by physicians, but hundreds of trials fit each patient, so recall@100 is low for any method. Queries are whole patient histories |
| [MultiConIR](https://arxiv.org/abs/2503.08046) | Only ranks about ten given documents, not a whole collection |
| Job ads, as in the brief | I found no public set with short searches and known answers. The closest, [PJB](https://arxiv.org/abs/2603.17386), looks for résumés |

## 3. What we compare

| Name | Finds documents with | Reorders the top 300 with |
|---|---|---|
| Keywords | BM25 | - |
| Plain | LateOn as published | - |
| Trained | LateOn trained on QUEST | - |
| **Plain pair** | LateOn as published | The same reranker as published |
| **Trained pair** (our system) | LateOn trained on QUEST | The reranker trained on QUEST |

**Trained pair against plain pair** answers the question, because training is the only difference. It also fills a gap from PLAN-5.md: we never ran this reranker untrained.

**Nothing is tuned.** Everything stays as on QUEST: top 300, documents cut at 512 word pieces, the reranker counting for 75%. No model learns from the new data. Each dataset is run once.

## 4. Rules

Fixed by approval, before any score.

| Question | Rule |
|---|---|
| **1. Does training on QUEST help elsewhere?** (decides) | Trained pair against plain pair, recall@100 on ProSearch. **Helps** if the whole 95% interval is above zero. **Hurts** if it is all below zero. Otherwise no difference was shown |
| **2. Does it break down, as LogiCoL did?** | Yes, if the trained pair surely loses more than 10 points against the plain pair on LIMIT+ |
| **3. Does our system beat published results on ProSearch?** | Yes, if the whole interval of its nDCG@10 is above 0.474, the best published score I found. The best without a reranker is 0.290 |

**nDCG@10** scores the order of the first 10 results, from 0 to 1. ProSearch's paper uses it, so we need it to compare.

**Also reported:** every method on both datasets, each field of ProSearch, each query type of LIMIT+, and LateOn trained against plain without a reranker.

| Outcome | What it means | What I would recommend |
|---|---|---|
| 1 helps, 2 doesn't break | The search is better in general | Build the local tool with the trained models |
| 1 shows no difference | The training only fits QUEST | Build the tool with the published models. Train only where example searches exist |
| 1 hurts, or 2 breaks | The training makes other searches worse | Keep the trained models for QUEST-like data only, and say so in the report |

**My guess:** on ProSearch the trained pair ends within 3 points of the plain one, with 30% for "helps", 30% for "hurts" and 40% for no clear difference. On LIMIT+ the trained LateOn loses something, but it doesn't break down (75% likely). Rule 3 is about as likely to hold as not.

## 5. Steps

1. **Look at the data, no GPU.** Download ProSearch (2.7 GB) and LIMIT. Check the licence files, the counts above, that the texts are included, and whether queries search one field or all six. Read the 0.290 and 0.474 in the paper's own table, because I only have them from a summary. **If something important differs, stop and tell the owner.**
2. **Write the code.** Readers for both datasets, our LIMIT+ queries, and nDCG@10, tested on small hand-worked examples.
3. **Pilot:** 500 documents and 20 queries. It tests the code and measures speed. No conclusion is drawn from its scores.
4. **Run LIMIT+, then ProSearch,** each once.
5. **Check with separate code, write it up, report.**

## 6. Cost

| Part | GPU-hours | Disk |
|---|---|---|
| Vectors of ProSearch, two models | about 1.3 | about 40 GB |
| Vectors of LIMIT+, two models | under 0.5 | a few GB |
| Reranking, about 1.3 million pairs | 4 to 6.5 | small |
| **Total** | **about 6 to 8** | about 45 GB of 700 free |

The range is wide because I haven't measured how fast the reranker reads these shorter texts. The pilot will. The run can be stopped and continued.

## 7. What it can't show

- **ProSearch's answers aren't perfect.** An LLM decided them, among paragraphs picked by matching extracted facts. Correct paragraphs outside that selection count as wrong. That lowers every method's score, though it shouldn't favour one of our pairs.
- **LIMIT+ is artificial.** Matching words is enough there, so keyword search should win. It shows whether a search breaks, not whether it is good.
- **Our LIMIT+ won't be identical to the study's,** so its numbers are a guide, not a contest.
- **The 75% was chosen for the trained reranker.** The plain one might do better with another weight. We will also report both rerankers alone.
- **Two datasets are not everything.** Neither resembles job search.

## 8. What approval covers

Steps 1 to 5: both downloads, the code, the pilot and one full run on each dataset, for about 6 to 8 GPU-hours.

**Not covered:** training on the new data, other datasets, the local tool, or another run on QUEST's test set.

## 9. What step 1 found. Written before any score

**Nothing important differs, so the plan goes on.** The licences, the counts and the published scores are as sections 2 and 4 say, and no correct document is missing from the files. The best published nDCG@10 is 0.474 (table 8 of the paper), and 0.290 for search alone (table 6).

**Small differences:**

- **Search alone also reaches 0.317** in the paper, with questions rewritten by an LLM (table 7). Rule 3 uses 0.474, so it doesn't change.
- **About half of the queries ask for something,** such as "What culture mode is used for MDA-MB-231 cells cultured in DMEM?" There, the thing asked for counts as one of the 3 to 5 conditions.
- **Only the method paragraphs are needed,** so ProSearch takes 0.4 GB instead of 2.7.

**Details the plan left open, fixed now:**

| Detail | Choice | Why |
|---|---|---|
| **Where a query searches** | Only among the paragraphs of its own field | The paper scores each field by itself, and paragraph numbers repeat between fields |
| **What the models read** | The paragraph alone, without its section heading | As in the paper |
| **Length of a query** | Read whole, up to 128 word pieces, by both LateOn versions | LateOn stops after 32. That cut practically nothing on QUEST, but here 17% of the queries would lose their last words |
| **Rule 1** | Average recall@100 over all 1,515 queries | As on QUEST |
| **Rule 2** | Average recall@100 over all 700 queries | The same |
| **Rule 3** | nDCG@10 averaged within each field, then over the six fields. The interval resamples queries within each field | That is how the paper averages |
| **LIMIT+ queries** | The study's seven question types, 100 each, drawn at random (seed 0). Only queries with 1 to 200 correct people count, spread over five equal size ranges as far as possible | From the study's description. It doesn't give the edges of its ranges |

**The pilot** (step 3) ran both datasets from start to end, and separate code got the same scores. As planned, nothing is concluded from them. The reranker reads about 125 LIMIT+ texts or 80 ProSearch paragraphs per second, so both full runs should take about 6 GPU-hours. They started on 2026-12-26 at 11:19, LIMIT+ first:

```bash
uv run python scripts/download_others.py
uv run python scripts/elsewhere.py --config configs/limit.yaml
uv run python scripts/elsewhere.py --config configs/prosearch.yaml
```

## 10. Result (2026-12-26)

**Training on QUEST helps outside QUEST too, but only a little, and it doesn't break down.** Both runs finished on 2026-12-26. All numbers are in [EXPERIMENTS.md](../EXPERIMENTS.md), entry 18.

| Rule | Result | Outcome |
|---|---|---|
| **1. Does training help elsewhere?** (decides) | Recall@100 on ProSearch: 71.6% to 74.3%, **+2.7 points (+2.2 to +3.3)** | **Helps** |
| **2. Does it break down?** | Recall@100 on LIMIT+: 79.1% to 79.5%, +0.4 points (-0.8 to +1.7) | **No** |
| **3. Does it beat published results?** | nDCG@10 on ProSearch: 0.483 (0.467-0.498), against 0.474 | **Not shown.** Ahead on average, but it could be chance |

- **The gain is much smaller than on QUEST.** Training gained LateOn 9.9 points on QUEST's test queries, and 1.0 here. The reranker carries over better: +3.5 by itself.
- **Reranking matters more than training.** On ProSearch the published reranker adds 5.9 points to plain LateOn.
- **Our system isn't the best everywhere.** On LIMIT+, where matching words is enough, keyword search wins by 8.7 points.
- **On LIMIT+ training helps with "but not" and hurts OR:** +11.1 points on "A and B but not C", but -4.3 and -6.1 on the two OR types.
- **Added afterwards:** the trained reranker alone scores 0.502 (0.487-0.517) on ProSearch, wholly above 0.474. Rule 3 named the mix, so it doesn't count.
- **My guess** of within 3 points was right, and so was no breakdown. I gave "helps" only 30%.
- **Cost:** 5.1 GPU-hours, about 52.8 in total, and 36 GB.

**What section 4 recommends for this outcome:** build the local tool with the trained models. LIMIT+ suggests trying keyword search in it too, which we haven't tested with the trained models. **Building needs the owner's approval.** The plan is [PLAN-7.md](PLAN-7.md).
