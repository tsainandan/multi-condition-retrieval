# Experiment log

Newest first. "AND queries" are queries whose documents must meet every condition. They are development queries unless an entry says otherwise. Recall@100 is the share of correct documents found in the top 100. Brackets show 95% confidence intervals.

## 22. How much comes from training? (2026-12-27)

[PLAN-10.md](plans/PLAN-10.md), section 3. There was no rule to pass: the plan was to report whatever came out.

- **Question:** our best search trains two published models on QUEST. How much does each training add?
- **Setup:** `scripts/untrained.py` with `configs/full.yaml`, seed 0, results in `results/full-untrained.json`. The published reranker, never trained by us, reads the best 300 documents of the published LateOn, then of the trained one. As for the trained reranker, each part's balance between the two models is chosen on queries kept aside.

| Recall@100 on development queries | AND (484) | All (1,620) |
|---|---|---|
| Published LateOn | 0.387 | 0.456 |
| Published LateOn + published reranker | 0.447 (0.413-0.481) | 0.506 (0.489-0.523) |
| Trained LateOn | 0.484 | 0.530 |
| Trained LateOn + published reranker | 0.536 (0.502-0.570) | 0.576 (0.561-0.593) |
| **Trained LateOn + trained reranker** | **0.558** (0.523-0.592) | **0.606** (0.590-0.622) |

| What it adds, points | AND | All |
|---|---|---|
| **Both trainings together** | +11.1 (+8.8 to +13.5) | +9.9 (+8.9 to +11.0) |
| Training the reranker | +2.2 (+1.0 to +3.4) | +2.9 (+2.4 to +3.5) |
| The published reranker, on the published LateOn | +6.0 (+4.4 to +7.7) | +5.1 (+4.5 to +5.7) |
| The published reranker, on the trained LateOn | +5.2 (+3.7 to +6.7) | +4.7 (+4.1 to +5.3) |

- **Training LateOn matters more than training the reranker.** Of the 9.9 points, 7.0 come from LateOn (6.0 to 8.0, from the separate recount) and 2.9 from the reranker.
- **Most of what the reranker adds needs no training.** Test M found +7.6 points over all queries for the trained reranker. The published one already gives 4.7 of them.
- **With three conditions, training the reranker adds nothing we can be sure of:** +1.4 (-0.4 to +3.4). NOT queries gain most: +4.7 (+3.8 to +5.7).
- **The balance doesn't explain it.** With both rerankers at 75%, training the reranker adds 2.4 on AND and 2.7 over all.
- **It answers an open question of entry 17,** which could not say how much of the reranker's gain comes from training.
- **For the public tool:** with the published models it can't be expected to reach our best scores. On these queries the published pair finds 50.6%, against 60.6%.
- **Checks:** separate code recounted every average with no difference, and the gains agree. 40 pairs were scored again one at a time in full precision; the largest difference was 0.04, on scores from about -1 to 8. The script was first tested on test M's own scores, and gave back its result.
- **Cost:** 3.7 GPU-hours, so about 76 in total.

## 21. A reranker that also learns from 5,000 extra searches (2026-12-27)

[PLAN-9.md](plans/PLAN-9.md), steps 1 to 6. The rules were fixed in its section 5 before any score.

- **Question:** does the reranker order documents better if it also learns from the 5,000 extra training searches that QUEST's authors published?
- **Setup:** `scripts/extra.py` with `configs/extra.yaml`, seed 0, results in `results/extra.json`. First 1,250 steps on 5,796 searches: the 5,000 extra ones, which have one condition each, and 796 AND searches made from them. Then 400 steps for each part on QUEST's own searches, as in test M. None of the extra conditions appears in a QUEST search. Each query is scored by models that never saw its conditions.
- **Rules, set beforehand:** (1, decides) recall@100 on AND queries, with 1,000 documents read, gains at least 2 points and surely more than 0. (2) Surely more than 0 over all queries, and no query type surely loses. (3) The normal search and the first 20 results don't surely lose. If the first part doesn't gain on its queries kept aside, stop.

| 484 AND queries | Today's reranker | With the extra searches | Difference, points |
|---|---|---|---|
| **1,000 read, top 100** (decides) | 0.596 | 0.598 | **+0.2 (-1.3 to +1.6)** |
| 1,000 read, top 20 | 0.383 | 0.388 | +0.4 (-1.2 to +2.0) |
| 300 read, top 100 | 0.567 | 0.571 | +0.4 (-0.7 to +1.4) |
| 300 read, top 20 | 0.383 | 0.387 | +0.4 (-1.2 to +2.0) |

- **Rule 1 fails, so the run stopped there.** The other 1,136 queries were not scored, rules 2 and 3 were not judged, and the tool keeps its reranker.
- **The early check passed by little:** 58.4% against 57.5% on 181 queries kept aside.
- **With two and with three conditions** the result is the same: +0.4 (-1.6 to +2.5) and -0.1 (-2.3 to +2.0).
- **Added after seeing the result: part of the gain was lost through a flaw in my plan.** The final score mixes LateOn and the reranker. I chose the balance on queries kept aside with 300 documents read, but the rule judges 1,000. Two of the three parts chose to leave LateOn out completely. With 300 documents that costs little; with 1,000 it costs about 2 points. At today's balance (25% LateOn) the new reranker gains **+1.7 points (+0.3 to +3.0)** with 1,000 read, and +0.8 (-0.3 to +1.8) with 300 (`scripts/extra.py --balance`).
- **That doesn't rescue the test.** 1.7 is still below the 2 points that the rule asks for, and I looked at this balance only after the result. The fair reading: 5,000 extra searches probably help a little, less than we asked for.
- **My guess:** +1.5 points and 40% for rule 1. It failed.
- **Checks:** separate code recounted all four rows from the raw scores and got the same differences. 42 pairs were scored again one at a time in full precision (largest difference 0.05). The changed training code gave the same loss as before on a small run. All 294 fast tests pass.
- **What went wrong:** the comparison runs of [PLAN-10.md](plans/PLAN-10.md) should have started by themselves after this one. They didn't, because my waiting command looked for a word that this shell never prints. I started them by hand a minute later.
- **Cost:** 9.9 GPU-hours (first training 2.3, second training 2.7, choosing 1.8, reading 2.3, loading and searching 0.5, small run 0.3), so about 72 in total.
- **Decision:** stop working on the order, as the plan says.

## 20. Reading 1,000 documents instead of 300 (2026-12-26 to 2026-12-27)

[PLAN-8.md](plans/PLAN-8.md), steps 1 to 5. The rules were fixed in its section 4 before any score.

- **Question:** does the tool find more if its reranker reads 1,000 documents instead of 300?
- **Setup:** `scripts/deeper.py` with `configs/deeper.yaml`, seed 0, results in `results/deeper.json`. The tool picks documents as before but keeps the best 1,000. The models and their weights (75% reranker, 25% LateOn) are unchanged and nothing was trained. Each query is searched by models that never saw its conditions.
- **Rules, set beforehand:** (1, decides) recall@100 on AND queries gains at least 2 points, and surely more than 0. (2) Surely more than 0 over all queries, and no query type surely loses. (3) recall@20 doesn't surely lose more than 1 point on AND or over all queries. If 500 documents keep 80% of the gain, build 500.

| Queries | Reads 300 | Reads 500 | **Reads 1,000** | Gain of 1,000, points |
|---|---|---|---|---|
| **AND** (484) | 0.567 | 0.586 | **0.596** | +2.9 (+1.5 to +4.3) |
| AND, 2 conditions (250) | 0.618 | 0.641 | 0.647 | +3.0 (+1.2 to +4.9) |
| AND, 3 conditions (234) | 0.513 | 0.528 | 0.541 | +2.8 (+0.6 to +5.0) |
| One condition (218) | 0.806 | 0.821 | 0.821 | +1.5 (+0.3 to +2.7) |
| OR (474) | 0.686 | 0.702 | 0.711 | +2.4 (+1.7 to +3.2) |
| Contains NOT (444) | 0.477 | 0.496 | 0.503 | +2.5 (+1.7 to +3.5) |
| **All** (1,620) | 0.610 | 0.627 | **0.634** | +2.5 (+1.9 to +3.0) |

- **All three rules pass,** so the step was built, at 1,000: reading 500 keeps only 66% of the gain on AND queries (+1.9 of +2.9).
- **Nothing changes in the first 20 results.** Recall@20 moves by -0.0 points on AND queries (-1.1 to +1.1) and by +0.3 over all (-0.1 to +0.6). The gain is further down the list, so it only helps someone who looks at more than the first page.
- **Most searches stay the same.** Of the 484 AND queries, 78 find more, 373 the same and 33 less.
- **The gain is shrinking.** On AND queries, the next 200 documents add 1.9 points and the 500 after that 1.0. The 1,000 documents hold 81.0% of the correct ones, and the top 100 only 59.6%. So about half of what is missing was read but ranked too low, and reading still more would add little.
- **My guess:** +3 points on AND queries (right); rule 1 65%, rules 2 and 3 80% (all passed).
- **Not independent proof.** The test was chosen after looking at the same development queries.
- **Built:** a "Search deeper" button on the page and `--deep` in the terminal, which show the best 100 results. The tool remembers the reranker's scores of the last search, so the button only reads the 700 new documents. The normal search is unchanged. Times come from `scripts/deeper.py --speed` and are in `results/deeper-speed.json`:

| Seconds, on QUEST | Half | 9 in 10 | Slowest |
|---|---|---|---|
| Normal search (20 searches) | 7.1 | 8.6 | 8.7 |
| "Search deeper" after it (the same 20) | 15.3 | 17.7 | 19.2 |
| `--deep` at once, in the terminal (10 of them) | 21.3 | 23.5 | 24.8 |

- **Checks:** separate code recounted all rules from the raw scores, with the same gains for every query type. All 1,620 queries keep the same first 300 documents and, reading 300, the same top 100 as before. 40 of the new pairs were scored again one at a time (largest difference 0.04 on scores from -0.2 to 6.4, which is rounding). The button and `--deep` gave the same list for 10 of 10 searches. The page was tried in a browser: another search during a deeper one, a narrow layout, and stopping the tool halfway. All 289 fast tests and 17 model tests pass.
- **What went wrong:** my first check of single pairs differed by up to 0.98, because it left out the document's title, which the reranker gets. The saved scores were right. The first timing run stopped at once because of a mistake in the settings file.
- **Cost:** about 6.4 GPU-hours (picking documents 0.6, rereading 5.4, timing and checks 0.4), so about 62 in total.
- **Decision:** finished. Confirming the gain on the test set needs the owner's approval.

## 19. The local search tool (2026-12-26)

[PLAN-7.md](plans/PLAN-7.md), steps 1 to 6. The rules were fixed in its section 5 before any score.

- **Question:** can one search be answered in seconds, instead of almost 3 minutes, without finding less?
- **Setup:** `scripts/tool_check.py` with `configs/tool.yaml`, seed 0. The tool picks 1,000 documents by links to 65,536 shared points and 1,000 by keywords, compares those in full, and rereads the best 100, then 300. Rule 1 uses the three part models, so each query is searched by models that never saw its conditions. The full search is test M of [PLAN-5.md](plans/PLAN-5.md).
- **Rules, set beforehand:** (1, decides) on 1,620 development queries, recall@100 surely loses less than 2 points on AND and over all queries, and less than 3 on each other type. (2) On QUEST, half of the searches show a first page with 100 reread within 4 seconds, and 9 in 10 within 6. (3) Without the fast step, the top 100 equals the experiment code's on 20 queries.

| Queries | Full search | **Tool** | Difference, points |
|---|---|---|---|
| **AND** (484) | 0.558 | **0.567** | +0.9 (+0.2 to +1.7) |
| AND, 2 conditions (250) | 0.607 | 0.618 | +1.1 (+0.1 to +2.1) |
| AND, 3 conditions (234) | 0.505 | 0.513 | +0.8 (-0.3 to +2.0) |
| One condition (218) | 0.810 | 0.806 | -0.3 (-1.0 to +0.2) |
| OR (474) | 0.687 | 0.686 | -0.1 (-0.5 to +0.3) |
| Contains NOT (444) | 0.471 | 0.477 | +0.6 (+0.2 to +1.1) |
| **All** (1,620) | 0.606 | **0.610** | +0.4 (+0.1 to +0.7) |

- **Rule 1 passes.** The top 100 of the two searches share 93 documents on average. The small gains aren't independent proof, because "1,000 of each" was chosen on the same queries.
- **Rule 2 passes** (60 development queries, one after the other, with matching words marked):

| Seconds until shown | Half | 9 in 10 | Slowest |
|---|---|---|---|
| First list | 1.4 | 1.6 | 2.1 |
| **Best 100 reread** | 3.5 | 3.9 | 4.2 |
| All 300 reread | 7.4 | 8.1 | 8.9 |

- **Rule 3 is not fully met.** 19 of 20 queries have the same top 100, the last shares 99. With the queries and documents batched as in the experiment, it is 20 of 20, so the cause is rounding.
- **ProSearch, no correct answers used** (1,515 queries, all six fields searched at once): the fast list holds 99.5% of the full search's top 10, 97.5% of its top 100 and 91.0% of its top 300, before the reranker.
- **My guess:** rule 1 85% (right), rule 2 75% (right). I expected rule 3 to hold.
- **What went wrong, and what changed:**

| Problem | Fix |
|---|---|
| Rule 1 stopped after 94 searches: one document scored 32.2 instead of 31.3 | The experiments cut searches after 32 word pieces and the tool after 128. One of the 1,620 is longer (33). The guard skips only that one |
| Rule 3's check ran out of memory with two sets of models loaded | It now uses two processes, one after the other |
| Opening QUEST needed a lot of memory for a short time | A lookup table for the 65 million links. It opens in 8 seconds instead of 14, with the same lists |
| Little words such as "the" were marked as matches | They are skipped, on both sides |

- **Checks:** separate code recounted rule 1 from the raw scores, with the same recall for every query type and the same top 100 for all 1,620 queries. The page was tried in a browser on all three collections. All 274 fast tests and 17 model tests pass.
- **Cost:** about 2.7 GPU-hours (rule 1 1.1, ProSearch's comparison 0.5, links 0.3, the rest 0.8), so about 55.5 in total. The collections take 3 GB, on top of the 41 GB of vectors they reuse.
- **Decision:** the tool is finished. The owner tried it the same day and found it okay. Guide: [TOOL.md](TOOL.md).

## 18. The trained models on two other datasets (2026-12-26)

[PLAN-6.md](plans/PLAN-6.md), steps 1 to 5. The rules were fixed in its section 4 before any score.

- **Question:** does a search trained on QUEST also work better on other documents, or only on QUEST?
- **Setup:** `scripts/elsewhere.py` with `configs/limit.yaml` and `configs/prosearch.yaml`, seed 0. **ProSearch:** 1,515 queries over 358,178 paragraphs from science papers, in six fields; each query searches its own field. **LIMIT+:** 700 questions we made about 50,000 invented people. The models are the ones from the test-set runs, unchanged. The "plain" pair is the same LateOn and the same reranker as published, so training is the only difference. Nothing was tuned, and each dataset was run once.
- **Rules, set beforehand:** (1, decides) training helps elsewhere if the trained pair's recall@100 on ProSearch is above the plain pair's, with the whole interval above zero. (2) It breaks down if it surely loses more than 10 points on LIMIT+. (3) It beats the best published result on ProSearch if the whole interval of its nDCG@10 is above 0.474.

| Search | ProSearch, recall@100 | ProSearch, nDCG@10 (average of the fields) | LIMIT+, recall@100 |
|---|---|---|---|
| Keywords (BM25) | 0.479 (0.460-0.499) | 0.245 (0.230-0.260) | **0.882 (0.865-0.898)** |
| Plain LateOn | 0.657 (0.639-0.674) | 0.362 (0.346-0.377) | 0.745 (0.721-0.769) |
| Trained LateOn | 0.667 (0.649-0.684) | 0.370 (0.354-0.385) | 0.745 (0.722-0.768) |
| Plain pair | 0.716 (0.700-0.732) | 0.442 (0.427-0.458) | 0.791 (0.768-0.812) |
| **Trained pair** (our system) | **0.743 (0.728-0.759)** | **0.483 (0.467-0.498)** | 0.795 (0.774-0.816) |
| **Trained pair against plain pair**, points | **+2.7 (+2.2 to +3.3)** | - | +0.4 (-0.8 to +1.7) |

- **Rule 1: training helps.** +2.7 points. All six fields gain, from +1.3 (organic synthesis) to +5.7 (immunotechnology), each with its interval above zero.
- **Rule 2: it doesn't break down.** +0.4 points on LIMIT+.
- **Rule 3: not met.** 0.483 is above 0.474, but its interval starts at 0.467, so the lead could be chance.
- **Most of what LateOn learned stays on QUEST.** Training gained LateOn 9.9 points over all of QUEST's test queries, but 1.0 here (0.4 to 1.5). The reranker carries over better: by itself, trained against plain, +3.5 (2.8 to 4.1).
- **Reranking helps more than training.** On ProSearch the published reranker already adds 5.9 points to plain LateOn (5.2 to 6.7).
- **Keyword search wins on LIMIT+,** by 8.7 points (6.5 to 11.0) over our system. On ProSearch it loses by 26.4 (24.9 to 28.0).
- **On LIMIT+ training changes what the search is good at:**

| LIMIT+ question type (100 each) | Keywords | Plain pair | Trained pair | Trained against plain, points |
|---|---|---|---|---|
| One thing | 0.925 | 0.950 | 0.930 | -2.0 (-5.0 to +0.0) |
| A and B | 0.776 | 0.790 | 0.777 | -1.2 (-2.5 to -0.2) |
| A and B and C | 1.000 | 1.000 | 0.999 | -0.1 (-0.3 to +0.0) |
| A or B | 0.968 | 0.871 | 0.828 | -4.3 (-7.2 to -1.6) |
| A or B or C | 0.943 | 0.747 | 0.686 | -6.1 (-8.9 to -3.5) |
| A but not B | 0.965 | 0.565 | 0.620 | +5.5 (-0.5 to +11.5) |
| A and B but not C | 0.598 | 0.611 | 0.722 | +11.1 (+7.5 to +15.0) |

- **My guess:** within 3 points on ProSearch (right), 30% for "helps"; 75% for no breakdown (right); rule 3 about even (not met). I expected the trained LateOn to lose something on LIMIT+. Its recall@100 didn't change, but its nDCG@10 fell by 3.4 points (2.0 to 4.8).
- **Added after seeing the result:**
  - The trained reranker alone, without LateOn's 25%, scores 0.502 (0.487-0.517) on ProSearch, wholly above 0.474. Rule 3 named the mix, so this doesn't count as meeting it. Choosing the weight from this score would be tuning on ProSearch.
  - Our keyword search scores 0.245 there, the paper's 0.145. The reason is how text is split into words: splitting only at spaces gives 0.146 on our copy, and close to the paper's score in every field. So we score the same task.
- **Limits:**
  - An LLM decided ProSearch's correct answers, and experts agreed with 89% of a sample.
  - The published 0.474 comes from much larger models (8 billion parameters each) that rerank 100 paragraphs. Ours are smaller, but rerank 300.
  - The 75% was chosen for the trained reranker. With the rerankers alone the gain is larger, so that weight doesn't explain it.
  - 160 of the LIMIT+ questions have more than 100 correct people, so the highest possible recall@100 there is 0.940.
- **Checks:** separate code recounted every score and redid the mixing, with the same top 100 for all 2,215 queries and both pairs. 720 pairs were scored again in full precision; the largest difference was 0.05, on scores of about 1 to 11.
- **Cost:** 5.1 GPU-hours (4.0 ProSearch, 1.0 LIMIT+, under 0.1 for the pilots), so about 52.8 in total. The indexes take 36 GB. Reranking takes about 3.1 seconds per ProSearch query. Scores are in `results/prosearch-elsewhere.json` and `results/limit-elsewhere.json`.
- **Decision:** the plan's table recommends building the local tool with the trained models. That needs the owner's approval.

## 17. The trained reranker on the test set (2026-12-26)

The approved test-set run of test M's reranker. The rules were fixed in [PLAN-5.md](plans/PLAN-5.md), section 11, before any score of this run.

- **Question:** does the reranker's gain hold on queries that played no part in any choice?
- **Setup:** `scripts/final_reranker.py --config configs/full.yaml --test configs/test.yaml --final`, seed 0. One reranker learned from QUEST's 1,297 training queries for 400 steps. It reorders the top 300 of the trained LateOn from section 12's test-set run, whose saved results didn't change. The reranker counts for 75%, LateOn for 25%.
- **Check before opening the test set:** on the 323 validation queries it had to beat the trained LateOn for certain. It did: 0.564 to 0.651, +8.7 points (+7.2 to +10.2).
- **Rules, set beforehand:** (1, decides) the gain is real if AND queries gain at least 3 points with the interval above zero, **and** the interval over all queries is above zero. (2) It beats the best published result we found if the whole interval over all queries is above 0.495.

Recall@100 on all 1,727 test queries, and differences in points:

| Test queries | Trained LateOn | **With the trained reranker** | Difference |
|---|---|---|---|
| **AND** (507) | 0.521 | **0.609 (0.576-0.641)** | **+8.8 (+6.9 to +10.7)** |
| 2 conditions (271) | 0.531 | 0.606 (0.564-0.648) | +7.5 (+5.0 to +10.1) |
| 3 conditions (236) | 0.510 | 0.612 (0.563-0.661) | +10.2 (+7.4 to +13.3) |
| One condition (260) | 0.729 | 0.785 (0.750-0.820) | +5.6 (+4.0 to +7.2) |
| OR (512) | 0.632 | 0.722 (0.703-0.741) | +9.0 (+8.2 to +10.0) |
| Contains NOT (448) | 0.423 | 0.527 (0.499-0.554) | +10.4 (+9.4 to +11.5) |
| **All** (1,727) | 0.560 | **0.648 (0.633-0.663)** | **+8.8 (+8.1 to +9.6)** |

- **Both rules pass.** The gain is real, and the whole interval is above the best published result we found, by 15.3 points on average.
- **It also helps near the top.** Over all queries, recall@20 goes from 0.341 to 0.449 and recall@50 from 0.465 to 0.570.
- **It helps on new conditions too, but less.** The 739 test queries that share no condition with a training query gain 6.9 points (5.9 to 8.0), to 0.717. The other 988 gain 10.2 (9.3 to 11.2), to 0.596.
- **My guess:** +5 to +8 on AND, +6 to +8 over all queries, 62 to 64% over all. All three came out slightly higher than I guessed.
- **Added after seeing the result:**
  - 873 queries got better, 760 stayed the same and 94 got worse.
  - 82 test queries have exactly the same correct documents as a training query, and 4 use the same words. Without them the scores are the same: 0.560 and 0.648.
  - Counting only documents that are never correct for a training query, the gain is 8.6 points (7.7 to 9.5).
  - On AND queries it is 23.6 points above B10 (20.7 to 26.5), the best method of the first round.
- **Limits:**
  - **We can't say how much comes from training.** We never ran this reranker untrained. [PLAN-6.md](plans/PLAN-6.md) does, on other data.
  - **One dataset.** Nothing here shows that it helps outside QUEST.
  - **Not a fair race with published results.** Our keyword search scores 3.5 points higher than the QUEST paper's, so our setup may be worth a few points. Taking 3.5 off still leaves 0.613 (0.598-0.628). Most published scores also come without a second reading step.
  - **It is slow:** about 5.4 seconds per query to read 300 documents.
- **Checks:** separate code recounted every score and redid the mixing, with the same top 100 for all 1,727 queries. 360 pairs were scored again in full precision; the largest difference was 0.14, on scores of about 0 to 10.
- **Cost:** 4.0 GPU-hours (0.9 training, 0.5 validation, 2.6 test), so about 47.7 in total. The owner removed the limit. Scores are in `results/test-final-reranker.json` and `results/full-final-reranker.json`.
- **Decision:** trained LateOn plus the trained reranker is our best search. The deciding rule passed, so PLAN-6.md starts.

## 16. Small index with the trained reranker (2026-12-26)

Test P of [PLAN-5.md](plans/PLAN-5.md). The rules were fixed in its section 9 before any score.

- **Question:** can test N's links, about 0.15 GB, replace the 25 GB of word vectors in front of test M's reranker?
- **Setup:** `scripts/small.py --config configs/full.yaml`, seed 0, all 1,620 development queries. Take the top 300 by links alone (65,536 points), then rerank with test M's model for that part of the queries. The final score counts the reranker for 75% and the links for 25%. Nothing was tuned.
- **Rules, set beforehand:** (1, decides) the links can replace the vectors if the loss against the full index with the same reranker is surely under 3 points, on AND queries **and** over all types. (2) It beats J-trained on both, with both intervals above zero.

Recall@100, and differences in points:

| Queries | Links alone | J-trained | Full index, reranked | **Links, reranked** | Against full index, reranked | Against J-trained |
|---|---|---|---|---|---|---|
| **AND** (484) | 0.480 | 0.484 | 0.558 | **0.563** | **+0.5 (-1.3 to +2.3)** | +7.9 (+5.7 to +10.0) |
| 2 conditions (250) | 0.517 | 0.531 | 0.607 | 0.613 | +0.6 (-1.8 to +3.1) | +8.2 (+5.3 to +11.2) |
| 3 conditions (234) | 0.440 | 0.433 | 0.505 | 0.508 | +0.3 (-2.4 to +2.9) | +7.5 (+4.3 to +10.8) |
| One condition (218) | 0.617 | 0.758 | 0.810 | 0.713 | -9.7 (-13.0 to -6.6) | -4.5 (-7.9 to -1.3) |
| OR (474) | 0.480 | 0.609 | 0.687 | 0.597 | -9.0 (-10.7 to -7.5) | -1.2 (-3.0 to +0.5) |
| Contains NOT (444) | 0.347 | 0.382 | 0.471 | 0.456 | -1.5 (-2.8 to -0.2) | +7.3 (+5.8 to +8.9) |
| **All** (1,620) | 0.462 | 0.530 | 0.606 | **0.564** | **-4.2 (-5.2 to -3.3)** | +3.4 (+2.3 to +4.5) |

- **Rule 1 fails.** AND queries meet it, but all types together lose 4.2 points. Most of that comes from queries with one condition and from OR.
- **Rule 2 passes.** But the gain isn't everywhere: with one condition it is worse than J-trained without a reranker.
- **My guess:** a loss of 0 to 2 points on AND and 3 to 5 over all types, failing rule 1 and passing rule 2. That was right, except that AND shows no loss.
- **Added after seeing the result:**
  - **The links lose documents at the finding step, not the ordering step.** Over all types their top 300 holds 4.5 points fewer correct documents than J-trained's (3.5 to 5.5), about the same as the final loss.
  - **The links don't add anything to the full vectors.** Joining both top 300s gives 437 documents on average, which hold 72.4% of the correct ones. The same number from J-trained alone holds 72.2% (difference -0.3 to +0.8).
- **Limits:**
  - **Development queries only.** Nothing here was run on the test set.
  - **The 0.15 GB is worked out, not built.** The saved files are larger, and building the links still needs all the word vectors once. The reranker also needs the documents' text.
  - **We didn't measure the speed of a real system.** The reranker still takes about 5 seconds per query.
- **Checks:** separate code recounted every score and redid the mixing, with the same top 100 for all 1,620 queries. The 263,574 reused scores equal test M's. Of the 222,426 new pairs, 360 were scored again in full precision; the largest difference was 0.10, on scores of about 0 to 9.
- **Cost:** about 1.2 GPU-hours, so about 43.7 of 45 are used. Scores are in `results/full-small.json`.
- **Decision:** keep the full index for general search. The small one is an option only where nearly all searches join conditions with AND.

## 15. Points shared between documents (2026-12-26)

Test N of [PLAN-5.md](plans/PLAN-5.md), the next step of the owner's components idea. Rules and details were fixed in its sections 2 and 4 before any score.

- **Question:** each word vector is linked to its nearest **shared point**, so documents that say the same thing meet at the same point. (1) Does that help find more? (2) Can the links replace the vectors?
- **Setup:** `scripts/shared.py --config configs/full.yaml`, seed 0, all 1,620 development queries. Same three parts as test J. Settings were chosen on the queries kept aside in each part.
- **Rules, set beforehand:** (1) passes with at least 3 points over J-trained on AND queries and the whole 95% interval above zero. (2) Links can replace vectors if the loss on AND queries is surely under 3 points, with 65,536 points.

Change in recall@100, in points, against J-trained (AND 0.484, all types 0.530):

| Way | 484 AND queries | All 1,620 queries |
|---|---|---|
| **Best way, chosen on the queries kept aside** (decides rule 1) | **+0.3 (-0.7 to +1.4)** | +0.0 (-0.4 to +0.5) |
| Rarity: words with a rare point count more | -0.7 (-1.2 to -0.2) | -0.5 (-0.7 to -0.3) |
| Walk: search again with rare points that the best documents share | +0.3 (-0.7 to +1.4) | +0.0 (-0.4 to +0.5) |
| Control: the walk with random points of the same documents | -0.9 (-2.1 to +0.2) | -2.3 (-2.8 to -1.8) |
| **Links only, 65,536 points** (decides rule 2) | **-0.5 (-2.6 to +1.7)** | -6.8 (-7.9 to -5.7) |
| Links only, 16,384 points | -5.4 (-7.9 to -3.0) | -14.2 (-15.5 to -12.9) |
| Links only, 4,096 points | -16.5 (-19.5 to -13.5) | -25.2 (-26.7 to -23.6) |

- **Rule 1 fails.** Neither way finds more. All three parts chose the walk, each with different settings. Its gains of 1.2 to 1.6 points on the queries kept aside mostly vanished on the scored ones. That is what happens when the best of 20 near-equal settings is mostly luck.
- **Sharing does carry information, but too little.** The walk beats its random control by 1.3 points on AND (0.1 to 2.5) and 2.3 over all types (1.8 to 2.9). That only makes up for the harm of adding words to the query.
- **Rule 2 passes, but only for AND queries.** The rule looked at nothing else, which was a gap in my plan. Links alone lose 14.1 points with one condition (10.7 to 17.6), 13.0 with OR (11.2 to 14.8) and 3.5 with NOT (2.1 to 4.9). So they can't replace the vectors for search in general. We don't know why AND queries are spared.
- **It is far smaller.** A document links to 201 points on average. At 2 bytes per link, plus the points, that is about 0.15 GB instead of 25 GB. The files saved here are larger, because they aren't packed.
- **Sharing between documents beats merging inside them.** Test K's best trade-off needed about 11 GB and lost 3.2 points on AND. Over all types that one was better, losing 2.8.
- **My guess:** the best way gains 0 to 2 points (it gained 0.3), links only lose 3 to 8 (0.5 on AND, 6.8 over all), 15% likely to pass.
- **Added after seeing the result:** on AND queries, the top 300 by links alone holds 63.4% of the correct documents, against 63.1% with all vectors. Over all types it is 62.5% against 67.0%. So the links could feed the reranker of test M. Tested in section 16.
- **Checks:** separate code recounted every score. It also redid the links of 3,000 random vectors per part and about 2,400 scores, on 15 queries. The largest difference was 0.00001. With nothing added, the new code gives the same recall as test J.
- **Cost:** 1.9 GPU-hours, against 1.5 planned. Scores are in `results/full-shared.json`.
- **Decision:** shared points don't replace or improve our best search. Reranking their results wasn't run here, because the plan asked for both tests to pass first. The owner then approved it (section 16).

### M against N

On the same 484 AND queries, the trained reranker beats the best use of shared points by 7.1 points (5.2 to 8.9), and by 7.6 over all 1,620 queries (6.8 to 8.4). It isn't close.

## 14. Training the reranker on QUEST (2026-12-26)

Test M of [PLAN-5.md](plans/PLAN-5.md). Rules and details were fixed in its sections 2 and 3 before any score.

- **Question:** does a reranker trained on QUEST put more correct documents in the top 100?
- **Setup:** `scripts/reranker.py --config configs/full.yaml`, seed 0. The model is `cross-encoder/ettin-reranker-400m-v1`. For each part of the queries it learned from the other two parts for 400 steps, then reordered J-trained's top 300. No query was scored by a model that saw one of its conditions.
- **Rule, set beforehand:** at least 3 points over J-trained on AND queries, with the whole 95% interval above zero.

| Queries | J-trained | Reranked | Gain, in points |
|---|---|---|---|
| **AND** (484, decides) | 0.484 | **0.558** | **+7.4 (5.6 to 9.2)** |
| 2 conditions (250) | 0.531 | 0.607 | +7.5 (5.3 to 9.9) |
| 3 conditions (234) | 0.433 | 0.505 | +7.2 (4.4 to 10.1) |
| One condition (218) | 0.758 | 0.810 | +5.2 (3.6 to 6.9) |
| OR (474) | 0.609 | 0.687 | +7.8 (6.9 to 8.7) |
| Contains NOT (444) | 0.382 | 0.471 | +8.9 (7.7 to 10.1) |
| **All** (1,620) | 0.530 | **0.606** | +7.6 (6.9 to 8.3) |

- **It passes,** and in each part by itself: +6.5, +7.2 and +8.4 on AND queries.
- **The top of the list gains more.** On AND queries, recall@20 goes from 0.292 to 0.383 and recall@50 from 0.393 to 0.490. Every correct document is in the top 100 for 33% of the AND queries, against 25%.
- **Settings:** every part chose to count the reranker for 75% and LateOn for 25%. Two parts chose the model after 400 steps, one after 200. The reranker's score alone gains 6.9 points on AND.
- **My guess was too low:** 3 to 5 points.
- **Added after seeing the result:**
  - **It isn't remembering documents.** On documents that are never correct for a query in another part, the gain is 7.1 points on AND (5.3 to 9.1) and 7.5 over all types (6.8 to 8.3).
  - **Reading deeper finds more.** On AND queries, reranking only the first 150 gains 4.1 points, 200 gains 5.6 and 300 gains 7.4. This hasn't levelled off.
  - **It beats our old reranker** on the same lists by 6.5 points on AND (4.7 to 8.4).
- **Limits:**
  - **We can't say how much is due to training.** The old reranker is another model. We didn't run the new one without training on these lists.
  - **It can't find documents outside the top 300,** which holds 63.1% of the correct ones for AND queries.
  - **It is slow:** about 5 seconds per query on this laptop.
  - **These are development queries.** The gain isn't confirmed on the test set.
- **Checks:** separate code recounted every score and redid the mixing, with the same top 100 for all 1,620 queries. It also scored 360 pairs again in full precision. The largest difference was 0.06, on scores of about 0 to 11.
- **What went wrong:** it took 7.1 GPU-hours, over the planned maximum of 6.5. It read 57 documents per second, against 81 in my speed test. I don't know why. The owner raised the limit for both tests from 8.5 to 9 GPU-hours while it ran.
- **Cost:** both tests together took 8.9 GPU-hours. About 42.5 of 45 are used. Scores are in `results/full-reranker.json`.
- **Decision:** this is the best search so far on development queries. A test-set run needs the owner's approval.

## 13. Merging word vectors into components (2026-12-25)

Test K of [PLAN-4.md](plans/PLAN-4.md), the first step of the owner's components idea. Rules and details were fixed in its sections 4 and 5 before any score.

- **Question:** can a document be stored as 32 components or fewer, instead of about 306 word vectors, without losing much recall?
- **Setup:** `scripts/components.py --config configs/full.yaml`, seed 0, all 1,620 development queries. It merges the vectors stored by test J inside each document. Each query is searched with the model that never saw its conditions. Nothing was trained or tuned.
- **Rules, set beforehand:** (1) 32 components are enough if the whole 95% interval of the loss on AND queries is under 3 points. (2) Meaning is the right way to group if it beats order and random at 32, with both intervals above zero.

Change in recall@100 on the 484 AND queries, in points, against no merging (0.484):

| Components | By meaning (decides) | By word order | Random | By meaning, longer documents get more |
|---|---|---|---|---|
| 1 | -44.1 | -44.1 | -44.1 | -39.5 |
| 8 | -30.7 | -38.7 | -44.7 | -28.5 |
| 16 | -27.3 | -36.8 | -44.5 | -20.6 |
| **32** | **-19.4 (-22.2 to -16.7)** | -36.2 | -43.2 | -11.3 (-13.7 to -8.9) |
| 64 | -11.4 (-13.5 to -9.3) | -31.2 | -40.2 | -6.7 (-8.5 to -5.0) |
| 128 | -6.5 (-8.4 to -4.7) | -21.7 | -32.4 | -3.2 (-4.4 to -2.0) |

- **Rule 1 fails, clearly.** 32 components lose 19.4 points. Even 128 lose more than 3.
- **Rule 2 passes.** At 32, meaning beats order by 16.7 points (14.1 to 19.4) and random by 23.8 (20.9 to 26.6).
- **Every query type loses at 32:** one condition 21.4, OR 25.5, NOT 18.0, and 21.1 over all types. Two and three conditions lose about the same: 19.7 and 19.1.
- **Longer documents need more components.** For the same total storage, sharing components out by length beats a fixed number by 8.1 points at 32 (5.5 to 10.8) and 3.3 at 128 (1.6 to 5.1).
- **Best trade-off seen:** 128 on average, shared out by length. It keeps 42% of the vectors, about 11 GB instead of 25, and loses 3.2 points on AND and 2.8 over all types (2.3 to 3.3). It would still miss the 3-point rule.
- **My guess was far off:** a loss of 1 to 5 points, with passing about as likely as failing. A published comparison had lost only 2% of recall@100 at about 38 vectors per document, on other datasets. We don't know why QUEST is so different.
- **Added after seeing the result:**
  - **A fixed number favours short documents.** They have few vectors, so they are hardly merged. Documents of up to 100 words fill 13% of the top 100 without merging and 65% with 32 components. Sharing out by length avoids most of this, and still loses 11.3 points.
  - **This model's vectors are nearly alike.** Two vectors from different documents have an average similarity of 0.95. So rankings rest on small differences, which averaging can wipe out. This is a likely reason, not a tested one.
- **Limits:**
  - This merges vectors of a model trained to use all of them. A model trained to write a few components could do much better, as [ConstBERT](https://arxiv.org/abs/2504.01818) did on short passages. So this doesn't show that a document needs hundreds of components, only that averaging this model's vectors doesn't produce good ones.
  - For the same reason, the 0.043 with one component overstates how bad one vector is. DenseOn, trained for one vector, scores 0.329.
- **Checks:**
  - Without merging, the new code gives the same recall as test J for all 1,620 queries.
  - Separate code gave the same scores for all 32 runs. It also merged and scored 1,800 results again, on 9 queries. The largest difference was 0.005, on scores of about 9 to 24.
  - On a sample of 33,755 documents, leaving out the rounding to 16 bits changed recall by 0.2 points or less. Leaving out the scaling to length 1 made it worse. So neither step explains the loss.
- **What went wrong:** my own check stopped the full run at first. It wanted 99.9% of the top-100 places to match test J and got 99.5%. The cause was rounding between documents with almost equal scores, and the original code differs from itself in the same way. I replaced the limit by "the same recall for every query", before seeing any score of test K.
- **Cost:** about 1 GPU-hour, so about 33 of 45 are used. Scores are in `results/full-components.json`.
- **Decision:** test L won't be built as planned, because it needed test K to pass. What comes next is up to the owner.

## 12. The trained model on the test set (2026-12-25)

The rules are in [PLAN-3.md](plans/PLAN-3.md), section 15. The owner approved this one run beforehand.

- **Question:** does LateOn trained on QUEST beat 47.6% over all 1,727 test queries?
- **Setup:** `scripts/final_trained.py --config configs/full.yaml --test configs/test.yaml --final`, then `scripts/evaluate.py runs/test --final`, seed 0. One model learned from QUEST's 1,297 training queries, with the settings test J chose (learning rate 0.00002, 400 steps). It stored all 325,427 documents again. No reranker.
- **Safety check first:** on the 323 validation queries it scored 0.564, against 0.455 for plain LateOn: +10.9 points (8.1 to 13.6). So the test set was opened.

| Rule, set beforehand | Measured | Verdict |
|---|---|---|
| **All 1,727 queries: whole interval above 47.6%** (decides) | **0.560 (0.544-0.575)** | **Passes** |
| Trained beats plain LateOn, interval above zero | +9.9 points (8.8 to 11.0) | Passes |
| AND queries: 10 points or more above B10, interval above zero | 0.521 against 0.374: +14.8 points (11.7 to 17.8) | Passes |

| Query type | Queries | Plain LateOn | Trained LateOn | Gain, in points |
|---|---|---|---|---|
| **All** | 1,727 | 0.461 (0.445-0.476) | **0.560 (0.544-0.575)** | +9.9 (8.8 to 11.0) |
| AND | 507 | 0.397 (0.364-0.429) | 0.521 (0.487-0.554) | +12.4 (9.7 to 15.2) |
| 2 conditions | 271 | 0.411 | 0.531 | +12.0 (8.5 to 15.6) |
| 3 conditions | 236 | 0.380 | 0.510 | +13.0 (8.8 to 17.2) |
| One condition | 260 | 0.680 | 0.729 | +4.9 (2.6 to 7.2) |
| OR | 512 | 0.552 | 0.632 | +8.0 (6.3 to 9.8) |
| Contains NOT | 448 | 0.301 | 0.423 | +12.2 (10.3 to 14.1) |

- **Our bar was too low.** After the run we looked again for published scores and found a higher one: [Bool-BERT-large](https://arxiv.org/abs/2503.01753) (2025) reports 0.495, also trained on QUEST. Our whole interval is above that too. The paper doesn't say which queries it was scored on, so we assume the test queries.
- **The comparison is still rough.** Our keyword search scores 3.5 points higher than the QUEST paper's. Taking 3.5 points off our result leaves 0.525 (0.509-0.540), still above 0.495.
- **Is it remembering?** That may explain part of the gain, but not most of it. 988 test queries share a condition with a training query and gain 12.2 points (10.7 to 13.8). The other 739 gain 6.8 (5.3 to 8.4).
- **Added after seeing the result:**
  - On unseen conditions every query type gains: AND +8.8 (4.4 to 13.6), one condition +3.3 (1.1 to 5.6), OR +6.1 (3.8 to 8.3) and NOT +13.7 (9.7 to 17.7).
  - On documents that are never correct for a training query, the gain is 7.3 points (5.9 to 8.7).
  - 25 test queries have exactly the same conditions as a training query, and 3 have the same text. Without those the score is 0.558.
- **What is still missing on AND queries:** the top 100 holds 52% of the correct documents and the top 1,000 holds 83%. Every correct document is found for 28% of the queries, against 16% with B10.
- **Checks:** separate code read QUEST's files again and gave the same scores. The earlier test scores didn't change. On 60 queries, full precision scored 0.609 against 0.602 as saved, so rounding doesn't flatter the result.
- **Cost:** about 1.4 GPU-hours, so about 32 of 45 are used, plus 25 GB for the index. Scores are in `results/test.json` and `results/test-final.json`.
- **Limits:** one dataset, one training run, and training queries of the same kind as the test queries. LateOn's makers don't publish its final training data, so it may include some of the Wikipedia text QUEST uses. In one more session of searching we found no higher score, but we couldn't open one 2026 thesis by an author of the Bool-BERT paper.
- **Decision:** none of these scores may be used to choose or tune anything. What comes next is up to the owner.

## 11. Training LateOn on QUEST (2026-12-25)

Test J of [PLAN-3.md](plans/PLAN-3.md). Rules and details were fixed in its sections 11 and 12 before any score.

- **Question:** does LateOn find more if it learns from QUEST's own queries, also on conditions it never saw?
- **Setup:** `scripts/train.py --config configs/full.yaml`, then the same with `--rerank`, seed 0. The 1,620 development queries are split into three parts that share no conditions. Each part is scored by a model trained only on the other two. Every model stored all 325,427 documents again.
- **Rules, set beforehand:** beat plain LateOn on AND queries by 3 points or more with the 95% interval above zero. If so, rerank, and beat E-reranked with the interval above zero.

| Query type | Queries | Plain LateOn | Trained LateOn | Gain, in points |
|---|---|---|---|---|
| **AND** (decides) | 484 | 0.387 (0.355-0.420) | **0.484 (0.450-0.518)** | **+9.7 (7.0 to 12.4)** |
| 2 conditions | 250 | 0.438 | 0.531 | +9.3 (5.8 to 13.0) |
| 3 conditions | 234 | 0.332 | 0.433 | +10.2 (6.1 to 14.1) |
| One condition | 218 | 0.712 | 0.758 | +4.6 (2.2 to 7.0) |
| OR | 474 | 0.567 | 0.609 | +4.2 (2.6 to 5.9) |
| Contains NOT | 444 | 0.286 | 0.382 | +9.6 (7.7 to 11.5) |
| **All** | 1,620 | 0.456 (0.439-0.472) | **0.530 (0.514-0.546)** | +7.4 (6.3 to 8.5) |

Then reranked, on the 484 AND queries:

| Run | Recall@100 | Against | Difference, in points |
|---|---|---|---|
| J-reranked | 0.492 (0.459-0.526) | E-reranked (0.432) | **+6.0 (4.0 to 7.9)** |
| | | trained LateOn alone (0.484) | +0.8 (-1.3 to 2.9) |
| | | B10 (0.369) | +12.4 (10.0 to 14.8) |
| Trained LateOn alone | 0.484 (0.450-0.518) | B10 (0.369) | +11.5 (8.7 to 14.5) |

- **Verdict: passes both rules.** Each of the three parts also gained by itself: +11.7, +8.7 and +8.7 points on AND queries.
- **The target is met on development queries.** It was 0.469, 10 points above B10. The test set confirmed it later (section 12).
- **Reranking no longer helps for certain.** It adds 0.8 points, which could be chance, and it takes far longer than the search. At recall@20 it scores 2.2 points lower (-4.8 to 0.3).
- **Where the gain comes from:** fewer correct documents lie beyond the top 1,000: 20.6%, down from 30.1%.
- **Settings:** all three parts chose the same ones: learning rate 0.00002 and 400 steps, the largest amount of training we offered. More might help further. We didn't try.
- **Is it remembering?** No query shares a condition with the queries its model learned from. On documents that are never correct for a query in another part, the gains were +7.2, +7.1 and +6.3 points.
- **Checks:** separate code gave the same scores for each part and for the reranked run. For 12 queries, full precision gave 89-99% of the same top 100. 300 new reranker scores, computed one at a time in full precision, correlated 0.999 with the saved ones.
- **My guess was too low:** 2 to 6 points, and about as likely to fail as to pass.
- **What went wrong:**
  - Linux froze at 07:12. One process trained, chose and stored documents, and kept gigabytes of memory after training. Each stage now runs in its own process.
  - The run stopped at 09:21 at its new memory limit. I had moved 2.4 GB of old pilot models into `/tmp`, which is kept in memory here, and four models were compared in one process. The copies are deleted and each model gets its own process. No finished training was lost either time.
  - The logged time for storing part 0's documents (74 seconds) covers only the end of that stage. The rest was lost in the freeze.
- **Cost:** about 7 GPU-hours, so about 30 of 45 are used. The three indexes take 75 GB. Scores are in `results/full.json`, and the choices in `results/full-train-part-*.json`.
- **Decision:** kept. The owner approved one test-set run on 2026-12-25 (section 12).

## 10. Reranking every query type (2026-12-25)

Test H of [PLAN-3.md](plans/PLAN-3.md).

- **Question:** does reranking LateOn's results also help queries that aren't AND?
- **Setup:** `scripts/round1.py --config configs/full.yaml --only all_types`, seed 0, all 1,620 development queries. B10's reranker reorders LateOn's top 300. The AND queries are the same as in section 7.
- **Rule, set beforehand:** beat LateOn alone over all queries with the 95% interval above zero.

| Query type | Queries | LateOn alone | Reranked | Gain, in points |
|---|---|---|---|---|
| **All** | 1,620 | 0.456 (0.439-0.472) | **0.492 (0.476-0.508)** | +3.6 (2.9 to 4.4) |
| One condition | 218 | 0.712 | 0.733 | +2.1 (0.2 to 3.9) |
| AND | 484 | 0.387 | 0.432 | +4.6 (2.6 to 6.5) |
| OR | 474 | 0.567 | 0.603 | +3.6 (2.6 to 4.6) |
| Contains NOT | 444 | 0.286 | 0.320 | +3.4 (2.2 to 4.6) |

- **Verdict: passes.** Every query type gains.
- **Against the best published result (47.6%):** that was measured on test queries, so this isn't proof. On the test set, only the AND queries have been reranked.
- **Checks for round 1:** separate code confirmed that F, G and H read the documents they should, and its own recount gave the same scores. A separate fit of F's tiny model picked 98-99% of the same second-look documents on 6 queries.
- **What went wrong:** the laptop restarted overnight. The run had saved its last query at 02:34 and continued from there at 04:46.
- **Cost:** about 2.2 GPU-hours, so about 23 of 45 are used.
- **Decision:** kept. The owner approved test J on 2026-12-25.

## 9. Learning while searching, and checking each condition (2026-12-24 to 2026-12-25)

Tests F and G of [PLAN-3.md](plans/PLAN-3.md). Exact details were fixed in its section 9 before any result. Test H is in section 10.

- **Questions:** F: does it help to learn from the first 150 documents before choosing 150 more? G: does it help if the reranker also scores each condition alone?
- **Setup:** `scripts/round1.py --config configs/full.yaml --only learn learn_shuffled conditions`, seed 0, 484 development AND queries. The baseline is E-reranked, and every method reads 300 documents per query.
- **Rule, set beforehand:** beat E-reranked by 3 points or more with the 95% interval above zero. F must also beat its control, which learns from shuffled scores.

| Run | Recall@100 | 2 conditions | 3 conditions | Against E-reranked, in points | Verdict |
|---|---|---|---|---|---|
| *E-reranked, still the best* | *0.432 (0.400-0.467)* | *0.482* | *0.380* | | |
| F-learned | 0.430 (0.397-0.464) | 0.481 | 0.376 | -0.2 (-1.4 to 0.9) | **Fails** |
| F-shuffled (control) | 0.440 (0.407-0.475) | 0.488 | 0.389 | +0.8 (0.0 to 1.7) | |
| G-conditions | 0.419 (0.387-0.453) | 0.471 | 0.364 | **-1.3** (-2.2 to -0.5) | **Fails** |

- **F also loses to its control** by 1.0 point (0.1 to 1.9). The control isn't a new method: its gain is far below 3 points and could be chance.
- **Why F fails:** it swapped about 64 of the 300 documents per query. That brought in 86 correct documents and lost 60. It also brought in wrong documents that the reranker likes, and those pushed 24 correct ones out of the top 100.
- **Why G fails:** the reranker judges single conditions less well than the whole query. Take one correct and one wrong document from a list: the whole-query score puts the correct one higher 81% of the time, the average of the condition scores 74%, and G's mix 80%. Added after seeing the result.
- **Earlier guesses were too high:** 1 to 4 points for F, 0 to 3 for G.
- **Checks so far:** a separate recount gave the same scores and nearly the same intervals. All of G's final scores were rebuilt from their parts. F's learning step was checked by a separate fit (section 10).
- **Cost:** 0.3 GPU-hours for F and its control, 2.3 for G.
- **Decision:** neither is kept.

## 8. One run on the test set (2026-12-24)

The rules are in [PLAN-2.md](plans/PLAN-2.md), section 14. They were fixed before the test queries were downloaded.

- **Question:** does the gain of LateOn reranked over B10 hold on queries that no method has seen?
- **Setup:** `scripts/final.py --config configs/test.yaml --final`, then `scripts/evaluate.py runs/test --final`, seed 0. Same models, settings, stored vectors and code as on development queries. 1,727 test queries, of which 507 are AND.
- **Rule, set beforehand:** the gain is confirmed if LateOn reranked beats B10 on AND queries with the 95% interval above zero.

| Run | Recall@100 | 2 conditions | 3 conditions | Every correct document found | Complete evidence only |
|---|---|---|---|---|---|
| **E-reranked** | **0.426 (0.394-0.459)** | 0.441 | 0.410 | 0.197 | 0.552 |
| D-words (LateOn alone) | 0.397 (0.364-0.429) | 0.411 | 0.380 | 0.193 | 0.518 |
| B10 | 0.374 (0.342-0.405) | 0.372 | 0.375 | 0.160 | 0.486 |

- **Verdict: confirmed.** LateOn reranked finds 5.3 points more than B10 (3.0 to 7.7). On development queries it was 6.4.
- **With three conditions alone, the gain isn't certain:** 3.4 points (-0.1 to 7.0). With two it is 6.9 (3.9 to 10.0).
- **Reranking helps again:** 3.0 points more than LateOn alone (1.0 to 4.9).
- **LateOn alone against B10 is still open:** 2.3 points (-0.3 to 4.9).
- **The overall target isn't met.** 10 points above B10 would be 47.4%. This is 4.7 points short.
- **The gain over B10 is small near the top:** 1.4 points at 20 (0.1 to 2.7) and 4.2 at 50 (2.4 to 6.0).

LateOn alone on every query type, for context only:

| Query type | Queries | Recall@100 on test | On development |
|---|---|---|---|
| All | 1,727 | 0.461 (0.445-0.476) | 0.456 |
| One condition | 260 | 0.680 | 0.712 |
| AND | 507 | 0.397 | 0.387 |
| OR | 512 | 0.552 | 0.567 |
| Contains NOT | 448 | 0.301 | 0.286 |

- **Against published results on the same queries:** 41.9% is the best we found for models not trained on QUEST, and 47.6% for one trained on it. LateOn alone is above the first and 1.5 points below the second.
- **That comparison is rough.** Our keyword search scores 0.232 on these queries, against 0.197 in the QUEST paper. So differences in setup can be worth a few points.
- **Test queries are about as hard as development queries.** The guess in PLAN-3.md that they are harder was wrong.
- **Checks:** separate code confirmed that both reranked lists hold exactly the top 300 of their first search, and its own recount gave the same scores and intervals. Full-precision copies gave 100% of LateOn's top 300 on 3 queries, and 96-100% of the reranker's top 100 on 3. Three test queries also appear among the development queries, but none is an AND query, so the verdict is unaffected.
- **Cost:** 2.0 GPU-hours, so about 18 of 45 are used. Scores are in `results/test.json`.
- **Limits:** the same as in sections 6 and 7. LateOn's training data isn't fully public, so it may include some of the Wikipedia text QUEST uses.
- **Decision:** none of these scores may be used to choose or tune anything. Round 1 of [PLAN-3.md](plans/PLAN-3.md) was fixed before they were known.

## 7. Reranking LateOn's results (2026-12-24)

The changed test E of [PLAN-2.md](plans/PLAN-2.md), section 12.

- **Question:** does a better first search still help once the results are reranked?
- **Setup:** `scripts/words.py --config configs/full.yaml --only rerank-words`, seed 0, same 484 development AND queries, no tuning. B10's reranker (Qwen3-Reranker-0.6B, same instruction, first 512 tokens) reorders LateOn's top 300. B10 gives the same reranker the top 300 of keywords and chunks combined. Only that starting list differs.
- **Rule, set beforehand:** it passes if it beats B10 by 3 points or more and the 95% interval is above zero. The reranker is worth its time only if the result also beats LateOn alone.

| Run | Recall@100 | 2 conditions | 3 conditions | Every correct document found | Complete evidence only |
|---|---|---|---|---|---|
| **E-reranked** | **0.432 (0.400-0.467)** | 0.482 | 0.380 | 0.207 | 0.632 |
| D-words (LateOn alone) | 0.387 (0.355-0.420) | 0.438 | 0.332 | 0.171 | 0.566 |
| B10 | 0.369 (0.335-0.402) | 0.413 | 0.321 | 0.167 | 0.543 |

- **Verdict: passes, and is the new best.** It finds 6.4 points more than B10 (4.0 to 8.7). The gain is 6.8 points with two conditions (3.8 to 9.9) and 5.9 with three (2.3 to 9.7).
- **The reranker is worth its time:** 4.6 points more than LateOn alone (2.6 to 6.5).
- **The overall target isn't met.** It was 46.9%, 10 points above B10. This is 3.6 points short.
- **The gain over B10 is smaller near the top:** 1.7 points at 20 (0.6 to 2.9) and 4.0 at 50 (2.2 to 5.9).
- **Less of the list survives.** 81% of the correct documents in LateOn's 300 reach the top 100, against 87% for B10. So the extra documents are harder to rank, as expected. The guess of about 46% was too high.
- **The list is still a limit:** 47% of the correct documents aren't in LateOn's top 300, so no reranker could find them there.
- **Checks:** separate code confirmed that all 484 lists hold exactly LateOn's top 300, and its own recount gave the same scores and intervals. A full-precision copy of the reranker gave 97-99% of the same top 100 on 3 queries. All 38,653 scores reused from B10 match.
- **Cost:** 0.6 GPU-hours, so about 16 of 24 are used. 102,125 pairs were scored, and 30% were reused from B10 and test C.
- **Limits:** the same as in section 6. Only AND queries were reranked, so we can't say whether other query types would gain as much.

- **Decision:** the owner approved one run on the test set on 2026-12-24 (section 8).

## 6. One vector per word piece against one per document (2026-12-24)

Test D of [PLAN-2.md](plans/PLAN-2.md). A word piece is a word or part of a word.

- **Question:** does storing one vector per word piece find more correct documents than one vector per document, when both models were trained the same way?
- **Setup:** `scripts/words.py --config configs/full.yaml`, seed 0, same 484 development AND queries, whole query, exact search over all 325,427 documents, no tuning. LateOn stores one vector per word piece; for each word piece of the query it takes the best match in the document, then adds those scores up. DenseOn stores one vector per document. Both have 149M parameters and read the first 512 word pieces, which covers 62% of documents completely.
- **Rule, set beforehand:** LateOn wins if it beats DenseOn by 3 points or more and the 95% interval is above zero.

| Run | Recall@100 | 2 conditions | 3 conditions | Every correct document found | Complete evidence only |
|---|---|---|---|---|---|
| D-one-vector (DenseOn) | 0.329 (0.298-0.361) | 0.380 | 0.275 | 0.143 | 0.479 |
| **D-words (LateOn)** | **0.387 (0.355-0.420)** | 0.438 | 0.332 | 0.171 | 0.566 |
| Side check at 300 word pieces: DenseOn | 0.316 (0.285-0.347) | 0.364 | 0.264 | 0.134 | 0.470 |
| Side check at 300 word pieces: LateOn | 0.379 (0.346-0.413) | 0.433 | 0.321 | 0.169 | 0.566 |
| *B10, best earlier method* | *0.369 (0.335-0.402)* | *0.413* | *0.321* | *0.167* | *0.543* |

- **Verdict: passes.** LateOn finds 5.8 points more (3.4 to 8.2). The side check agrees: 6.3 points (4.0 to 8.6).
- **The gain holds at every depth:** 5.7 points at 20, 5.7 at 50, 7.6 at 300 and 7.7 at 1,000.
- **Not a proven new best.** LateOn is 1.8 points above B10 (-0.7 to 4.3), so that lead could be chance. The overall target is 47%.
- **The gain isn't special to several conditions.** It is larger on queries with one condition: 13.0 points (9.7 to 16.3), against 10.5 on OR (9.0 to 12.1) and 4.6 on NOT (3.2 to 5.9). So this is a better search in general, not a fix for combining conditions.
- **Changing the model helped more than changing the storage.** DenseOn beats B2, the earlier search with one vector per document, by 9.8 points (6.9 to 12.6). This comparison was **added after seeing the result**. The two also differ in how much text they read: B2 read up to 2,048 word pieces.
- **More correct documents within reach:** LateOn's top 300 holds 53.2% of them. The 300 that B10 reranks hold 42.4%. At 1,000 it's 69.9%, against 60.8% for the best earlier combined search (B9).
- **The price is storage and speed.** LateOn needs 99.6 million vectors and 25 GB, against 0.5 GB for DenseOn, about 50 times more. Searching took 0.28 seconds per query, against 0.003.
- **Checks:** separate full-precision code gave the same top 100 for LateOn (99-100%) and nearly the same for DenseOn (96-100%) on 6 queries. All 484 queries repeated with full-precision DenseOn queries scored 0.327, so rounding didn't hold DenseOn back. 120 documents embedded again matched the stored vectors, and a separate recount gave the same scores. LateOn also reproduced scores printed on its model card.
- **Cost:** about 2.5 GPU-hours, so about 15 of 24 are used, and 44 GB of disk. Scores are in `results/full.json`.
- **Limits:** one pair of models. Their makers say both had the same training setup, but the final training data isn't public, so it may include some of the Wikipedia text QUEST uses. QUEST itself isn't mentioned. That would affect both models, but could make the comparison with older methods look too good.

What went wrong:

- **The usual fast number format was too rough for LateOn.** In bfloat16, only 92.5% of its pilot top 20 matched full precision, against 99.5% for DenseOn, which would have made the test unfair. In float16 it matched 98.8%. DenseOn is the opposite: float16 breaks it. This was found in the pilot and fixed before the full run.

- **Decision:** the owner approved a changed test E on 2026-12-24 (section 7).

## 5. Attention and links over the stored vectors (2026-12-24)

Stage 1 of [PLAN-2.md](plans/PLAN-2.md).

- **Question:** does it help to let each query part look across all the sentences of a document, or to follow links inside and between documents?
- **Setup:** `scripts/attention.py --config configs/full.yaml`, seed 0, same 484 development AND queries, no new embedding. Settings were fixed in `configs/common.yaml` before any result was seen. A and B choose among 20 and 240 settings, always on four fifths of the queries, and are scored on the rest. C has no tuned settings.
- **Rule, set beforehand:** keep a method if it beats its matching baseline by 3 points or more and the 95% interval is above zero.

| Test | Recall@100 | 2 conditions | 3 conditions | Against its baseline, in points | Verdict |
|---|---|---|---|---|---|
| A. Softer attention over sentences | 0.285 (0.256-0.316) | 0.318 | 0.251 | +2.3 over B4c (0.8 to 3.8) | **Fails** |
| B. Links inside a document | 0.309 (0.279-0.341) | 0.343 | 0.273 | +4.7 over B4c (2.9 to 6.6) | Passes the rule, but **adds nothing over merging old lists** |
| B with random links | 0.285 (0.256-0.316) | 0.318 | 0.251 | same as A: tuning switched the links off | |
| C. Links between documents | 0.350 (0.317-0.383) | 0.403 | 0.293 | **-1.9** against B10 (-3.5 to -0.3) | **Fails** |
| C with random links | 0.327 (0.295-0.359) | 0.371 | 0.281 | -4.1 against B10 (-5.9 to -2.4) | |
| *B10, still the best* | *0.369 (0.335-0.402)* | *0.413* | *0.321* | | |

- **A: the gain isn't from attention.** Averaging the whole query's score with its conditions' scores gives +2.0 on its own. Spreading attention over several sentences adds about 0.3 more. With the whole query alone, softer attention never helped: every fold chose the single best sentence.
- **B: only the link to the whole document helps.** Links between neighbouring sentences made results worse at every strength tested.
- **B is a merge in disguise.** Merging the ranked lists of B2c, B4c and B7 (run B9c, same wording) gives 0.307. B is +0.2 points above that (-0.8 to +1.2). This comparison was **added after seeing B's result**, because the rule alone would have made B look like a win.
- **C: links push out more than they bring in.** Both methods score 300 documents per query. C swapped 131 of them for linked documents. That brought in 99 correct documents and pushed out 155. The 300 then held 39.3% of the correct documents, against 42.4% for B10.
- **C did reach new documents, but few.** 989 correct documents are outside the first search's top 1,000. C scored 43 of them, and 19 made the top 100. Random links scored none.
- **Why the links are weak:** only 15% of correct documents are linked from another correct document for the same query. Documents that are similar overall often don't meet the same conditions.
- **Real links beat random ones** by 2.4 points in B (0.9 to 4.0) and 2.3 in C (0.9 to 3.7). So they carry information, but not enough.
- **Checks:** separate code gave the same top 1,000 for A and B on 5 queries over the full collection. The links of 150 documents were found again exactly. A separate replay of C picked the same documents for all 484 queries, with real and with random links.
- **Cost:** about 1.5 GPU-hours, so about 12 of 24 are used. Scores are in `results/full.json`, all 240 settings in `results/full-inside-settings.json`, and the link measurements in `results/full-links.json`.
- **Limits:** one embedding model, one kind of link (overall similarity, 16 per document), and no learned weights. Links of another kind, such as shared names or places, were not tested.

What went wrong:

- **The first full run was stopped after about two minutes.** Blocks of 100,000 sentences filled the GPU's memory and ran about three times slower than expected. Blocks of 50,000 fixed it. On a test slice both sizes gave the same top 100, apart from rounding (99.997%).
- **A check ran out of memory.** It was started next to the main run, and Linux stopped it. The main run wasn't affected. The check was rewritten to use less memory and run afterwards.

- **Decision:** the owner approved test D only, on 2026-12-24 (section 6).

## 4. Stop rule for Construction 1 (2026-12-24)

- **Question:** do the baselines already solve the problem, or is there too little for splitting to fix?
- **Setup:** `scripts/diagnose.py` and `scripts/depth.py` on `runs/full`. A miss is recoverable if every condition, searched alone, finds the document in its top 1,000.

| Rule | Measured | Threshold | Verdict |
|---|---|---|---|
| 1. Mostly solved | best recall@100 is 0.369 (0.335-0.402) | 0.85 or more | continue |
| 2. Splitting can't fix it | 1.6 points (whole), 1.5 (chunks), 2.1 (sentences; 1.4-2.9) | under 10 points | **STOP** |

- **Weakness in rule 2:** broad conditions can match more than 1,000 documents, so the limit may be too strict. Recoverable points at other depths, checked after seeing the result:

| Each condition may look this deep | Whole | Chunks | Sentences | Documents in every condition's list (sentences, median) |
|---|---|---|---|---|
| 1,000 (the rule) | 1.6 | 1.5 | 2.1 | 18.5 |
| 3,000 | 7.0 | 5.8 | 6.9 | 162.5 |
| 10,000 | 20.4 | 18.5 | 19.5 | 1,587.5 |
| 30,000 | 38.3 | 39.3 | 38.9 | 10,679.5 |

- **Reading it:** the verdict holds at 3,000 and flips at 10,000. At that depth a second step would have to pick the right documents out of about 1,600 per query. The split-query baselines B5-B7 have no depth limit, since they combine scores for every document, and they still don't beat the whole query (section 3).
- **Why so few:** one condition searched alone finds only 27% (whole), 31% (chunks) or 33% (sentences) of a query's correct documents in its top 1,000.
- **Limits:** LLM-written facts were not tested; single sentences are the closest free stand-in. Splitting the query was tested with one embedding model only.
- **Decision:** the owner dropped LLM-written facts on 2026-12-24 and is revising the direction. The write-up is in [REPORT.md](REPORT.md).

## 3. All baselines on the full collection (2026-12-23 to 2026-12-24)

- **Question:** how many correct documents does each baseline find in its top 100?
- **Setup:** `configs/full.yaml`, seed 0, 325,427 documents, 484 development AND queries, no tuning. Scores are in `results/full.json`.

| Run | Method | Recall@100 | 2 conditions | 3 conditions | Queries with every correct document found |
|---|---|---|---|---|---|
| B1 | Keywords (BM25) | 0.159 (0.137-0.183) | 0.182 | 0.135 | 0.039 |
| B2 | Whole documents | 0.231 (0.204-0.259) | 0.261 | 0.199 | 0.081 |
| B3 | Chunks | 0.279 (0.248-0.309) | 0.312 | 0.243 | 0.120 |
| B4 | Sentences | 0.273 (0.243-0.303) | 0.291 | 0.253 | 0.112 |
| B5 | Split query, whole documents | 0.157 (0.134-0.180) | 0.195 | 0.115 | 0.050 |
| B6 | Split query, chunks | 0.197 (0.171-0.224) | 0.252 | 0.138 | 0.060 |
| B7 | Split query, sentences | 0.247 (0.219-0.277) | 0.286 | 0.206 | 0.091 |
| B8 | B1 and B3 combined | 0.296 (0.266-0.327) | 0.333 | 0.256 | 0.114 |
| B9 | B2, B4 and B7 combined | 0.321 (0.290-0.354) | 0.355 | 0.286 | 0.138 |
| **B10** | **B8, reranked** | **0.369 (0.335-0.402)** | 0.413 | 0.321 | 0.167 |
| X2 | B2 with the Qwen3 model | 0.165 (0.140-0.190) | 0.192 | 0.136 | 0.052 |

B5-B7 show the average of the condition scores. Using the minimum was worse every time.

- **Splitting documents helps a little.** Chunks beat whole documents by 4.8 points (2.5 to 6.9), and sentences by 4.1 (1.7 to 6.6). Chunks and sentences are about equal (-0.6, -3.0 to +1.7).
- **Negative result: splitting the query doesn't help.** Against the whole query with the same wording, it changes recall by -6.6 points with whole documents (-8.3 to -5.0), -6.5 with chunks (-8.6 to -4.5) and -1.5 with sentences (-4.0 to +0.9, so possibly no difference). The loss looks larger with three conditions than with two.
- **The reranker helps most:** +7.2 points over the list it starts from (5.1 to 9.3). That list's top 300 holds 42.4% of the correct documents, so the reranker already gets most of what it's given.
- **Complete evidence only:** on the 210 queries with documents rated as showing every condition, B10 finds 0.543. It covers fewer queries and fewer documents, so the gap from 0.369 can't be put down to labels alone.
- **Checks:** separate code gives the same recall for 10 runs. Recomputing 40 queries over the full collection gave 99% of the same results for whole queries, 99% for averages and 95% for minimums. Re-scoring 80 reranker pairs one at a time gave a correlation of 0.99. The differences are consistent with rounding.
- **Cost:** about 10.6 GPU-hours (limit 24): whole 2.0, cross-check 3.1, chunks 1.7, sentences about 2.6, reranking 1.1.

What went wrong during the run:

- **Memory problem found early:** the first 5,000 documents are much longer than the rest and hold about 480,000 sentences. Turning them into tokens in one go would have needed about 6 GB, and about 10 GB with everything else, which is all this machine has. The code now does 10,000 texts at a time. On 142,000 sentences, this cut the extra memory from 1.7 GB to 0.7 GB.
- **Effect on results:** none. The run was stopped after two finished blocks and continued. New vectors for 300 documents from those blocks match the saved ones (lowest similarity 0.9998).
- **Laptop slept from 14:30 to 18:51** because the lid was closed. The run continued by itself, and a sample of 250 vectors from the block in progress matches a fresh calculation. The `index-whole` time in `timings.json` includes these 4.4 hours; the cost above leaves them out.
- **Windows restarted the laptop at 02:25 on 2026-12-24** to install updates, which stopped the run. Three finished indexes and 16 of 66 sentence blocks were saved and passed a check. `timings.json` misses about 55 minutes of sentence embedding from before the restart.
- **Less memory after the restart:** Linux now gets 8 GB, set in the Windows file `.wslconfig`, not 16 GB. Blocks are now embedded 1,000 documents at a time. New vectors for 31,327 sentences match the saved ones (lowest similarity 0.9993).
- **Batch size tested again at 75 W:** 8,192 tokens was 3-6% faster than 4,096, and 16,384 was slower on whole documents. Kept 4,096, to avoid mixing settings within an index.

## 2. Keyword search on the full collection (2026-12-23)

- **Question:** how much does plain keyword search (BM25, baseline B1) find across all documents?
- **Setup:** `configs/full.yaml`, stage `bm25`. 325,427 documents, 1,620 development queries, `bm25s` default settings, no tuning.
- **Result:** recall@100 on 484 AND queries is **0.159** (0.137-0.183).

| Query type | Queries | Recall@100 | Recall@1000 |
|---|---|---|---|
| AND, 2 conditions | 250 | 0.182 | 0.403 |
| AND, 3 conditions | 234 | 0.135 | 0.386 |
| One condition | 218 | 0.425 | 0.665 |
| OR | 474 | 0.323 | 0.567 |
| Contains NOT | 444 | 0.097 | 0.291 |

- All types together give 0.226. The QUEST paper reports 0.197 on the test set. The queries and word splitting differ, so this is only a rough check that nothing is badly wrong.
- The query types also differ in topic and number of answers, so the drop from one to three conditions isn't proof that conditions cause it.
- **Decision:** keep as B1. Continue with the embedding baselines.

## 1. Pilot (2026-12-23)

- **Question:** does every baseline run end to end, and how fast is this laptop?
- **Setup:** `configs/pilot.yaml`, seed 0. 20 training AND queries, 500 documents including every correct one.
- **Result:** all 10 baselines, the wording controls and the cross-check ran. Recall is 0.93-1.00 everywhere, which **means nothing**: the top 100 is a fifth of the collection.
- **Independent check:** 8 queries were recomputed by a separate, simpler program on the processor. The top 20 matched 98-100% for all 12 embedding runs. The remaining differences are rounding near the cutoff.
- **Speed:** forecast of about 20 GPU-hours for the full run, with the GPU held to 30 W by a weak charger. Details are in PLAN.md, section 8.

What went wrong, and what changed:

| Problem | Fix |
|---|---|
| Batches of 65,536 tokens ran out of GPU memory | Batches of 4,096 tokens |
| Expected bigger batches to be faster; they were slower (19,300 tokens/s at 4,096, 13,300 at 32,768) | Same |
| Tried batches of equal-length texts to avoid padding; about half the speed | Dropped |
| Reranking couldn't resume after a stop | It now saves after every query |
| 10 QUEST training queries list no correct documents | Dropped when loading; 484 AND queries remain, not 494 |

- **Decision:** within budget, so no baselines are cut. Start the full run once the original charger is connected.
