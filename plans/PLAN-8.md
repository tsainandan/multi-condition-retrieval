# Plan 8: read deeper

Status: **finished on 2026-12-27.** All three rules passed, and the tool has the deeper search. Results are in section 7. Approved on 2026-12-26.

## 1. The question

The tool's second model, the reranker, reads the best 300 documents. **Does it find more if it reads 1,000?** And is that worth about 14 more seconds per search?

## 2. Why this, and not something else

**Many correct documents never reach the reranker.** This is the share of correct documents among the first N of the full word-level search, on the 1,620 development queries:

| Queries | First 300 | First 500 | **First 1,000** |
|---|---|---|---|
| **AND** | 63.1% | 71.0% | **79.4%** |
| One condition | 83.9% | 86.5% | 90.4% |
| OR | 74.0% | 79.4% | 85.3% |
| Contains NOT | 55.5% | 63.7% | 74.3% |
| **All** | 67.0% | 73.6% | **81.2%** |

**Reading more has helped so far, but by less each time.** Recall@100 of the tool, over all queries:

| Documents read | 100 | 150 | 200 | 250 | 300 |
|---|---|---|---|---|---|
| Recall@100 | 53.0% | 56.6% | 58.5% | 60.0% | 61.0% |

If that trend continues, 1,000 would add about 3 to 4 points. It may not: the more documents it reads, the more wrong ones can push a correct one out of the top 100.

**I also checked an idea close to your graph.** Correct documents for one search are often alike, so after the reranker has found good ones, the tool could follow their links to similar documents and read those. [Earlier work](https://arxiv.org/abs/2208.08942) gained from this with a different kind of graph. On our saved results it brings no more within reach than reading further down:

| 1,000 documents to read, all queries | Correct documents among them |
|---|---|
| **The first 1,000** | **81.2%** |
| The first 650, and 350 that are linked to the best results | 80.9% |
| The first 300, and 700 that are linked to the best results | 77.7% |

So I left it out. I only tried the simple version, with our existing links.

The numbers in this section come from saved results and throwaway scripts, for planning only.

## 3. What I would do

1. **Small run.** 20 AND queries, to check the code and the time per search.
2. **AND queries (484).** The tool picks documents as it does now, but keeps the best 1,000 and rereads all of them. The models and their weights (75% reranker, 25% LateOn) stay as they are. Nothing is trained.
3. **Stop if rule 1 fails.** Otherwise run the other 1,136 queries.
4. **If the rules pass, add it to the tool** as an extra step: a "Search deeper" button on the page, and `--deep` in the terminal. The normal search stays as fast as it is.
5. **Write up,** whatever the result.

Every query is searched by models that never saw its conditions, as before.

## 4. Rules

Fixed by approval, before any score. Recall@100 is the share of correct documents in the top 100. "Surely" means the whole 95% interval.

| Question | Rule |
|---|---|
| **1. Does it find more on AND queries?** (decides) | Reading 1,000 gains at least 2 points over reading 300, and surely more than 0 |
| **2. Does it hold in general?** | Surely more than 0 over all 1,620 queries, and no query type surely loses |
| **3. Does the first page stay good?** | The first 20 results don't surely lose more than 1 point (recall@20) on AND queries or over all queries |

- **A cheaper depth.** The same run also shows the score for 500 documents, which costs about 4 seconds instead of 14. If 500 keeps at least 80% of the gain on AND queries, I build 500.
- **If rule 1 passes but rule 2 or 3 fails,** I don't build it, and we decide together.
- **My guess:** +3 points on AND queries. Rule 1 passes with 65%, rules 2 and 3 with 80% if rule 1 does.

**Not independent proof.** I chose this test after looking at the same development queries. A test-set run would be needed to claim a number publicly.

## 5. Cost

| Part | GPU-hours |
|---|---|
| Picking the 1,000 documents again, all queries | about 0.7 |
| Rereading for AND queries, 339,000 pairs | about 1.9 |
| Rereading for the others, 795,000 pairs | about 4.4 |
| **Total** | **about 7,** or about 2 if rule 1 fails |

It fits into one night, can be continued after a stop, and needs little disk. The laptop must stay plugged in, with the lid open.

## 6. What approval covers

Steps 1 to 5, for about 7 GPU-hours.

**Not covered:** another run on QUEST's test set, scoring ProSearch or LIMIT+ again, any training, and publishing anything.

## 7. Results (2026-12-27)

| Rule | Result |
|---|---|
| **1. Does it find more on AND queries?** (decides) | **Passed.** +2.9 points (+1.5 to +4.3) |
| **2. Does it hold in general?** | **Passed.** +2.5 points over all queries (+1.9 to +3.0), and every query type gains |
| **3. Does the first page stay good?** | **Passed.** The first 20 results are as good as before, but no better |

Recall@100, the share of correct documents in the top 100, on the 1,620 development queries:

| Queries | Reads 300 | Reads 500 | **Reads 1,000** | Gain of 1,000, points |
|---|---|---|---|---|
| **AND** (484) | 0.567 | 0.586 | **0.596** | +2.9 (+1.5 to +4.3) |
| AND, 2 conditions (250) | 0.618 | 0.641 | 0.647 | +3.0 (+1.2 to +4.9) |
| AND, 3 conditions (234) | 0.513 | 0.528 | 0.541 | +2.8 (+0.6 to +5.0) |
| One condition (218) | 0.806 | 0.821 | 0.821 | +1.5 (+0.3 to +2.7) |
| OR (474) | 0.686 | 0.702 | 0.711 | +2.4 (+1.7 to +3.2) |
| Contains NOT (444) | 0.477 | 0.496 | 0.503 | +2.5 (+1.7 to +3.5) |
| **All** (1,620) | 0.610 | 0.627 | **0.634** | +2.5 (+1.9 to +3.0) |

- **Built at 1,000, not 500.** Reading 500 keeps 66% of the gain on AND queries, and the rule asked for 80%.
- **The gain is not on the first page.** The first 20 results hold as many correct documents as before (-0.0 points on AND, -1.1 to +1.1). So a deeper search now shows the best 100 results instead of 20. The plan didn't say that, but without it the button would seem to do nothing.
- **Most searches stay the same.** Of the 484 AND searches, 78 find more, 373 the same and 33 less.
- **Reading even further would bring little.** The step from 300 to 500 adds 1.9 points on AND queries, and the step from 500 to 1,000 only 1.0. The 1,000 documents hold 81.0% of the correct ones, and the top 100 only 59.6%, so about half of what is missing was read but ranked too low.
- **My guess was +3 points,** close to the result.

**In the tool.** The page has a "Search deeper" button below the results, and the terminal has `--deep`. The button only reads the 700 documents that the normal search didn't, so it takes about 15 seconds. The normal search is as fast as before.

| Seconds, on QUEST | Half | 9 in 10 | Slowest |
|---|---|---|---|
| Normal search (20 searches) | 7.1 | 8.6 | 8.7 |
| "Search deeper" after it (the same 20) | 15.3 | 17.7 | 19.2 |
| `--deep` at once, in the terminal (10 of them) | 21.3 | 23.5 | 24.8 |

**Cost:** about 6.4 GPU-hours, a little less than the 7 planned. The project has used about 62 in total.

**Still open:** the gain is measured on development queries only. Confirming it on the test set needs your approval.
