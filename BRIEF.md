# Multi-condition retrieval: project brief

Status: **the research is finished** (2026-12-27). Our best search finds 64.8% of the correct documents over all QUEST test queries, and 60.9% on AND queries. The first round stopped by its own rule, so LLM-written facts were never built. After that, eight more plans tested other ideas, trained two models, checked them on two other datasets and built a [search tool](TOOL.md). [REPORT.md](REPORT.md) has the results, [EXPERIMENTS.md](EXPERIMENTS.md) the full log, and [plans/](plans/) the rules of each test. The rest of this file is the brief the project started from, with later decisions added. The one item still marked **PROPOSED** was never approved or used.
Last updated: 2026-12-27

## 1. Problem

When a search has several conditions, vector search misses documents that meet all of them and returns ones that meet only some.

Example: "Remote jobs, in healthcare, that don't need a degree." The search returns remote healthcare jobs that require a degree, while a perfect match sits far down the list.

Suspected cause (a hypothesis, not a fact): each document is squeezed into one vector, which captures the overall topic rather than a checklist. Researchers disagree about this; see the first two papers in section 2.

### Decisions made
- Text only. No video or images.
- Conditions are known only at query time. If they were known in advance, this would be extraction plus SQL.
- A condition is judged only on what the document says: yes, no, or not stated.
- "Not stated" fails a required condition, but passes a NOT condition.
- AND queries decide success. OR and NOT queries are reported but don't decide it.
- The goal is deep understanding, public code, and a paper if the results justify one.
- Personal project: public or synthetic data only, on personal hardware. No employer data, code, or systems.
- Everything runs locally. No paid APIs. Only models with open licences that allow reuse.

### Out of scope for now
- Proving or estimating how many matches were missed. A July 2026 preprint covers much of the theory (https://arxiv.org/abs/2607.21480).
- Approximate-index tuning. Use exact search first, so index errors can't be confused with embedding errors.

## 2. What exists

| Approach | Where it falls short |
|---|---|
| Metadata filters | Only work for fields defined in advance |
| Rerankers (a slower model that re-scores a candidate list) | Can't recover documents missing from that list |
| Multi-vector (ColBERT-style, one vector per word piece) | Better matching, much larger index than one vector per document. A fact index is large too (section 4) |
| Splitting only the query | Mixed evidence; see below |
| LLM checks every document | Accurate but slow and expensive |

Background papers (some were read only in part, so check any number before citing it):
- LIMIT, theoretical limits of single-vector retrieval: https://arxiv.org/abs/2508.21038
- Follow-up disputing dimension as the main cause: https://arxiv.org/abs/2603.29519
- MultiConIR, performance drop as conditions grow: https://arxiv.org/abs/2503.08046
- QUEST, queries with and/or/not: https://arxiv.org/abs/2305.11694
- LOTUS, LLM semantic operators: https://arxiv.org/abs/2407.11418
- Larch, ordering multiple semantic filters: https://arxiv.org/abs/2606.07923
- Stretto, guarantees across multiple operators: https://arxiv.org/abs/2602.04430

### Literature check, 2026-12-23: has our hypothesis been tested?

**Partly, yes. The method is already published.** What we did not find is a test of it on our problem.

A "proposition" is a single, self-contained fact taken from a text.

| Paper | What it tested | Result | What it leaves open |
|---|---|---|---|
| MixGR, EMNLP 2024, https://arxiv.org/abs/2407.10691 | Splits documents into propositions **and** queries into subqueries, takes the best proposition per subquery, then averages. This is steps 1-3 of our hypothesis | On five science datasets, split-both alone was about level with ordinary search for the stronger models (for example 52.3 vs 52.2, and 53.5 vs 54.0, nDCG@5). Combining it with ordinary search gained 5-18% on trained models. On three non-science datasets, split-both alone was worse for all six models | Subqueries aren't strict AND conditions. No recall reported. No "split query + ordinary chunks" control. No LLM cost |
| Dense X, EMNLP 2024, https://arxiv.org/abs/2312.06648 | Splits documents only | Propositions beat sentences and passages on question answering | No multi-condition queries |
| NSFL, TMLR Oct 2026, https://arxiv.org/abs/2604.10604 | Splits queries only, on **QUEST** | Averaged over query types, simply combining condition scores (minimum or product) was worse than not splitting. Mixing in the whole-query score helped, but on AND queries recall@100 rose only about 1 point for the one model reported | Documents stay whole |
| n-Clue, Jul 2026, https://arxiv.org/abs/2607.24165 | AND queries over long documents, split query, large chunks | Splitting the query raised its main score by 6.8-7.3 points for two embedding models | No facts or sentences; chunks were 3,072 tokens |
| Stage-aware study, Jun 2026, https://arxiv.org/abs/2606.08577 | Splits queries only | Hurt first-stage search, helped reranking for queries with four or more conditions | Documents stay whole. Queries with two or three conditions weren't split |
| QUEST reproduction, SIGIR 2026, https://arxiv.org/abs/2605.03824 | Modern models on QUEST | Best recall@100 is 0.42 across all test queries; Qwen3-Embedding-8B gets 0.384; BM25 gets 0.197 | No splitting of documents |

Limits of this check: we searched the web, arXiv and citation lists for one session. "Not found" doesn't prove that no such paper exists.

## 3. Hypothesis

Original: splitting the documents as well as the query improves recall at the same LLM cost.

1. Break each document into small, single facts and embed each one.
2. Search for each condition among those facts.
3. Combine scores by document, favoring documents that match every condition.
4. Have an LLM check only the top candidates.

**Narrower question (approved)**, because the method itself is no longer new:

> For AND queries, when does splitting documents into LLM-written facts find more full matches than splitting them for free into sentences or small chunks, once the LLM cost of writing the facts is counted?

This stays useful even if the answer is "never".

Main risks:
- Ordinary chunking or sentence splitting may give most of the benefit. Both are baselines.
- Step 3 may hurt by itself. NSFL found that simple "must match every condition" scoring did worse on QUEST. We test both averaging and minimum.

## 4. Metrics

**Recall@100** is the share of a query's correct documents that appear in its top 100 results.

- Main: recall at a fixed budget of 100 LLM checks per query, on AND queries. Before the LLM step exists, this is recall@100.
- Three-condition AND queries are always shown separately as well.
- Precision: share of returned documents that meet every condition. Reported once the LLM step exists.
- Drop-off: change in recall as the number of conditions grows. Read with care, because the QUEST query types also differ in topic and answer count.
- Cost: index size, latency, and LLM use. LLM use for indexing and for searching are reported separately, plus the total.

Target: on AND queries, beat the strongest baseline's recall@100 by 10 points. A win only counts if it also beats "split query + small chunks" and "split query + single sentences".

Why indexing cost matters: one LLM call per QUEST document is 325,505 calls. Checking 100 candidates for all 1,727 test queries is 172,700.

Index size, estimated for QUEST: one vector per document 0.5 GB; one per sentence 14 GB; compressed ColBERT about 7.6 GB.

Report confidence intervals across queries, and break results down by query type and number of conditions.

### Which labels count
- Main score: QUEST's own labels, so results compare with published work.
- Second score: only matches that QUEST's annotators rated as having complete evidence in the text. It covers 210 of the 484 development AND queries.
- Manual review of about 50 apparent misses and false positives before trusting the scores. **Dropped by the owner on 2026-12-26**, so we don't know how often QUEST's labels are wrong here.

## 5. Datasets

| Dataset | Use | Caveat |
|---|---|---|
| QUEST: https://github.com/google-research/language/tree/master/language/quest | Main test. 3,357 queries over 325,505 entities; 1,307 train, 323 validation, 1,727 test | Labels are incomplete. At most 3 conditions. See below |
| MultiConIR: https://github.com/EIT-NLP/MultiConIR | Drop-off from 1 to 10 conditions | Hard negatives are partly LLM-written |
| n-Clue: https://github.com/sunggukcha/n_clue | **PROPOSED** second real dataset: 1,000 AND queries, 2,021 long documents, with partial matches labelled | Source documents must be fetched separately. Not yet inspected |
| SSRB: https://neurips.cc/virtual/2025/poster/121702 | Scale: 14M records, 8,485 test queries | LLM-generated |
| Our own synthetic set | Debugging, since every answer is known | Not realistic |

### QUEST facts, checked 2026-12-23
- Files are public, with no login: `documents.zip` is 347 MB (943 MB unzipped); query files total under 10 MB. The format is one JSON object per line.
- **Licence:** the README puts "all code and models" under Apache 2.0 but doesn't mention the data, and the paper gives no licence. The text comes from Wikipedia, which has its own share-alike licence. So we publish a download script and our scores, never the documents.
- The README says 6,307 training queries. The real file has 1,307.
- Every query marks its individual conditions, so splitting can be tested without errors from an automatic splitter. The marked wording differs from the annotators' reworded queries, so we need a control for wording.
- Documents are short: half have 208 words or fewer; the average is 452.
- 10 training AND queries have no correct documents listed. They can't be scored, so they are dropped, leaving 484 development AND queries. The test column hasn't been checked for this.
- 78 documents share a title with another. Labels use titles, so we merge duplicates.
- Labels come from Wikipedia categories. Annotators found only partial evidence in the text for about 30% of rated matches.
- Paper's recheck of errors: 28.8% of sampled false positives were really relevant, and 9-19% of sampled misses were not.
- The published category file doesn't cover all conditions of any development AND query. We therefore **can't** automatically count results that match only some conditions; the manual review covers that.

| Query type | Development (train + validation) | Test |
|---|---|---|
| AND, 2 conditions | 250 | 271 |
| AND, 3 conditions | 234 | 236 |
| One condition | 218 | 260 |
| OR | 474 | 512 |
| Contains NOT | 444 | 448 |

Reference point: the QUEST paper reports test recall@100 of 0.197 for BM25 and 0.476 for its T5-Large dual encoder, which was trained on QUEST. Later, on 2026-12-25, we found a higher one: 0.495 for Bool-BERT-large (https://arxiv.org/abs/2503.01753), also trained on QUEST.

## 6. Plan and gates

| Phase | Work | Gate the owner approves |
|---|---|---|
| Inception | Agree on this brief | Problem, metrics, datasets |
| Construction 1 | Run baselines on QUEST ([PLAN.md](plans/PLAN.md)) | Is the problem still real, and can splitting plausibly fix it? |
| Construction 2 | Build the approach and compare | Was the target met? |
| Operation | Release code, write the paper | Is it ready to publish? |

### Stop rule for Construction 1

Stop or change the problem if either is true on the development AND queries:
1. Any baseline reaches recall@100 of 0.85 or higher.
2. "Recoverable" misses add up to less than 10 points of recall. A miss is recoverable if searching for each condition alone finds the document in its top 1,000.

Rule 1 is unlikely to trigger, since the best published score we had found by then is 0.476 across all query types. Rule 2 is the real test.

### Budget
At most 24 GPU-hours for Construction 1, in resumable runs of 10 hours or less. The owner raised the total to 45 on 2026-12-24, for [PLAN-3.md](plans/PLAN-3.md), and removed the limit on 2026-12-26. The cost of every run is still reported.

## 7. Rules of work

- Tune on train and validation only. They are combined into one development set. The owner approved training on it for test J of [PLAN-3.md](plans/PLAN-3.md) and test M of [PLAN-5.md](plans/PLAN-5.md) on 2026-12-25; there, no query is scored by a model that saw its conditions. The test set stays untouched in Construction 1, then runs once per finalized method. It was used three times: on 2026-12-24 for B10, LateOn alone and LateOn reranked, on 2026-12-25 for LateOn trained on QUEST's training queries only, and on 2026-12-26 for the same model with a reranker trained on those queries.
- Every result comes from a script with a saved config and seed.
- Log each experiment in EXPERIMENTS.md: question, setup, result, decision. Include failures.
- Do not start the next phase until the owner approves the gate.
