# Multi-condition retrieval: project brief

Status: DRAFT, Inception phase. The owner has not yet formally approved the problem statement or metrics.
Last updated: 2026-12-23

## 1. Problem

When a search has several conditions, vector search misses documents that meet all of them and returns ones that meet only some.

Example: "Remote jobs, in healthcare, that don't need a degree." The search returns remote healthcare jobs that require a degree, while a perfect match sits at rank 300.

Why it happens: each document is squeezed into one vector, which captures the overall topic rather than a checklist.

### Decisions made
- Text only. No video or images.
- Conditions are known only at query time. If they were known in advance, this would be extraction plus SQL.
- A condition is judged only on what the document says: yes, no, or not stated.
- The goal is deep understanding, public code, and a paper if the results justify one.
- Personal project: public or synthetic data only, on personal hardware. No employer data, code, or systems.

### Out of scope for now
- Proving or estimating how many matches were missed. A July 2026 preprint covers much of the theory (https://arxiv.org/abs/2607.21480).
- Approximate-index tuning. Use exact search first, so index errors can't be confused with embedding errors.

## 2. What exists

| Approach | Where it falls short |
|---|---|
| Metadata filters | Only work for fields defined in advance |
| Rerankers | Can't recover documents that were never retrieved |
| Multi-vector (ColBERT-style) | Better matching, much larger index |
| Splitting only the query | Reported to help reranking but hurt retrieval |
| LLM checks every document | Accurate but slow and expensive |

Key papers (some were read only in part or through summaries, so check any number before citing it):
- LIMIT, theoretical limits of single-vector retrieval: https://arxiv.org/abs/2508.21038
- Follow-up disputing dimension as the main cause: https://arxiv.org/abs/2603.29519
- MultiConIR, performance drop as conditions grow: https://arxiv.org/abs/2503.08046
- When to decompose queries: https://arxiv.org/abs/2606.08577
- QUEST, queries with and/or/not: https://arxiv.org/abs/2305.11694
- LOTUS, LLM semantic operators: https://arxiv.org/abs/2407.11418
- Larch, ordering multiple semantic filters: https://arxiv.org/abs/2606.07923
- Stretto, guarantees across multiple operators: https://arxiv.org/abs/2602.04430

## 3. Hypothesis

Splitting the documents as well as the query improves recall at the same LLM cost.

1. Break each document into small, single facts and embed each one.
2. Search for each condition among those facts.
3. Combine scores by document, favoring documents that match every condition.
4. Have an LLM check only the top candidates.

The individual pieces are not new. Any contribution comes from the combination and from learning when it works. A focused literature check on fact-level ("proposition") indexing is still needed.

Main risk: ordinary chunking may give most of the benefit. It must be a baseline.

## 4. Metrics

- Main: recall at a fixed budget of 100 LLM checks per query. Before the LLM step exists, this is recall@100.
- Precision: share of returned documents that meet every condition.
- Drop-off: change in recall as the number of conditions grows.
- Cost: index size, latency, and LLM calls.

Proposed target: at 3+ conditions, beat the strongest baseline's recall by 10 points at equal LLM cost.

Report confidence intervals across queries, and break results down by query type and number of conditions.

## 5. Datasets

| Dataset | Use | Caveat |
|---|---|---|
| QUEST: https://github.com/google-research/language/tree/master/language/quest | Main test. 3,357 queries over 325,505 entities; 1,307 train, 323 validation, 1,727 test | Labels are incomplete. At most 3 conditions. Check the licence |
| MultiConIR: https://github.com/EIT-NLP/MultiConIR | Drop-off from 1 to 10 conditions | Hard negatives are partly LLM-written |
| SSRB: https://neurips.cc/virtual/2025/poster/121702 | Scale: 14M records, 8,485 test queries | LLM-generated |
| Our own synthetic set | Debugging, since every answer is known | Not realistic |

Reference point: the QUEST paper reports recall@100 of 0.197 for BM25 and 0.476 for its T5-Large dual encoder (2023).

## 6. Plan and gates

| Phase | Work | Gate the owner approves |
|---|---|---|
| Inception | Agree on this brief | Problem, metrics, datasets |
| Construction 1 | Run baselines on QUEST | Is the problem still real with modern models? |
| Construction 2 | Build the approach and compare | Was the target met? |
| Operation | Release code, write the paper | Is it ready to publish? |

### Construction 1 baselines
1. BM25
2. One modern embedding model, one vector per document
3. The same model on chunks, scoring each document by its best chunk
4. Hybrid of BM25 and embeddings
5. A reranker over the best candidate list (measures ranking; it can't raise recall beyond that list)

Stop or change the problem if a simple baseline already recovers nearly all matches on multi-condition queries. Agree on the exact threshold before running.

Because QUEST labels are incomplete, manually review a sample of about 50 apparent misses and false positives before trusting the scores.

## 7. Rules of work

- Tune on train and validation only. Run the test set once per finalized method.
- Every result comes from a script with a saved config and seed.
- Log each experiment in EXPERIMENTS.md: question, setup, result, decision. Include failures.
- Do not start the next phase until the owner approves the gate.
