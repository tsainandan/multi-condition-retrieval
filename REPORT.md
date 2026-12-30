# Does splitting help searches with several conditions? A negative result

24 December 2026, updated on 29 December. Results on QUEST's development queries, with three runs on its test queries: one for three finished methods, one for a model trained on QUEST, and one that adds a reranker trained on QUEST. The trained models were also run once on two other datasets. The labels were not checked by hand (see Limits).

## Summary

Searches with several conditions, such as "remote healthcare jobs that don't need a degree", often miss documents that meet all of them. We asked whether it helps to search for each condition separately, among smaller pieces of each document.

- **Splitting the query did not help.** Searching each condition separately and combining the scores was 6.5-6.6 points worse with whole documents and chunks, and no better with sentences.
- **Splitting the documents helped a little:** 4-5 points more than using whole documents. Chunks and sentences did equally well.
- **Reranking helped most.** The best method in this first round found 37% of the correct documents in its top 100, so the problem is far from solved.
- **We stopped before writing facts with an LLM.** A rule set before the runs said to stop if splitting could recover less than 10 points. It could recover about 2. That verdict depends on a cutoff we chose, explained below.
- **A follow-up on attention and links didn't beat the best method either.** Letting query parts look across linked pieces of documents gave at most what merging our earlier results gives.
- **Storing one vector per word piece did help.** It found 39%, 5.8 points more than a twin model with one vector per document. But it helped searches with a single condition even more, so it's a better search in general, not a fix for combining conditions.
- **The best result without training uses both word-level search and reranking:** 43%, which is 6.4 points above the best method of the first round. **The test set confirmed the gain:** 5.3 points. Our target was 10 points, so this method doesn't meet it.
- **Training the word-level model on QUEST helped more than anything since:** 48% on development queries, on conditions it never saw in training. That is 11.5 points above the best method of the first round, so the target is met.
- **The test set confirmed that too, and it beats every published result we found.** Over all 1,727 test queries the trained model finds 56% of the correct documents. The best published score we found is 49.5%.
- **A document can't simply be squeezed into a few components.** Merging its word vectors into 32 lost 19 points.
- **Adding a reranker trained on QUEST gives our best result, and the test set confirmed it:** 65% of the correct documents over all test queries, 9 points more than the trained model alone. On searches that join conditions with AND it finds 61%.
- **Linking documents through shared points didn't find more.** But for searches that join conditions with AND, the links worked almost as well as the full vectors, in about 0.15 GB instead of 25.
- **With the trained reranker on top, that small index matched the full one on AND searches, but not in general.** Over all search types it was 4 points worse, so it can't replace the full index.
- **Training on QUEST also helps on other documents, but only a little.** On paragraphs from science papers, the trained models find 74% of the correct ones, 2.7 points more than the same models untrained. On a made-up dataset where a similar model broke down, ours didn't, but plain keyword search beat it by 9 points.
- **It also works as a tool you can use.** A local search tool gives a good first page in about 3 seconds instead of almost 3 minutes, and finds as many correct documents as the full search.
- **Reading deeper finds a little more.** If the reranker reads 1,000 documents instead of 300, the top 100 holds 2.5 points more of the correct documents, but the first 20 results don't get better.
- **More training searches of the simple kind hardly helped.** With 5,000 more, each with one condition, the reranker gained 0.2 points on searches that join conditions with AND, which could be chance. The word-level model gained nothing from them.
- **Subtracting what a search doesn't want hardly helped.** On searches with "not", it gained 1.7 points for the word-level search alone, and 1.4 of them came from simply leaving the "not" part out.
- **A small network that reads every document missed its goal but helps in general.** On searches that join conditions with AND it gained 2 points, and we had asked for 5. Over all search types it gained 4.7 alone and 2.4 with the reranker, most on "or" and "not". We haven't run it on the test set.
- **Why correct documents are missed: they don't say the condition.** On AND searches, 86% of the correct documents leave at least one condition unsaid. Our best search finds 94% of those that say everything, and 32% of those that leave out two or more. Changing the texts showed that this is the cause.
- **Extra vectors for what a document leaves out didn't help.** A model learned them by deleting words from documents. They captured the topic of a document but not the missing facts, and searches with AND gained nothing.
- **Language models know much of what is missing, but only when asked.** Asked whether a document fits a condition, a free 12B model separated correct from wrong documents a little better than our trained reranker. When a smaller model wrote facts about each document before anyone searched, the search got no better.
- **Letting a language model read the first 100 results helps, but less than we asked for.** On searches with AND, the first 20 results hold 4.2 points more of the correct documents, and we had asked for 5. It takes about 20 seconds more per search.

## The question

The original idea was to break each document into short facts written by an LLM, search for each condition among those facts, and favour documents that match every condition. Published work ([MixGR](https://arxiv.org/abs/2407.10691)) had already tested most of that method, with mixed results. So we narrowed the question:

> For queries whose conditions must all be met, when do LLM-written facts beat free ways of splitting documents, once the cost of writing them is counted?

Before paying for facts, we measured the free options and how much room they leave. This report covers that step.

## What we did

**Data.** [QUEST](https://arxiv.org/abs/2305.11694) has 325,427 Wikipedia documents after merging duplicate titles. We used its 484 training and validation queries that join two or three conditions with AND and list at least one correct document. We trained nothing except where a section says so, tuned nothing on the scores (except where a follow-up says so), and used the test set only for finished methods.

**Score.** Recall@100 is the share of a query's correct documents that appear in the top 100 results. Brackets show 95% confidence intervals.

**Methods.** An embedding model turns text into a list of numbers (a vector), so that similar texts get similar vectors. We compared:

- **Documents** as one vector each, as 100-word chunks (1.6 million), or as single sentences (9.4 million). A document scores as well as its best piece.
- **Queries** used whole, or split into the conditions QUEST marks. Condition scores were averaged, or the lowest one was used.
- **Keyword search** (BM25), combinations of ranked lists, and a reranker: a slower model that rereads the top 300 results and reorders them.

QUEST's marked conditions use cleaner wording than its queries. To keep that from favouring splitting, we compare split queries with the whole query in the same original wording.

## Results

Recall@100 on the 484 queries:

| Method | All | 2 conditions | 3 conditions |
|---|---|---|---|
| Keyword search | 0.159 (0.137-0.183) | 0.182 | 0.135 |
| Whole documents | 0.231 (0.204-0.259) | 0.261 | 0.199 |
| Sentences | 0.273 (0.243-0.303) | 0.291 | 0.253 |
| Chunks | 0.279 (0.248-0.309) | 0.312 | 0.243 |
| Keywords + chunks | 0.296 (0.266-0.327) | 0.333 | 0.256 |
| Whole documents + sentences + split query on sentences | 0.321 (0.290-0.354) | 0.355 | 0.286 |
| **Keywords + chunks, reranked** | **0.369 (0.335-0.402)** | 0.413 | 0.321 |

### Splitting the query

| Documents | Whole query, same wording | Split, averaged | Difference | Split, lowest score |
|---|---|---|---|---|
| Whole | 0.223 | 0.157 | -0.066 (-0.083 to -0.050) | 0.129 |
| Chunks | 0.262 | 0.197 | -0.065 (-0.086 to -0.045) | 0.161 |
| Sentences | 0.263 | 0.247 | -0.015 (-0.040 to +0.009) | 0.203 |

- With sentences, the interval includes zero, so there may be no difference.
- Using the lowest score, the stricter "must match everything" rule, was worse than averaging every time.
- The measured loss was larger for three conditions than for two in all three rows, though we didn't test that gap itself.

### Splitting the documents

With the whole query, chunks beat whole documents by 0.048 (0.025 to 0.069), and sentences beat them by 0.041 (0.017 to 0.066). Sentences and chunks differed by only 0.006, which is within the noise.

### Why splitting the query fails here

One condition is a weak search by itself. Searched alone among sentences, it finds only 33% of the query's correct documents in its top 1,000. One likely reason is that a broad condition matches thousands of documents, and nothing puts the ones that also meet the other conditions first. The whole query carries that information; a single condition doesn't.

## Why we stopped

We set two stop conditions before any run:

| Stop if | Measured | Verdict |
|---|---|---|
| Any method reaches recall@100 of 0.85 | 0.369 | continue |
| Splitting could recover less than 10 points of recall | 2.1 points (1.4 to 2.9) at best | **stop** |

A missed document counts as recoverable if every condition, searched alone, ranks it in its top 1,000.

**The verdict depends on that 1,000.** After seeing the result, we checked other cutoffs, using sentences:

| Top results kept per condition | Recoverable points | Documents in every condition's list (median) |
|---|---|---|
| 1,000 (the rule) | 2.1 | about 20 |
| 3,000 | 6.9 | about 160 |
| 10,000 | 19.5 | about 1,600 |

At 10,000 the rule would have said continue. But something would then have to pick the right documents out of about 1,600 per query. Our split-query searches already tried a simple version of this, since they score every document with no cutoff, and they didn't beat the whole query.

## Follow-up: attention and links

An LLM reads by letting each word look at all the others, weigh them, and combine what it finds. We tried the same idea on the stored vectors, without training anything:

| Test | Recall@100 | Compared with | Difference |
|---|---|---|---|
| Each query part takes a weighted average over all sentences | 0.285 | best single sentence, 0.263 | +0.023 (+0.008 to +0.038) |
| Sentences also use the score of their whole document | 0.309 | best single sentence, 0.263 | +0.047 (+0.029 to +0.066) |
| The reranker also follows links to similar documents | 0.350 | the same reranker without links, 0.369 | -0.019 (-0.035 to -0.003) |

- **The first two gains don't come from attention.** They come from combining several scores. Merging our earlier ranked lists gives 0.307, the same as the second test within the noise. We added that comparison after seeing the result.
- **Links between similar documents hurt.** Only 15% of correct documents are linked from another correct one, so following links pushed out more correct documents than it brought in.
- **Random links did worse than real ones** in both link tests. The links carry some information, but not enough.

Settings for the first two tests were always chosen on other queries than the ones being scored.

## Follow-up: one vector per word piece

The tests above set the attention weights by hand. In a ColBERT-style model, matching word by word is learned. A word piece is a word or part of a word. The model stores one vector for each, and every word piece of the query looks for its best match in the document. We compared two models of the same size, from the same makers, with the same training setup: [LateOn](https://huggingface.co/lightonai/LateOn) (one vector per word piece) and [DenseOn](https://huggingface.co/lightonai/DenseOn) (one per document). The rule was set beforehand: a gain of at least 3 points, with the interval above zero.

| Method | All | 2 conditions | 3 conditions |
|---|---|---|---|
| DenseOn, one vector per document | 0.329 (0.298-0.361) | 0.380 | 0.275 |
| **LateOn, one vector per word piece** | **0.387 (0.355-0.420)** | 0.438 | 0.332 |
| Best earlier method (keywords + chunks, reranked) | 0.369 (0.335-0.402) | 0.413 | 0.321 |

- **It passed:** +0.058 (+0.034 to +0.082). A second check with shorter texts agreed.
- **It may not beat the best earlier method.** The lead of 0.018 could be chance (-0.007 to +0.043).
- **The gain isn't about several conditions.** Queries with one condition gained 0.130 (0.097 to 0.163).
- **The choice of model mattered more than the storage.** DenseOn beats our earlier whole-document search by 0.098 (0.069 to 0.126), also with one vector per document. We added that comparison after seeing the result.
- **It costs about 50 times more storage:** 25 GB against 0.5 GB.

### Reranking those results

We then gave LateOn's top 300 to the reranker used in the best earlier method. Only the list it starts from changed. The same rule was set beforehand.

| Method | All | 2 conditions | 3 conditions |
|---|---|---|---|
| Keywords + chunks, reranked | 0.369 (0.335-0.402) | 0.413 | 0.321 |
| LateOn alone | 0.387 (0.355-0.420) | 0.438 | 0.332 |
| **LateOn, reranked** | **0.432 (0.400-0.467)** | 0.482 | 0.380 |

- **It passed:** +0.064 over the best earlier method (+0.040 to +0.087), and +0.046 over LateOn alone (+0.026 to +0.065).
- **It misses our overall target** of 0.469, which is 10 points above the best method of the first round.
- **Every correct document was found for 21% of the queries,** against 17% before.

## First check on the test set

Everything above was measured on development queries. We then ran three finished methods once on QUEST's test queries, with nothing changed. The rule was set beforehand: the gain is confirmed if LateOn reranked beats the best method of the first round with the interval above zero.

Recall@100 on the 507 test queries that join two or three conditions with AND:

| Method | All | 2 conditions | 3 conditions |
|---|---|---|---|
| Keywords + chunks, reranked | 0.374 (0.342-0.405) | 0.372 | 0.375 |
| LateOn alone | 0.397 (0.364-0.429) | 0.411 | 0.380 |
| **LateOn, reranked** | **0.426 (0.394-0.459)** | 0.441 | 0.410 |

- **Confirmed:** +0.053 over the best method of the first round (+0.030 to +0.077).
- **With three conditions alone it isn't certain:** +0.034 (-0.001 to +0.070).
- **The target of 10 points isn't met.** It would be 0.474.

**Against published results.** Those cover all 1,727 test queries, including OR and NOT. LateOn alone scores 0.461 (0.445-0.476) on them. The best we had found by then is [0.476](https://arxiv.org/abs/2305.11694) for a model trained on QUEST, and [0.419](https://arxiv.org/abs/2605.03824) for models that weren't. So LateOn is above the untrained ones and slightly below the trained one. This comparison is rough: our keyword search scores 0.232 here, against 0.197 in the QUEST paper, so differences in setup can be worth a few points.

## Three attempts to beat the best published result

After the test run, we set a harder goal: beat 0.476, the best published score we had found by then. We tried three ideas that train nothing, all starting from LateOn. The rule for the first two was the same as before: at least 3 points over LateOn reranked on the 484 development AND queries, with the interval above zero.

| Test | Recall@100 | Difference | Verdict |
|---|---|---|---|
| **Learn while searching.** Read the best results with the reranker, use what they say to adjust the search, then read some new documents | 0.430 | -0.002 against LateOn reranked (-0.014 to +0.009) | Failed |
| **Check each condition.** The reranker judges every condition by itself, and we mix that with its judgement of the whole query | 0.419 | -0.013 against LateOn reranked (-0.022 to -0.005) | Failed |
| **Rerank every query type,** not only AND | 0.492 (0.476-0.508) over all 1,620 development queries | +0.036 against LateOn alone (+0.029 to +0.044) | Passed |

- **Learning while searching** did no better than its control, which learned from shuffled, meaningless scores (0.440).
- **Checking each condition** made results worse because the reranker judges a single condition less well. It ranks a correct document above a wrong one 74% of the time that way, against 81% with the whole query.
- **Reranking every type** is above 0.476, but on development queries. The published score is on test queries, so this doesn't show that we beat it.

## Training LateOn on QUEST

All the attempts above use finished models. So we asked whether LateOn gets better by learning from QUEST itself: we showed it queries with correct and wrong documents, and adjusted it so that the correct ones score higher.

QUEST reuses conditions between queries, so a model could score well just by remembering. To prevent that, we split the 1,620 development queries into three parts that share no conditions. Each part was scored by a model trained only on the other two. The rule was set beforehand: at least 3 points on AND queries, with the interval above zero.

| Queries | Plain LateOn | Trained LateOn | Difference |
|---|---|---|---|
| **AND** | 0.387 (0.355-0.420) | **0.484 (0.450-0.518)** | +0.097 (+0.070 to +0.124) |
| 2 conditions | 0.438 | 0.531 | +0.093 (+0.058 to +0.130) |
| 3 conditions | 0.332 | 0.433 | +0.102 (+0.061 to +0.141) |
| One condition | 0.712 | 0.758 | +0.046 (+0.022 to +0.070) |
| OR | 0.567 | 0.609 | +0.042 (+0.026 to +0.059) |
| Contains NOT | 0.286 | 0.382 | +0.096 (+0.077 to +0.115) |
| All 1,620 | 0.456 (0.439-0.472) | 0.530 (0.514-0.546) | +0.074 (+0.063 to +0.085) |

- **It passed,** in each of the three parts as well.
- **AND and NOT queries gained about twice as many points as the others,** though we didn't test that gap itself.
- **It doesn't look like remembering.** The gain is about as large on documents that are never correct for a query in another part.
- **Reranking hardly helps anymore.** It raises the trained model from 0.484 to 0.492, which could be chance (-0.013 to +0.029).
- **Against the best published result,** 0.476: our 0.530 is higher, but it's measured on development queries and the published score on test queries. So we ran it on the test set.

## The trained model on the test set

We trained one model on QUEST's 1,297 training queries, with the settings that all three parts had chosen. It first had to beat plain LateOn on the 323 validation queries, and did, by 0.109 (0.081 to 0.136). Then it searched the 1,727 test queries once. The rules were set beforehand, and nothing was changed afterwards.

| Test queries | Plain LateOn | Trained LateOn | Difference |
|---|---|---|---|
| **All 1,727** | 0.461 (0.445-0.476) | **0.560 (0.544-0.575)** | +0.099 (+0.088 to +0.110) |
| AND | 0.397 (0.364-0.429) | 0.521 (0.487-0.554) | +0.124 (+0.097 to +0.152) |
| 2 conditions | 0.411 | 0.531 | +0.120 (+0.085 to +0.156) |
| 3 conditions | 0.380 | 0.510 | +0.130 (+0.088 to +0.172) |
| One condition | 0.680 | 0.729 | +0.049 (+0.026 to +0.072) |
| OR | 0.552 | 0.632 | +0.080 (+0.063 to +0.098) |
| Contains NOT | 0.301 | 0.423 | +0.122 (+0.103 to +0.141) |

- **It beats the best published results we found.** Our rule asked for the whole interval to be above 0.476. After the run we found a higher score, [0.495](https://arxiv.org/abs/2503.01753), also from a model trained on QUEST. The whole interval is above that as well.
- **The original target is met.** On AND queries it is 0.148 above the best method of the first round (0.117 to 0.178). The target was 0.10.
- **Part of the gain needs familiar conditions.** 57% of the test queries share a condition with a training query. They gain 0.122 (0.107 to 0.138). The rest gain 0.068 (0.053 to 0.084).
- **The comparison with published scores is rough.** Our keyword search scores 0.035 higher than the QUEST paper's. Taking that off our result still leaves it above 0.495, interval included. The 0.495 paper doesn't say which queries it used.

## Follow-up: fewer components per document

One vector per word piece works best, but it takes about 306 vectors per document. Could a document be stored as a few **components** instead, each one an average of vectors that are close in meaning? We merged the trained model's stored vectors and searched again. The rule was set beforehand: 32 components are enough if AND queries lose less than 3 points, interval included.

Change in recall@100 on the 484 development AND queries, against 0.484 without merging:

| Components per document | Grouped by meaning | Grouped by word order | Random groups | By meaning, longer documents get more |
|---|---|---|---|---|
| 1 | -0.441 | -0.441 | -0.441 | -0.395 |
| 8 | -0.307 | -0.387 | -0.447 | -0.285 |
| **32** | **-0.194 (-0.222 to -0.167)** | -0.362 | -0.432 | -0.113 (-0.137 to -0.089) |
| 128 | -0.065 (-0.084 to -0.047) | -0.217 | -0.324 | -0.032 (-0.044 to -0.020) |

- **It failed clearly.** Even 128 components lose more than the limit.
- **Grouping by meaning is still the right way to group.** At 32 it beats word order by 0.167 (0.141 to 0.194).
- **Longer documents need more components.** Giving them more, for the same total storage, does better at every size.
- **This doesn't show that few components can't work.** The model was trained to use all its vectors. One trained to write a few might do much better.

## Training the reranker

Our earlier reranker had never learned from QUEST, and it no longer helped the trained LateOn. So we took a newer one, [ettin-reranker-400m](https://huggingface.co/cross-encoder/ettin-reranker-400m-v1), and trained it the same way: on two parts of the development queries, then scored on the third, which shares no conditions with them. It reorders the top 300 results of the trained LateOn. The rule was the usual one: at least 3 points on AND queries, with the interval above zero.

| Development queries | Trained LateOn | With the trained reranker | Difference |
|---|---|---|---|
| **AND** | 0.484 | **0.558** | +0.074 (+0.056 to +0.092) |
| 2 conditions | 0.531 | 0.607 | +0.075 (+0.053 to +0.099) |
| 3 conditions | 0.433 | 0.505 | +0.072 (+0.044 to +0.101) |
| One condition | 0.758 | 0.810 | +0.052 (+0.036 to +0.069) |
| OR | 0.609 | 0.687 | +0.078 (+0.069 to +0.087) |
| Contains NOT | 0.382 | 0.471 | +0.089 (+0.077 to +0.101) |
| **All 1,620** | 0.530 | **0.606** | +0.076 (+0.069 to +0.083) |

- **It passed,** in each of the three parts as well.
- **It doesn't look like remembering.** On AND queries, the gain is 0.071 on documents that are never correct for a query in another part.
- **Most of the gain doesn't need training.** The same reranker as published already gives 0.047 of the 0.076; see "How much comes from training?"
- **It is slow:** about 5 seconds per query on this laptop, to read 300 documents.
- **The test set confirmed it;** see below.

### On the test set

We trained one reranker on QUEST's 1,297 training queries, with the settings chosen before. It first had to beat the trained LateOn on the 323 validation queries, and did, by 0.087 (0.072 to 0.102). Then it reordered the results of the 1,727 test queries once. The rules were set beforehand: the same as above, plus an interval above zero over all queries.

| Test queries | Trained LateOn | With the trained reranker | Difference |
|---|---|---|---|
| **All 1,727** | 0.560 | **0.648 (0.633-0.663)** | +0.088 (+0.081 to +0.096) |
| AND | 0.521 | 0.609 (0.576-0.641) | +0.088 (+0.069 to +0.107) |
| 2 conditions | 0.531 | 0.606 | +0.075 (+0.050 to +0.101) |
| 3 conditions | 0.510 | 0.612 | +0.102 (+0.074 to +0.133) |
| One condition | 0.729 | 0.785 | +0.056 (+0.040 to +0.072) |
| OR | 0.632 | 0.722 | +0.090 (+0.082 to +0.100) |
| Contains NOT | 0.423 | 0.527 | +0.104 (+0.094 to +0.115) |

- **It is well above the best published result we found,** [0.495](https://arxiv.org/abs/2503.01753). Our keyword search scores 0.035 higher than the QUEST paper's, so our setup may be worth that much. Taking it off still leaves 0.613 (0.598 to 0.628). It isn't an equal race, though: most published scores come from search alone, without a second model that reads the results.
- **It also works on conditions it never saw in training,** but less: +0.069 (0.059 to 0.080), against +0.102 for the rest.
- **It rarely hurts.** 873 queries got better, 94 got worse, and the rest stayed the same.

## Follow-up: points shared between documents

The merging above squeezed each document by itself. Here documents share. From a sample of 8,000 documents we picked 65,536 points, each standing for a group of similar word vectors. Then we linked every document to the points nearest to its own vectors. Documents that say similar things then meet at the same points, like a graph. We asked two questions, with the rules set beforehand.

Change in recall@100 against the trained LateOn:

| Use of the points | AND queries | All query types |
|---|---|---|
| **To find more:** the best way, chosen on other queries | +0.003 (-0.007 to +0.014) | +0.000 (-0.004 to +0.005) |
| **To save space:** search the links alone | -0.005 (-0.026 to +0.017) | -0.068 (-0.079 to -0.057) |

- **They don't find more.** We tried giving rare points more weight, and searching again with rare points that the best documents share. The second did better than adding random points, by 0.013 on AND queries (0.001 to 0.025), so sharing means something. It just isn't enough.
- **They save a lot of space, at a price.** The links would take about 0.15 GB instead of 25. AND queries lose almost nothing, which met our rule. But queries with one condition lose 0.141 and OR queries 0.130. Our rule should have covered those too.
- **The trained reranker is the clear winner of the two:** 0.071 better on AND queries (0.052 to 0.089).

### The small index with the trained reranker

If the links find enough good documents, the reranker might do the rest. So we took the top 300 found by the links alone and reranked them with the trained reranker. Nothing was tuned. The rule: the small index can replace the full one if it surely loses less than 0.03, on AND queries and over all types.

| Development queries | Full index, reranked | Small index, reranked | Difference |
|---|---|---|---|
| **AND** | 0.558 | **0.563** | +0.005 (-0.013 to +0.023) |
| One condition | 0.810 | 0.713 | -0.097 (-0.130 to -0.066) |
| OR | 0.687 | 0.597 | -0.090 (-0.107 to -0.075) |
| Contains NOT | 0.471 | 0.456 | -0.015 (-0.028 to -0.002) |
| **All 1,620** | 0.606 | **0.564** | -0.042 (-0.052 to -0.033) |

- **It failed.** AND queries lose nothing we can measure, but queries with one condition and OR queries lose a lot.
- **The loss happens when finding documents, not when ordering them.** Over all types, the links' top 300 holds 0.045 fewer of the correct documents than the full index's, and the reranker can't bring those back.
- **It still beats the trained LateOn without a reranker,** by 0.034 over all types (0.023 to 0.045), though not for queries with one condition.
- **The size is worked out, not built.** We didn't build a packed index or measure its speed, and the reranker also needs the documents' text.

## How much comes from training?

Our best search trains two published models on QUEST. To see what that adds, we also ran the reranker exactly as published, on the results of the published LateOn and of the trained one. There was no rule to pass here.

| Recall@100 on development queries | AND | All 1,620 |
|---|---|---|
| Published LateOn | 0.387 | 0.456 |
| Published LateOn + published reranker | 0.447 | 0.506 (0.489-0.523) |
| Trained LateOn | 0.484 | 0.530 |
| Trained LateOn + published reranker | 0.536 | 0.576 (0.561-0.593) |
| **Trained LateOn + trained reranker** | **0.558** | **0.606** (0.590-0.622) |

- **Training both adds 0.099 over all queries** (0.089 to 0.110), and 0.111 on AND queries (0.088 to 0.135).
- **Most of that comes from training LateOn:** 0.070. Training the reranker adds 0.029 (0.024 to 0.035).
- **The search tool that others can install uses the published pair,** because we don't share the trained models. With the full search, that pair finds about 0.51 on these queries, not 0.61.

## Does it work outside QUEST?

Everything above was trained and tested on QUEST. So we ran the same two trained models, unchanged, on two other datasets, next to the same models as published. Training is the only difference between the two pairs. The rules were set beforehand, and each dataset was run once.

- **[ProSearch](https://arxiv.org/abs/2610.41396):** 1,515 searches over 358,178 paragraphs from science papers. Most have 3 to 5 conditions, and all must hold.
- **LIMIT+:** 700 questions about what 50,000 invented people like, such as "Who likes Steak but not Software Developers?" We made them from a [2026 study's](https://arxiv.org/abs/2605.03824) description. In that study, a model trained on QUEST-style queries fell to 2% here.

| Recall@100 | ProSearch | LIMIT+ |
|---|---|---|
| Keyword search | 0.479 | **0.882** |
| Published LateOn | 0.657 | 0.745 |
| Trained LateOn | 0.667 | 0.745 |
| Published LateOn + published reranker | 0.716 | 0.791 |
| **Trained LateOn + trained reranker** | **0.743** | 0.795 |
| Trained pair against published pair | **+0.027 (+0.022 to +0.033)** | +0.004 (-0.008 to +0.017) |

- **Training on QUEST helps elsewhere, but only a little.** All six science fields gain, by 0.013 to 0.057.
- **It doesn't break down on LIMIT+.** It gets better at "A and B but not C" (+0.111) and worse at OR questions (-0.043 and -0.061).
- **Most of what LateOn learned only fits QUEST.** Training gained it 0.099 on QUEST's test queries, and 0.010 on ProSearch. The reranker carries over better: +0.035 by itself.
- **Reranking helps more than training.** On ProSearch the published reranker already adds 0.059 to the published LateOn.
- **We can't claim to beat the best published result on ProSearch.** That paper uses nDCG@10, which scores the order of the first 10 results from 0 to 1. Our system gets 0.483 (0.467 to 0.498) and the best published score is 0.474, so the lead could be chance. The trained reranker by itself gets 0.502 (0.487 to 0.517), but our rule named the pair, so that doesn't count.
- **Keyword search is best on LIMIT+,** 0.087 ahead of our system. The questions there use the same words as the documents. No single search here is best on everything.

## A local search tool

The full search compares a query with every word of every document. On QUEST that means reading 25 GB, almost 3 minutes for one search. The tool first picks about 2,000 promising documents, 1,000 through the shared points and 1,000 by keywords, and compares only those in full.

- **It finds as much as the full search.** Over the 1,620 development queries, recall@100 is 0.610 against 0.606, a difference of +0.4 points (+0.1 to +0.7). The largest loss on any query type is 0.3 points, on searches with one condition (-1.0 to +0.2). We chose the settings on the same queries, so read this as "as good", not "better".
- **The shared points alone lost 4.2 points over all types. Adding keywords closed that gap.** The two find different documents.
- **It is fast enough to use.** On QUEST, the first list appears after about 1.4 seconds, a list with the best 100 reread after about 3.5, and the final list after about 7.4.
- **It can search your own folder** of text, Markdown and PDF files, and it marks the closest words in each result. Nobody has measured how good it is on such files.

**Searching deeper.** The reranker normally reads the best 300 documents. We tested 1,000, with the same models and no training:

| Queries | Reads 300 | Reads 1,000 | Gain, points |
|---|---|---|---|
| **AND** (484) | 0.567 | **0.596** | +2.9 (+1.5 to +4.3) |
| One condition (218) | 0.806 | 0.821 | +1.5 (+0.3 to +2.7) |
| OR (474) | 0.686 | 0.711 | +2.4 (+1.7 to +3.2) |
| Contains NOT (444) | 0.477 | 0.503 | +2.5 (+1.7 to +3.5) |
| **All** (1,620) | 0.610 | **0.634** | +2.5 (+1.9 to +3.0) |

- **It helps every type of search,** but not the first 20 results (recall@20: +0.3 points over all queries, -0.1 to +0.6).
- **It is a button in the tool, not the default,** because it takes about 15 seconds more. It then shows the best 100 results instead of 20.
- **These are development queries,** and we chose the test after looking at them. The best score confirmed on the test set is still 0.648 over all queries, from the full search with 300 documents read.

[TOOL.md](TOOL.md) says how to use it.

## Limits

- **LLM-written facts were not tested.** Sentences are the closest free stand-in. Facts could still do better, for example by replacing "he" with a name.
- **Nobody checked the labels by hand.** We planned a review of 50 results and then dropped it. QUEST's labels come from Wikipedia categories, and its authors found that some "wrong" results are really correct. Label errors affect every method, but maybe not equally.
- **One embedding model for splitting.** We ran a second model (Qwen3-Embedding-0.6B) on whole documents only, where it scored lower: 0.165 against 0.231. DenseOn scored much higher (0.329), and we didn't test splitting with it. The splitting results may not hold for stronger models.
- **Splitting was tested on one dataset, with mostly short documents.** Half have 208 words or fewer. Splitting may matter more for long ones: [n-Clue](https://arxiv.org/abs/2607.24165) reports gains from splitting queries over long documents.
- **Two other datasets are not everything.** An LLM decided which ProSearch paragraphs are correct, and experts agreed with 89% of a sample. LIMIT+ is artificial. Neither looks like job search.
- **Perfect query splitting.** We used QUEST's own marked conditions, so an automatic splitter would probably do worse.
- **Unknown training data.** The makers of LateOn and DenseOn don't publish the final training data. It may include some of the Wikipedia text QUEST uses. That affects both models, but could flatter them against the older methods.
- **Mostly development data.** Only five methods were run on the test set, and only three of them on every query type: LateOn alone, the trained model, and the trained model with the trained reranker.
- **Training needs example queries.** Each LateOn model and reranker learned from about 850 to 900 of them, all with known correct documents. The one used on the test set learned from 1,297. Without such examples, a gain this large can't be expected on other documents: the models trained on QUEST gained only 2.7 points on ProSearch. The other scores can't be compared directly with published ones.

## How this fits with earlier work

- **Our main result is not new in direction.** [A stage-by-stage study](https://arxiv.org/abs/2606.08577) (June 2026) already found, on two other datasets, that splitting queries often hurts the first search and helps reranking. It only split queries with four or more conditions; ours have two or three.
- [NSFL](https://arxiv.org/abs/2604.10604) found on QUEST that simply combining condition scores was worse than not splitting, averaged over query types. A more careful method that also uses the whole query did better.
- [n-Clue](https://arxiv.org/abs/2607.24165) points the other way: over long documents, splitting the query helped two embedding models, and four general rerankers made results worse.
- **What this work adds** is a side-by-side test on QUEST of splitting the query, the documents and both, with a control for wording. We found no earlier one, but we searched for only one session.

## More training searches for the reranker

About half of the missing documents are read but ranked too low. So we gave the reranker more to learn from: 5,000 extra training searches that QUEST's authors published, and 796 AND searches we made from them. None shares a condition with a QUEST search. The rule was set beforehand: at least 0.02 more on AND queries with 1,000 documents read, with the interval above zero.

| 484 development AND queries | Today's reranker | With the extra searches | Difference |
|---|---|---|---|
| **1,000 documents read** | 0.596 | 0.598 | **+0.002 (-0.013 to +0.016)** |
| 300 documents read | 0.567 | 0.571 | +0.004 (-0.007 to +0.014) |

- **It failed,** so we stopped there and scored no other query types.
- **Part of the gain was lost through a flaw in our plan.** The balance between LateOn and the reranker was chosen with 300 documents read, but judged with 1,000. At the old balance the gain is 0.017 (0.003 to 0.030). We looked at that only after the result, and it is still below the 0.02 we asked for.

## More training searches for the word-level model

The same searches might help LateOn more than the reranker, since a reranker can't fix what LateOn never finds. LateOn first learned from all 5,796 of them, then from QUEST's own searches as before. The rules were set beforehand: at least 0.03 more on AND queries alone and 0.02 more with the reranker, with both intervals above zero, and no type of search that surely loses.

| Development queries, recall@100 | Before | With the extra searches | Difference |
|---|---|---|---|
| **AND, LateOn alone** | 0.484 | 0.483 | **-0.001 (-0.021 to +0.018)** |
| **AND, with the reranker** | 0.558 | 0.553 | **-0.004 (-0.023 to +0.014)** |
| One condition, LateOn alone | 0.758 | 0.735 | -0.024 (-0.040 to -0.008) |

**It failed.** A likely reason, which we looked up only afterwards, lies in the wrong examples. All of them came from the first 300 results of LateOn before any training. The trained model learns to push those down, but then other wrong documents move up. On AND queries, 53 of its first 100 results are wrong documents that the untrained model didn't have in its first 300, and 63 after the extra training. Taking new wrong examples from the trained model itself is a known remedy that we haven't tested.

A check halfway through should have stopped this run. It showed a gain, because it only searched documents that the untrained model had found, where such mistakes can't appear.

## Subtracting what a search doesn't want

Searches with "not" score lowest. Word-level search rewards every match and has no direct way to punish one. So we searched for the wanted part and subtracted a share of the match with the unwanted part, without training anything. The rule was set beforehand: at least 0.03 more, with the interval above zero, and more than leaving the unwanted part out.

| 444 development queries with NOT, trained LateOn alone | Recall@100 | Difference |
|---|---|---|
| Today | 0.382 | |
| Wanted part only | 0.396 | +0.014 (+0.002 to +0.025) |
| **Wanted minus unwanted** | 0.399 | **+0.017 (+0.003 to +0.031)** |

**It failed.** The unwanted part is usually close to the wanted one, such as a neighbouring region, so correct documents match it slightly better than wrong ones do.

Before this, we tried to test a tiny model that stores facts instead of words, in a made-up world of books. No version of that world was hard in the right way, so the test never ran ([PLAN-11.md](plans/PLAN-11.md), sections 11 and 13).

## A small network that reads every document

Adding up word matches is a simple way to score, and an earlier check suggested that the stored vectors hold more than it gets out of them. So we trained a small attention network, the reader, that looks at a document's stored vectors up to three times before it gives a score. It reads all 325,427 documents for each search. LateOn was then trained further together with it. The rules were set beforehand: at least 0.05 more on AND queries alone and 0.03 more with the reranker, with both intervals above zero, and no type of search that surely loses.

| Development queries, recall@100 | Trained LateOn | With the reader | Difference | Difference with the reranker |
|---|---|---|---|---|
| **AND** | 0.484 | 0.504 | **+0.020 (+0.003 to +0.037)** | **+0.014 (-0.001 to +0.030)** |
| One condition | 0.758 | 0.779 | +0.020 (+0.008 to +0.033) | +0.000 (-0.010 to +0.011) |
| OR | 0.609 | 0.669 | +0.060 (+0.050 to +0.070) | +0.032 (+0.024 to +0.039) |
| Contains NOT | 0.382 | 0.456 | +0.074 (+0.061 to +0.087) | +0.040 (+0.029 to +0.051) |
| All 1,620 | 0.530 | 0.576 | +0.047 (+0.040 to +0.054) | +0.024 (+0.018 to +0.030) |

- **It failed its goal,** which was AND queries.
- **It is a clear gain elsewhere,** and our best search without a reranker. This is measured on development queries only.
- **It didn't learn what "not" means.** Without the unwanted part of the search, the reader finds as much as with it. It learned to ignore that part, not to exclude documents that match it. We looked that up afterwards.
- **About half of the gain comes from training LateOn further,** not from the reader. On AND queries, what the reader adds by itself could be chance.

## What documents leave unsaid

After so many attempts to combine conditions better, we looked at what the missed documents have in common. For each correct document, a program checked whether the text contains the key words of every condition. "Found" means in the first 100 results of the trained LateOn with the trained reranker.

| Correct documents, 484 development AND searches | Share | Found |
|---|---|---|
| Say every condition | 9.8% | **0.942** |
| Say every condition, but partly after the 512 word pieces that the models read | 4.6% | 0.635 |
| Leave one condition unsaid | 39.8% | 0.628 |
| Leave two or three unsaid | 45.8% | **0.315** |

Documents that say everything could simply be easier. So we changed the texts of correct documents and searched again with the trained LateOn alone:

| Change to a correct document | Found before | Found after |
|---|---|---|
| Says everything: delete the key words | 0.884 | **0.152** |
| Says everything: delete as many other words | 0.884 | 0.884 |
| Leaves one condition unsaid: write it in | 0.572 | **0.929** |
| Leaves one condition unsaid: write in one from another search | 0.572 | 0.504 |

- **So unsaid conditions are the cause.** With all of them written into the correct documents, recall@100 on AND would be 0.959 instead of 0.484. This needs the correct answers, so it is an upper limit and not a method.
- **Often the search names a bigger group than the document:** a region instead of a country, or a century instead of a year.
- **Four simple remedies failed** ([EXPERIMENTS.md](EXPERIMENTS.md), entry 31). Writing regions, continents, decades and centuries into the texts lost 3.5 points on AND in a small test.
- **The word check is crude.** It accepts other endings but no other wording, so some documents counted as unsaid do say it. It also misses some endings, such as "Kenyan" for "Kenya". With a check that knows those, 84% leave a condition unsaid instead of 86%, and the shares found hardly change (0.934 for those that say everything, 0.305 for those that leave out two or more).
- **This may be stronger on QUEST than elsewhere.** Its conditions come from Wikipedia's categories, which are often bigger groups that a text has no reason to mention.

## Extra vectors for what documents leave unsaid

Can a document be stored together with what it leaves out? We gave each document 16 extra vectors and trained them with a simple exercise: delete a word from a document, then let a search for that word find it anyway. This needs no example searches. The plan had two early stops, set beforehand.

| Check, in a random eighth of all documents | Before | With the extra vectors |
|---|---|---|
| Found by a word that was deleted, 1,999 documents | 0.238 | 0.328 |
| Found by a word that is still there, the same documents | 0.516 | 0.407 |
| **Real searches that join conditions with AND (262), recall@100** | 0.316 | **0.313 (-0.004, -0.009 to 0.000)** |

- **It failed the second check,** which asked for a gain of 0.03 on AND searches, so we stopped there. No other type of search changed clearly either.
- **The extra vectors learned the topic, not the facts.** For a condition that a document doesn't say, a correct document beats 94% of all other documents that don't say it. Against the wrong documents at the top of the results it wins 49% of the time, which is a coin toss.
- **The check itself works.** With extra vectors that really hold the missing conditions, taken from the correct answers, the same searches go from 0.316 to 0.829.
- **Our reading:** the model didn't learn to work out what a text implies, and what a text doesn't even imply can't be learned from it. We tested one small model with one training.

## Asking a language model

Does a free language model know what a document leaves out? We tried Qwen3.5-4B ("small") and Gemma 4 12B in Google's compressed form ("large"), both without any training by us.

**First, asked directly.** We took 120 development AND searches, their correct documents that leave a condition unsaid, and 20 random wrong ones for each search, all from the first 300 results. A model reads a document and answers yes or no for each condition. The score counts how often a correct document stands above a wrong one; 0.5 is a coin toss.

| | Correct above wrong | Against the reranker |
|---|---|---|
| Trained LateOn | 0.721 (0.678 to 0.764) | |
| Our trained reranker | 0.865 (0.838 to 0.890) | |
| Small model | 0.888 (0.862 to 0.913) | +0.024 (-0.002 to +0.050) |
| **Large model** | **0.900 (0.873 to 0.924)** | **+0.035 (+0.007 to +0.063)** |
| Small model, title only | 0.621 | |
| Large model, title only | 0.622 | |
| Small model, document's name hidden | 0.889 | |

- **They know it, and they get it from reading.** With only the title they do poorly, and hiding the name changes nothing. That is a good sign for other files, but the models have read Wikipedia, so memory isn't ruled out.
- **The gain is largest at the very top.** Looked up afterwards, and only a rough guess from 20 wrong documents per search: with the large model, 69% of these correct documents have fewer than 20 wrong ones above them, against 54% with the reranker (+15 points, +7 to +23). For fewer than 100 wrong ones there is no clear difference (+4 points, -1 to +10).

**Then, without being asked.** The small model wrote up to 15 facts about each document without seeing any search, for 4,258 documents of 100 other random AND searches (some are in both sets). The facts were stored as extra vectors next to the document's own, and the first 1,000 results were sorted again.

| Recall@100, guessed from one in 25 of the wrong documents | | Change |
|---|---|---|
| Trained LateOn | 0.479 | |
| **With the document's facts** | **0.439** | **-0.040 (-0.089 to +0.010)** |
| With the facts of another document | 0.194 | -0.285 (-0.349 to -0.221) |

- **It failed.** The rule asked for a gain of 0.05.
- **The facts are rarely the ones that somebody searches for.** Only 7% of the unsaid conditions of correct documents are written down in one of their facts, and 21% if all facts of a document are read as one text. A document belongs to hundreds of groups, and nothing tells the model which one will matter.
- **About half of the facts only repeat words of the text,** although the model was told not to. We tested one model and one wording.

## A language model reads the first results

So we asked at the only moment when the question is known: during the search. Our best search finds and sorts documents as before. Then the small model reads the first 100 results and says for each whether it fits the whole search. The new place of a document is the average of its place before and its place by the model's answers. We used development searches that the test above hadn't touched.

| Recall@20 | Searches | Our best search | With the language model | Change |
|---|---|---|---|---|
| **AND** | 150 | 0.349 | **0.391** | **+0.042 (+0.015 to +0.073)** |
| NOT | 60 | 0.228 | 0.242 | +0.015 (-0.030 to +0.047) |
| OR | 40 | 0.476 | 0.488 | +0.012 (-0.018 to +0.043) |
| One condition | 40 | 0.661 | 0.673 | +0.013 (-0.022 to +0.048) |

- **It missed the rule.** We had asked for 0.05 on AND. The gain is surely above zero, and it is the first improvement of the first 20 results since the trained reranker.
- **More than half of the AND searches can't get better this way.** In 38 of 150, none of the first 100 results is correct. In 47, all correct ones among them are in the first 20 already.
- **The model isn't better than our reranker, but it makes other mistakes.** Its order alone changes recall@20 by +0.010 (-0.034 to +0.055). Mixing both orders is what helps.
- **It seems to understand "not".** Looked up afterwards, on 45 searches and with a simple word check: it puts correct documents above wrong ones that say the unwanted part more often than the reranker does (+10.2 points, 4.3 to 16.2). For other wrong documents the gain is smaller (+3.5, -1.0 to 7.9). None of our own models did this.
- **It costs about 20 seconds per search** and 8.5 GB on the graphics card, so it doesn't fit next to our search tool on a 12 GB card.

## What could come next

The biggest loss is what documents leave unsaid, and storing the text differently didn't win any of it back. Some gaps could be filled by careful reading: QUEST had people rate about half of these documents, and 54% of the rated AND documents that leave a condition unsaid count as complete evidence for the search. One person rated each, and the rated ones are easier to find. The rest probably needs knowledge from outside the document. A language model brings some of both, but only when it is asked. Letting the small one read the first 100 results brought 4.2 points in the first 20. The larger one judged a little better in our first check. We haven't tried it on finished searches, and it would take about 50 seconds per search.

Two gaps remain on the development AND queries. The 1,000 documents that the reranker reads in a deeper search hold 81% of the correct ones, but the top 100 hold only 60%. So about half of what is missing is found but ranked too low, and reading even further would bring little. Training the reranker on 5,000 more searches hardly changed that. The other 19% are hardly found at all. Training LateOn on the same searches brought a few more of them into its first 1,000 documents (+2.0 points), but no more into the top 100. We haven't tested training LateOn on its own mistakes by itself. It was one of several changes when we trained it together with the reader.

The local tool is built. LIMIT+ suggests one next step for it: let keyword search count in the final order too, for searches that repeat the words of the documents. Today it only helps to pick documents. We haven't tested that properly. A first look at saved QUEST results found almost nothing to gain there ([PLAN-9.md](plans/PLAN-9.md), section 2).

## Reproducing this

Everything ran locally on one laptop GPU (RTX 5070, 12 GB) in about 106 GPU-hours, using openly licensed models and no paid services. Settings and the seed are in `configs/`. Scores are in `results/`, and the full log, including failures, is in [EXPERIMENTS.md](EXPERIMENTS.md).

```bash
uv sync
uv run python scripts/download.py
uv run python scripts/run.py --config configs/full.yaml
uv run python scripts/evaluate.py runs/full
uv run python scripts/diagnose.py runs/full
uv run python scripts/depth.py runs/full
uv run python scripts/attention.py --config configs/full.yaml
uv run python scripts/words.py --config configs/full.yaml
uv run python scripts/evaluate.py runs/full
uv run python scripts/links.py runs/full
uv run python scripts/round1.py --config configs/full.yaml
uv run python scripts/train.py --config configs/full.yaml
uv run python scripts/train.py --config configs/full.yaml --rerank
uv run python scripts/components.py --config configs/full.yaml
uv run python scripts/reranker.py --config configs/full.yaml
uv run python scripts/shared.py --config configs/full.yaml
uv run python scripts/small.py --config configs/full.yaml
uv run python scripts/untrained.py --config configs/full.yaml
uv run python scripts/evaluate.py runs/full

# the test set, once for each finished method
uv run python scripts/download.py --final
uv run python scripts/final.py --config configs/test.yaml --final
uv run python scripts/final_trained.py --config configs/full.yaml --test configs/test.yaml --final
uv run python scripts/final_reranker.py --config configs/full.yaml --test configs/test.yaml --final
uv run python scripts/evaluate.py runs/test --final

# two other datasets
uv run python scripts/download_others.py
uv run python scripts/elsewhere.py --config configs/limit.yaml
uv run python scripts/elsewhere.py --config configs/prosearch.yaml

# the local search tool
uv run mcr import quest
uv run mcr import prosearch
uv run python scripts/tool_check.py --quality
uv run python scripts/tool_check.py --speed
uv run python scripts/tool_check.py --same
uv run python scripts/tool_check.py --overlap
uv run python scripts/deeper.py --config configs/deeper.yaml
uv run python scripts/deeper.py --config configs/deeper.yaml --speed
uv run python scripts/extra.py --config configs/extra.yaml
uv run python scripts/extra.py --config configs/extra.yaml --balance
uv run python scripts/more.py
uv run python scripts/planning/more_why.py
uv run python scripts/reader.py
uv run python scripts/planning/reader_why.py
uv run python scripts/planning/unsaid.py --count --learn --lenient
uv run python scripts/planning/cause.py
uv run python scripts/planning/writer_needed.py
uv run python scripts/planning/ladders.py
uv run python scripts/planning/neighbours.py
uv run python scripts/planning/ask_back.py
uv run python scripts/planning/same_words.py
uv run python scripts/silent.py
uv run python scripts/planning/silent_why.py
uv run python scripts/planning/evidence.py
uv run python scripts/knows.py
uv run python scripts/planning/knows_why.py
uv run python scripts/planning/first_page.py
uv run python scripts/judge.py
uv run python scripts/planning/judge_why.py
uv run mcr serve
```

QUEST's documents are not included, because their licence isn't stated. The download script fetches them from the source. ProSearch and LIMIT are also downloaded, not included. Both are CC BY 4.0.
