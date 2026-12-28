# Finding documents that meet every condition: what helped and what didn't

*December 2026. Draft, not published.*

Ask a search engine for "novels set in Kenya, written by women, that aren't romances", and the good answers are often buried. The first results meet one or two of the conditions. A document that meets all of them may be far down the list.

We spent about 76 GPU-hours on one laptop trying to fix that. Most of our ideas failed. Two known methods, both trained on examples, worked well. This article covers both, because the failures may save you more time than the success.

## The test

[QUEST](https://arxiv.org/abs/2305.11694) is a public set of searches over 325,427 Wikipedia documents. Each search has one to three conditions, joined with *and*, *or* or *not*. Our main score is **recall@100**: the share of a search's correct documents that appear in the first 100 results.

We tried ideas on 1,620 development searches. QUEST's 1,727 test searches were only used for finished methods, three times in all, and never to choose anything.

## The result

| On QUEST's test searches | Recall@100 |
|---|---|
| Keyword search (BM25) | 23.2% |
| LateOn, as published | 46.1% |
| Best published score we found (December 2026) | 49.5% |
| LateOn, trained on QUEST | 56.0% |
| **The same, plus a reranker trained on QUEST** | **64.8%** (63.3 to 66.3) |

- **[LateOn](https://huggingface.co/lightonai/LateOn)** stores one vector, a list of numbers that stands for meaning, for every word piece. Most systems store one per document.
- **A reranker** is a second, slower model. It reads each of the best 300 documents next to the search and puts them in a better order. Ours started from [ettin-reranker-400m](https://huggingface.co/cross-encoder/ettin-reranker-400m-v1).

**This isn't an equal race.** Most published scores, including the [49.5%](https://arxiv.org/abs/2503.01753), come from search alone, without a second model that reads the results. That paper also doesn't say which of QUEST's searches it used; we assume the test searches. Our keyword search also scores 3.5 points higher than the QUEST paper's, so our setup may be worth a few points. Neither the models nor the way we combine them are new.

**How much comes from training?** On the 1,620 development searches we ran the same two models with and without our training:

| On development searches | Recall@100 |
|---|---|
| Both models as published | 50.6% |
| LateOn trained, reranker as published | 57.6% |
| Both trained | **60.6%** |

So training adds about 10 points, and most of that comes from LateOn. **If you have no example searches to train on, expect the first line, not the last.**

## What didn't work

All of these were measured on the 484 development searches that join conditions with *and*. The brackets show where the true difference probably lies (95% interval).

| Idea | Compared with | Change in recall@100, points |
|---|---|---|
| Search each condition separately, then average the scores | the whole search at once | -6.5 (-8.6 to -4.5) |
| Split documents into sentences | 100-word chunks | -0.6 (-3.0 to +1.7) |
| Let the reranker follow links to similar documents | the same reranker without links | -1.9 (-3.5 to -0.3) |
| Learn from the first results, then search again | the same reading without learning | -0.2 (-1.4 to +0.9) |
| Let the reranker also judge each condition alone | judging the whole search only | -1.3 (-2.2 to -0.5) |
| Merge a document's vectors into 32 | all its vectors, about 306 | -19.4 (-22.2 to -16.7) |
| Find more documents through shared points of meaning | the same search without them | +0.3 (-0.7 to +1.4) |
| Train the reranker on 5,000 more searches, each with one condition | the reranker without them | +0.2 (-1.3 to +1.6) |

**The surprise was the first line.** Checking conditions one by one sounds like the obvious fix. But one condition is a weak search by itself: it matches thousands of documents, and nothing puts those that also meet the other conditions first. The whole search carries that information.

Splitting long texts at all did help: chunks found 4.8 points more than whole documents.

## What helped

- **One vector per word piece instead of one per document:** +5.8 points on *and* searches. But it helped searches with a single condition even more, so it's a better search in general, not a cure for combining conditions.
- **Training on about 1,300 example searches:** +9.9 points over all test searches. Searches that share no condition with the training examples gain less, 6.8 points.
- **A trained reranker:** +8.8 points more. More than half of that doesn't need training: on development searches the published reranker gives 4.7 of the 7.6 points.
- **Letting the reranker read 1,000 documents instead of 300:** +2.5 points on development searches, for about 15 more seconds. The first 20 results don't get better.

## A much smaller index, for some searches

One vector per word piece takes 25 GB here. We also linked each document to a shared set of 65,536 points, each standing for a group of similar word vectors, and searched only the links. They would need about 0.15 GB. That size is calculated; we didn't build it.

For *and* searches, the links find about as much as the full vectors (-0.5 points, -2.6 to +1.7). Over all searches they lose 6.8 points. So they can't replace the full index, but they are good at quickly picking documents for it to check. Our search tool uses them that way.

## Does it work outside QUEST?

We ran the finished models once on two other datasets, next to the same models without our training.

| Recall@100 | [ProSearch](https://arxiv.org/abs/2610.41396), science papers | LIMIT+, invented people |
|---|---|---|
| Keyword search | 47.9% | **88.2%** |
| Published models | 71.6% | 79.1% |
| Our trained models | **74.3%** | 79.5% |

Training helps on science papers, but only by 2.7 points (2.2 to 3.3). On LIMIT+, where searches repeat the exact words of the documents, plain keyword search beats everything. **If your searches look like that, start with keywords.** We did not show that we beat the best published score on ProSearch.

## What this doesn't show

- **Nobody checked the labels by hand.** QUEST's correct answers come from Wikipedia's categories. Some "wrong" results are really right, and some correct documents never state every condition.
- **The final system was trained once.** Another run would give slightly different numbers.
- **The original idea is untested.** We wanted to split documents into short facts written by a language model. A rule we had set said to stop if the free ways of splitting left too little to gain, and they did.
- **Most documents are short.** Half have 208 words or fewer. Splitting may matter more for long ones.
- **You have to trust us on one point.** We wrote down what counts as success before each main test. But we didn't save dated versions along the way, so we can't prove it.

## How it was made

Claude, an AI model by Anthropic, proposed the plans, wrote the code and ran the experiments. It also wrote this text. The project's owner set the goal, brought several of the ideas and approved every step. The main scores were counted a second time by separate code.

## Try it

The [repository](README.md) has the code, every score and the [full log](EXPERIMENTS.md), including what went wrong. It also has a tool that searches a folder of your own files with several conditions in one sentence, on your own computer.
