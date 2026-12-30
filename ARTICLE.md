# Searching with several conditions: what helps, what doesn't, and why

*By [tsainandan](https://github.com/tsainandan), written with Claude. December 2026.*

## The goal

Ask a search engine for "novels set in Kenya, written by women, that aren't romances", and the good answers are often buried. The first results meet one or two of the conditions. We wanted to find the documents that meet **all** of them, with openly licensed models on one laptop.

We measured this on [QUEST](https://arxiv.org/abs/2305.11694), a public set of searches over 325,427 Wikipedia documents. The score is **recall@100**: the share of a search's correct documents that appear in the first 100 results. Brackets show how much a score could change with other searches of the same kind (95% interval).

| On QUEST's 1,727 test searches | Found in the first 100 | Found in the first 20 |
|---|---|---|
| Keyword search (BM25) | 23.2% | 12.4% |
| LateOn, as published | 46.1% | 26.4% |
| Best published score we found (December 2026) | 49.5% | 26.6% |
| LateOn, trained on QUEST | 56.0% | 34.1% |
| **The same, plus a reranker trained on QUEST** | **64.8%** (63.3 to 66.3) | **44.9%** |

**What we learned, in short:**

- **Two known methods, both trained on example searches, worked well.** Together they are our best search, the last line of the table. The next section says what each step brings.
- **Combining conditions isn't the main problem. Missing words are.** A page about a 1994 film set in Paris may never say "20th century" or "France". In searches with *and*, about 86% of the correct documents leave out at least one condition like that, and search often misses them. When a document says every condition in the part that search reads, it is almost always found.
- **Language models know much of what is missing, but only when asked.** Letting one read the first results of a search helps a little. Letting it write facts in advance doesn't.
- **Most of our other ideas failed.** The list below may save you time.

**This isn't an equal race.** Most published scores, including the [49.5%](https://arxiv.org/abs/2503.01753), come from search alone, without a second model that rereads the results. That paper also doesn't say which of QUEST's searches it used. And our keyword search scores 3.5 points higher than the QUEST paper's, so our setup may be worth a few points. The models and the way we combine them aren't new.

## What you can do

These steps build on each other. The gains are for QUEST's 1,620 development searches, which we used for trying things out.

| Step | Gain in recall@100, points | Price |
|---|---|---|
| **1. Store one vector per word piece,** not one per document | +7.8 (+6.7 to +8.8) | about 50 times more storage: 25 GB instead of 0.5 |
| **2. Let a reranker reread** the first 300 results | +5.1 (+4.5 to +5.7) | about 5 seconds per search |
| **3. Train both** on your own example searches | +9.9 (+8.9 to +11.0) | about 900 searches with known answers |
| **4. Let the reranker read 1,000 results** instead of 300 | +2.5 (+1.9 to +3.0) | about 15 more seconds; the first 20 results don't get better |

- **A vector,** also called an embedding, is a list of numbers that stands for meaning. Most search systems store one per document. We used [LateOn](https://huggingface.co/lightonai/LateOn), which stores one for every word piece.
- **A reranker** is a second, slower model. It reads each result next to the search and puts them in a better order. Ours started from [ettin-reranker-400m](https://huggingface.co/cross-encoder/ettin-reranker-400m-v1).
- **If you have no example searches,** expect only the first two steps. They reach 50.6% on the development searches, and training brings that to 60.6%. New topics gain less: on the test searches, LateOn gained 9.9 points from training, but only 6.8 on searches that share no condition with the training examples.

Some more advice:

- **If you can wait, let a language model read the first 100 results.** On *and* searches, the first 20 then held 4.2 points more of the correct documents (1.5 to 7.3), for about 20 seconds more per search.
- **If searches repeat the exact words of your documents, start with keywords.** On a dataset like that, plain keyword search beat everything else we tried.
- **Don't split the search into its conditions.** Searching for each one separately lost 6.5 points on *and* searches.
- **If you must keep one vector per document, split long texts.** On *and* searches, chunks of 100 words found 4.8 points more than whole documents.

## Why it is still hard

### One vector blurs the facts

One vector for a whole document has to stand for everything in it, so each single fact gets weaker. This is often called dilution, and it is real: storing many vectors helps, and squeezing them together hurts. When we merged a document's vectors, about 306 on average, into 32, *and* searches lost 19.4 points (16.7 to 22.2).

But it isn't the whole story. Many vectors helped searches with one condition even more (+13.0 points) than searches with *and* (+5.8). And no way of storing a text brings back what it never says.

### Documents leave things unsaid

We took the correct documents of the 484 development searches that join conditions with *and*. A program checked whether each text contains the key words of every condition.

| Correct documents, searches with *and* | Share of all correct documents | How many of these our best search found in the first 100 |
|---|---|---|
| Say every condition | 9.8% | **94.2%** |
| Say every condition, but partly beyond the point where the models stop reading (512 word pieces) | 4.6% | 63.5% |
| Leave one condition unsaid | 39.8% | 62.8% |
| Leave two or three unsaid | 45.8% | **31.5%** |

The last two groups hold 86% of the correct documents, and 95% of those that our search misses. Unsaid doesn't mean wrong. A page about a tree from Kenya may never say "East Africa", and a person fills that in without noticing.

**Is that the cause, or are those documents just harder?** We changed the texts of correct documents and searched again, with the trained LateOn alone:

| Change to a correct document, searches with *and* | Found before | Found after |
|---|---|---|
| It says everything: delete the key words of the search | 88.4% | **15.2%** |
| The same documents: delete as many other words | 88.4% | 88.4% |
| It leaves one condition unsaid: write that condition into it | 57.2% | **92.9%** |
| The same documents: write in a condition from another search | 57.2% | 50.4% |

So it is the cause. With every missing condition written into every correct document, this search would find 95.9% instead of 48.4%. **That is not a method,** because it needs to know the correct answers. It shows how much is lost.

**Aren't embeddings supposed to solve this?** Partly. They place similar meanings close together, and our search already uses them. But "Paris" being close to "France" doesn't tell a search that a film is set there, and the wrong documents at the top are often just as close.

**We tried four ways to fill the gap,** on real searches with *and*. Only the last one helped.

1. **Add general facts to every document.** We added the decade and century of each year, and the region and continent of each country. Searches found 3.5 points less (0.5 to 6.8 less). Two likely reasons: wrong documents gain the same words, and every addition dilutes the rest.
2. **Train a small model to guess.** It gave each document 16 extra vectors, and practised on deleted words: a search for the word had to find the document anyway. There it won back 32.5% of what deleting had cost. On 262 real searches with *and*, kept aside for such checks, it gained nothing (-0.4 points, -0.9 to 0.0). It had learned what a document is about, not which facts are missing.
3. **Let a language model write facts in advance.** Qwen3.5-4B, a free model, wrote up to 15 facts about each document before any search. On 100 searches, that changed recall@100 by -4.0 points (-8.9 to +1.0), estimated from a sample of the documents. Only 7% of the unsaid conditions had been written down. A document belongs to hundreds of groups, and nothing says which one somebody will search for.
4. **Ask a language model during the search.** The same model read the first 100 results of our best search, and we averaged its order with ours. On 150 searches, that brought the 4.2 points mentioned above. By our own rule it still failed, because we had asked for 5. In 85 of the 150 searches no new order could have helped: none of the 100 was correct, or all the correct ones were at the top already.

**The knowledge is there, though.** We asked a larger free model, Gemma 4 12B, about single documents and conditions. It put a correct document that leaves something unsaid above a wrong one in 90.0% of the pairs, and our best search in 86.5% (+3.5 points, 0.7 to 6.3). With only the title it managed 62.2%, so it mostly reads rather than remembers. What is missing can often be worked out, but hardly before anyone asks.

### Search doesn't really understand "not"

Searches with *not* are the weakest kind. On the test searches, our best search finds 78.5% of the correct documents for one condition, 72.2% with *or*, 60.9% with *and*, and 52.7% with *not*.

- **The trained LateOn treats the unwanted part almost as if it weren't there.** Leaving that part out of the search finds slightly more (+1.4 points, 0.2 to 2.5).
- **Subtracting the match with the unwanted part hardly helps** (+1.7 points, 0.3 to 3.1). It is usually close to the wanted part, such as a neighbouring region, so the correct documents match it too.
- **A language model may do better.** In a small check on 45 searches, it was better than our search at ranking documents that say the unwanted part below the correct ones. But the first 20 results didn't surely improve (+1.5 points, -3.0 to 4.7, on 60 searches).

## What didn't work

All measured on the 484 development searches with *and*:

| Idea | Compared with | Change in recall@100, points |
|---|---|---|
| Search each condition separately, then average the scores | the whole search at once | -6.5 (-8.6 to -4.5) |
| Split documents into sentences | 100-word chunks | -0.6 (-3.0 to +1.7) |
| Let the reranker follow links to similar documents | the same reranker without links | -1.9 (-3.5 to -0.3) |
| Learn from the first results, then search again | the same reading without learning | -0.2 (-1.4 to +0.9) |
| Let the reranker also judge each condition alone | judging the whole search only | -1.3 (-2.2 to -0.5) |
| Find more documents through shared points of meaning | the same search without them | +0.3 (-0.7 to +1.4) |
| Train the reranker on 5,000 more searches, each with one condition | the reranker without them | +0.2 (-1.3 to +1.6) |
| Train LateOn on the same 5,000 searches first | LateOn trained without them | -0.1 (-2.1 to +1.8) |
| Let a small trained network read every document's vectors | adding up word matches | +2.0 (+0.3 to +3.7) |

**The surprise was the first line.** Checking conditions one by one sounds like the obvious fix. But one condition alone matches thousands of documents. And a document that never says it does badly on exactly that part.

**Two of these are only half failures:**

- **The small network** missed our goal of 5 points. But over all development searches the network gained 4.7, and 2.4 with the reranker on top, mostly on *or* and *not*. It finds just as much if we leave the unwanted part out, so it didn't learn what *not* means either.
- **The shared points** find nothing new, but they save space. Links from each document to 65,536 shared points would need about 0.15 GB instead of 25 (calculated, not built). For *and* searches, the links alone find about as much (-0.5 points, -2.6 to +1.7). Over all searches they lose 6.8 points.

## Does it work outside QUEST?

We ran the finished models once on two other datasets, next to the same models without our training.

| Recall@100 | [ProSearch](https://arxiv.org/abs/2610.41396), science papers | LIMIT+, invented people |
|---|---|---|
| Keyword search | 47.9% | **88.2%** |
| Published models | 71.6% | 79.1% |
| Our trained models | **74.3%** | 79.5% |

Training on QUEST helps on science papers, but only by 2.7 points (2.2 to 3.3). We did not show that we beat the best published score there. In LIMIT+, searches repeat the words of the documents, and keyword search wins.

## How we tested

- **We chose recall@100 before the first experiment,** because other work on QUEST reports it. Few people read 100 results, so the main table also shows the first 20.
- **We tried ideas on 1,620 development searches.** The 1,727 test searches were only used for finished methods, three times in all, and never to choose anything.
- **The brackets don't cover everything.** They leave out wrong labels and the luck of training: we trained the final system only once.
- **We wrote down what counts as success before each main test.** But we didn't save dated versions along the way, so you have to trust us on that.

## How this fits with earlier work

We searched for related papers in a few sessions, not exhaustively, and read some of them only as abstracts.

- **That search fails on facts a document only implies is known.** [ImpliRet](https://arxiv.org/abs/2506.14407) built a test for exactly that, with made-up documents. [QUEST's authors](https://arxiv.org/abs/2305.11694) let people judge the evidence in some correct documents, and about 30% were rated only partial. We found nobody who counted how much this costs on QUEST, or tested the cause by changing the documents.
- **Adding words to documents before searching is an old idea:** [Doc2query](https://arxiv.org/abs/1904.08375) and [SPLADE](https://arxiv.org/abs/2107.05720) do it in different ways. So is [sorting results with a language model](https://arxiv.org/abs/2310.09497). [RVR](https://arxiv.org/abs/2602.18425) lets one check results on QUEST and then searches again, over a different collection.
- **That "close" isn't "true"** was shown in December 2026 by [RELEVER](https://arxiv.org/abs/2612.19826): search often ranks paragraphs that mention the right things but never state the fact. Models with many vectors per text did best there too.
- **Others trained search models on *and*, *or* and *not*,** also on QUEST: [LogiCoL](https://arxiv.org/abs/2505.19588) and [SetBERT](https://arxiv.org/abs/2406.17282). [ExcluIR](https://arxiv.org/abs/2404.17288) found that existing models struggle with *not*.
- **Our small network has relatives:** [FLINT](https://arxiv.org/abs/2610.27273) and [ColBERT-Att](https://arxiv.org/abs/2603.25248) also read stored word vectors with attention, in other ways.

## What this doesn't show

- **Nobody checked the labels by hand.** QUEST's correct answers come from Wikipedia's categories. Some "wrong" results are really right, and [others](https://arxiv.org/abs/2511.06125) corrected part of QUEST's answers after checking them by hand.
- **We only studied the cause on QUEST.** Wikipedia's categories are often bigger groups that a text has no reason to mention. Other searches may name things the way documents do.
- **"Says a condition" is a simple word check.** Some documents counted as unsaid do say it in other words. With a check that knows more word endings, 84% of the documents leave a condition unsaid instead of 86%.
- **Writing in the missing conditions flatters the search.** We only wrote into correct documents. In real life, wrong ones would gain words too.
- **We only tested fairly small models,** and the language models only on small samples, with one wording each. A much bigger model may know more of the missing facts. The language models have also read Wikipedia, so part of what they know could be memory.
- **The original idea is untested.** We wanted to split documents into short facts written by a language model. A rule we had set said to stop if the free ways of splitting left too little to gain, and they did.
- **Most documents are short.** Half have 208 words or fewer. Splitting may matter more for long ones.

## How it was made

Claude, an AI model by Anthropic, proposed the plans, wrote the code and ran the experiments, which took about 106 GPU-hours on the laptop. It also wrote this text. tsainandan set the goal, brought several of the ideas and approved every step. The main scores were counted a second time by separate code.

## Try it

The [repository](README.md) has the code, every score and the [full log](EXPERIMENTS.md), including what went wrong. It also has a tool that searches a folder of your own files with several conditions in one sentence, on your own computer.
