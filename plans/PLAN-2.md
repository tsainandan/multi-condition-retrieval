# Revised plan: search documents the way attention reads them

Status: **stage 1 was approved and finished on 2026-12-24. None of its three ideas gave a real improvement** (section 9). **Test D, from stage 2, passed the same day** (section 11). **A changed test E passed too** (section 13) and gives the best result so far, but the overall target isn't met. **One run on the test set confirmed the gain** (section 15). Stage 3 still needs approval. The work continues in [PLAN-3.md](PLAN-3.md).
Results so far: [REPORT.md](../REPORT.md). Rules and metrics: [BRIEF.md](../BRIEF.md).

## 1. The idea

Store each document as a small graph: its pieces, with links between them. Let every part of the query look at all the pieces, weigh them, and combine the evidence. This copies how attention works inside an LLM.

| Attention in an LLM | The same step in our search |
|---|---|
| Query: what a word is looking for | One part of the search: a condition, or a single word |
| Key: what each other word offers | The stored vector of each document piece |
| Weights: how much to look at each one | How well the part matches each piece, scaled to add up to 1 |
| Layers: words pass information to each other | Links: pieces share evidence with their neighbours and their document |

**Where the comparison breaks down:** an LLM learns its weights from huge amounts of data. Ours would come from plain similarity scores. Without training, attention is only a smarter average, so expect modest gains.

**What we've already tested:** baseline B7 let each condition pick its single best sentence in a document. That is the simplest form of this idea, and it found 25% against 26% for the whole query. The new parts are softer weights, links, and matching word by word.

## 2. New question

> For AND queries, does letting each query part look across linked pieces of a document find more full matches than one vector per piece? Do the links add anything themselves?

## 3. What is already published

| Work | What it shows | What it means for us |
|---|---|---|
| [QUEST reproduction](https://arxiv.org/abs/2605.03824), SIGIR 2026 | ColBERT-style search keeps one vector per word piece. On QUEST's test set it found 0.294 in the top 100; a one-vector model of similar size (E5-base) found 0.318. It did better in the top 5 (0.100 against 0.079) | Word-level matching orders results well, but may not find more |
| Same paper, LIMIT dataset | The same ColBERT-style model found 0.930. Every one-vector model stayed below 0.15 | It helps a lot when matching depends on exact details, not general topic |
| [Graph-based adaptive reranking](https://arxiv.org/abs/2208.08942), 2022 | Links each document to similar ones, and pulls in the neighbours of good results while reranking. Improved recall | Can find documents the first search missed. We found no test on QUEST |
| [EviProp](https://arxiv.org/abs/2606.08979), 2026 | Spreads relevance over links between chunks and pages. Improved page search in long illustrated documents | Close to "links inside a document", on a different task |
| [ColBERT-Att](https://arxiv.org/abs/2603.25248), 2026 | Adds attention weights to ColBERT and reports better recall | Attention weighting is not new by itself |

We found no test of linked pieces on searches with several conditions. This was one session of searching, and some papers were read only as abstracts.

## 4. Do we need a database?

**Not for the experiments.** Every search so far compares the query with every stored vector, with no shortcuts. A database can match that result but not improve it. The storage isn't what loses documents; the vectors and the scoring are.

| Option | Good for | Why not now |
|---|---|---|
| [Qdrant](https://github.com/qdrant/qdrant) (Apache 2.0) | Fast search in a finished tool. Stores many vectors per document | Its built-in scoring for that keeps only the best match for each query part. Softer weights and links would need our own code anyway |
| [LanceDB](https://github.com/lancedb/lancedb) (Apache 2.0) | Runs inside Python, no server | Same reason |
| Graph database: Kuzu, LadybugDB | Following long chains of links | Kuzu was abandoned in 2025; LadybugDB is a young copy of it. Our links are one step long, so a simple list of pairs is enough |

**Proposal:** if a method wins, put it into Qdrant in stage 3. That gives a usable local search tool.

## 5. Stages

### Stage 1: attention and links over the vectors we already have

No new embedding, so this is cheap: about 1-4 GPU-hours, nearly all of it for test C.

- **A. Softer attention.** Each query part scores all sentences in a document and takes a weighted average, not just the best one. The parts are the whole query plus each condition.
- **B. Links inside a document.** Before scoring, each sentence shares evidence with the sentences beside it and with its whole document.
- **C. Links between documents.** Link each document to its 16 most similar ones. While reranking, swap in neighbours of the best results. Still 300 documents per query, so the cost equals B10.

C is the only one aimed at documents the first search never found. Today 39% of correct documents are outside the top 1,000 of our best combined search.

### Stage 2: match word by word

Only if you approve it after stage 1.

- **D. One vector against many.** Compare [LateOn](https://huggingface.co/lightonai/LateOn) (one vector per word piece) with [DenseOn](https://huggingface.co/lightonai/DenseOn) (one vector per text). They share the same size (149M) and training, so the difference shows what attention-style matching adds.
- **E.** Use LateOn to reorder the top 1,000 results, and compare with B10.
- Expected: 3-6 GPU-hours and about 30 GB of disk. A small pilot measures both first.

### Stage 3: a local tool

Only if something wins: store the winner in Qdrant, check that it gives the same results, and measure speed.

## 6. Keeping it honest

- **Same data and score:** the 484 development AND queries and recall@100. The test set stays untouched.
- **Settings:** A and B have a few settings to choose. Each is picked on four fifths of the queries and scored on the remaining fifth, in rotation, so no query is scored with settings chosen on it.
- **Do the links matter?** Repeat B and C with random links. If random links do as well, the graph adds nothing.
- **No leaked answers:** QUEST's correct answers come from Wikipedia categories. Links are built from document text only, never from categories or Wikidata.
- **Smallest run first:** the 20-query pilot, then the full collection.

## 7. When to stop

Fixed now, before any run:

| Decision | Rule |
|---|---|
| Is a method worth keeping? | It beats its matching baseline by at least **3 points** of recall@100, and the 95% interval is above zero |
| Matching baselines | A and B against B4c (whole query, sentences, same wording). C and E against B10. LateOn against DenseOn |
| Go from stage 1 to stage 2 | You decide, with the results in front of you. If A, B and C all fail, I'll recommend D only as a final check |
| Overall target, unchanged | 10 points above B10, so about **47%** |
| Time | Stay within the original 24 GPU-hours. About 10.6 were used before stage 1, about 12 after it, about 15 after test D, about 16 after test E and about 18 after the test-set run. The owner later raised the limit to 45 |

## 8. What I expect

These are guesses, written down so we can check them later:

- A and B: small gains or none.
- C: the best chance of finding new documents, because answers to one query tend to resemble each other.
- D and E: better order near the top, with little change at 100.
- Reaching 47% is unlikely from any single step.

## 9. Stage 1 results

Full details are in [EXPERIMENTS.md](../EXPERIMENTS.md), section 5.

| Test | Recall@100 | Matching baseline | Difference in points | Verdict |
|---|---|---|---|---|
| A. Softer attention | 28.5% | 26.3% | +2.3 (0.8 to 3.8) | Fails the 3-point rule |
| B. Links inside a document | 30.9% | 26.3% | +4.7 (2.9 to 6.6) | Passes, but merging old result lists does as well (30.7%) |
| C. Links between documents | 35.0% | 36.9% | -1.9 (-3.5 to -0.3) | Fails: worse than no links |

How the guesses in section 8 turned out:

- **A and B, small gains or none:** about right.
- **C, the best chance:** wrong. It rested on answers to one query resembling each other, but only 15% of correct documents are linked from another correct one.

**Proposal for stage 2** (the owner approved test D only): run test D as a final check. It is the only remaining test of this idea where the word-level matching was learned, not hand-set. Published results make a gain at 100 unlikely, so if it fails, stop and write up. Test E only makes sense if D looks promising.

## 10. Test D: fixed before any result

- **Question:** does one vector per word piece find more correct documents than one vector per text, when both models were trained the same way?
- **Models:** LateOn (62911e1) and DenseOn (cb9947e). Both have 149M parameters and an Apache 2.0 licence. LateOn scores a document by finding the best-matching word piece for each query word piece and adding up those scores.
- **Main test:** both read the first 512 tokens of the title and text, which covers 62% of documents completely. Whole query, QUEST's normal wording, exact search over all 325,427 documents.
- **Verdict:** LateOn wins if it beats DenseOn by 3 points of recall@100 or more and the 95% interval is above zero.
- **Side check:** the same at 300 tokens, LateOn's own default, in case 512 puts it at a disadvantage. It can't change the verdict, only show whether the length matters.
- **Also reported:** recall@20 and recall@50, where published work suggests this kind of model does better, and the distance to B10.
- **No tuning.**

## 11. Test D result

Full details are in [EXPERIMENTS.md](../EXPERIMENTS.md), section 6.

| Comparison | Recall@100 | Difference in points | Verdict |
|---|---|---|---|
| LateOn against DenseOn, 512 tokens (main test) | 38.7% against 32.9% | +5.8 (3.4 to 8.2) | **Passes** |
| The same at 300 tokens (side check) | 37.9% against 31.6% | +6.3 (4.0 to 8.6) | Agrees |
| LateOn against B10 | 38.7% against 36.9% | +1.8 (-0.7 to 4.3) | Not a proven difference |

- **My guess in section 8 was wrong.** I expected little change at 100, based on published results for older models.
- **It's a better search in general.** Queries with one condition gained more (13.0 points) than AND queries (5.8). It doesn't fix the problem of combining conditions.
- **The target of 47% is still 8 points away.**

**Proposal (approved by the owner on 2026-12-24): change test E, then decide whether to stop.**

- **Test E as written no longer makes sense.** It would use LateOn to reorder the top 1,000 of an earlier, weaker search. LateOn already ranks every document by itself.
- **Turn it around:** give LateOn's top 300 to the reranker that B10 uses. That list holds 53.2% of the correct documents, against 42.4% for the list B10 starts from.
- **Rule, same as before:** it must beat B10 by 3 points or more with the 95% interval above zero. It should also beat LateOn alone, or the reranker adds nothing.
- **What to expect:** B10 kept 87% of the correct documents in its list. If that held here, the result would be about 46%. That is an optimistic guess, because the extra documents are probably harder to rank.
- **Cost:** about 1 GPU-hour, with no new embedding.

## 12. Changed test E: fixed before any result

- **Question:** does a better first search still help once the results are reranked?
- **Method:** for each AND query, take LateOn's top 300 (run D-words, 512 tokens) and let B10's reranker score each document again. The reranker, its instruction and its 512-token limit are the same as in B10. Only the list it starts from changes.
- **Verdict:** it passes if it beats B10 by 3 points of recall@100 or more and the 95% interval is above zero.
- **Is the reranker worth its time?** Only if the result also beats LateOn alone, with the interval above zero.
- **Overall target, unchanged:** 10 points above B10, so 46.9%.
- **Also reported:** recall@20 and recall@50, and the share of the correct documents in the 300 that reach the top 100 (87% for B10).
- **Saved scores are reused.** The same reranker has already scored 30% of these pairs in B10 and test C.
- **No tuning.** No other list lengths or combinations will be tried on these queries as part of this test.
- **If it fails:** I'll recommend stopping and writing up.

## 13. Test E result

Full details are in [EXPERIMENTS.md](../EXPERIMENTS.md), section 7.

| Comparison | Recall@100 | Difference in points | Verdict |
|---|---|---|---|
| LateOn reranked, against B10 | 43.2% against 36.9% | +6.4 (4.0 to 8.7) | **Passes** |
| LateOn reranked, against LateOn alone | 43.2% against 38.7% | +4.6 (2.6 to 6.5) | The reranker is worth its time |
| Overall target | 43.2% against 46.9% | -3.6 | **Not met** |

**Proposal (approved by the owner on 2026-12-24): one final check on the test set, then stop experimenting.**

- **Why:** every result so far comes from the same 484 queries. The test set has 507 AND queries that no method has seen. The brief allows one run there per finished method.
- **What:** run B10, LateOn alone and LateOn reranked, unchanged, once. No choices would be made from the scores.
- **Rule:** the gain is confirmed if LateOn reranked beats B10 with the 95% interval above zero.
- **Cost:** about 2 GPU-hours. All document vectors are already stored.
- **After that:** finish the write-up. Stage 3, the local search tool in Qdrant, would then rest on confirmed numbers, if the owner wants it.

## 14. Test-set run: fixed before the test queries were downloaded

- **Question:** does the gain of LateOn reranked over B10 hold on queries that no method has seen?
- **Methods:** B10, LateOn alone (D-words) and LateOn reranked (E-reranked). Models, settings, stored vectors and code are the same as in sections 11 and 13. B10 needs keyword search, chunk search and their combination, so those are run as its parts. Nothing else is run.
- **Queries that decide:** the AND queries, leaving out any that QUEST lists without a correct document.
- **Verdict:** the gain is confirmed if LateOn reranked beats B10 in recall@100 with the 95% interval above zero.
- **Also reported:** LateOn reranked against LateOn alone, LateOn alone against B10, results for 2 and 3 conditions, recall@20 and recall@50, and the distance to the target of 10 points above B10.
- **For context only:** LateOn alone on every query type, because published results average over all test queries. This doesn't decide anything.
- **Once only.** Nothing is changed after seeing the scores. If the laptop stops, the run continues from its saved parts.

## 15. Test-set result

**The gain is confirmed.** On the 507 AND queries of the test set, recall@100:

| Method | All | 2 conditions | 3 conditions |
|---|---|---|---|
| B10 | 0.374 (0.342-0.405) | 0.372 | 0.375 |
| LateOn alone | 0.397 (0.364-0.429) | 0.411 | 0.380 |
| **LateOn, reranked** | **0.426 (0.394-0.459)** | 0.441 | 0.410 |

- LateOn reranked beats B10 by 5.3 points (3.0 to 7.7) and LateOn alone by 3.0 (1.0 to 4.9).
- With three conditions alone, the gain over B10 is 3.4 points (-0.1 to 7.0), so it isn't certain there.
- The target of 10 points above B10 isn't met. It would be 47.4%, so this is 4.7 points short.
- LateOn alone scores 0.461 (0.445-0.476) over all 1,727 test queries. The best published result we found is 0.476, from a model trained on QUEST.
- Details and checks are in [EXPERIMENTS.md](../EXPERIMENTS.md), section 8.
