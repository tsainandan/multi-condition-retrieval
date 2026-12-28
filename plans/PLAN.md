# Construction 1 plan: baselines on QUEST

Status: approved 2026-12-23, finished 2026-12-24. The owner dropped the review of 50 items on 2026-12-26. The stop rule ended this approach; a revised plan is being drafted. Results are in [REPORT.md](../REPORT.md).
Background and decisions: [BRIEF.md](../BRIEF.md).

## 1. The question

On AND queries, how much do standard methods miss, and how much of that could splitting fix?

Published work already shows that modern models do poorly on QUEST (best recall@100 is 0.42 across all query types). So the most useful output is not one more low score. It is the comparison of **what we split** (query, documents, both), which we did not find in earlier work.

No LLM is used and no facts are written in this phase.

## 2. Terms

- **Embedding model:** turns text into a list of numbers (a vector), so that similar texts get similar vectors.
- **BM25:** classic keyword search. No neural network.
- **Reranker:** a slower, more careful model that re-scores a short list of candidates.
- **RRF** (reciprocal rank fusion): merges ranked lists. A document earns 1 / (60 + rank) from each list, and the points are added up.
- **Development set:** QUEST train + validation, 1,620 queries, 484 of them AND. (QUEST has 10 more AND queries, but lists no correct documents for them.)
- **Exact search:** compares the query with every vector, with no shortcuts.

## 3. Models

| Role | Model | Licence | Size | Why |
|---|---|---|---|---|
| Main embedding | `google/embeddinggemma-2` at `f9972ac22e69` | Apache 2.0 | 270M text parameters, 768 numbers per vector | Released Sept 2026, small, so three indexes fit the time budget. Must run in `bfloat16`; its model card warns that `float16` silently gives bad results |
| Cross-check embedding | `Qwen/Qwen3-Embedding-0.6B` at `97b0c614be4d` | Apache 2.0 | 596M, 1,024 numbers per vector | Different model family, used in several of the closest papers. Shows whether results depend on one model |
| Reranker | `Qwen/Qwen3-Reranker-0.6B` at `e61197ed4502` | Apache 2.0 | 596M | Same reranker as the closest decomposition study |

What fits in 12 GB, counting 2 bytes per parameter for the weights alone:

| Model size | Weights | Verdict |
|---|---|---|
| 0.3-1.6B | 0.6-3.1 GB | Fits easily |
| 4B (Qwen3-Embedding-4B, Qwen3-Reranker-4B, zerank-2) | 8 GB | Fits with small batches, but about 4x slower than 0.6B, so over budget |
| 8B (Qwen3-Embedding-8B) | 15 GB | Doesn't fit without compression |

Considered and not chosen: `Nemotron-3-Embed-1B` (reuse allowed, but larger), `voyage-4-nano` (Apache 2.0, a reasonable backup), `jina-reranker-v3` (non-commercial licence).

## 4. Exact baselines

Each document is indexed in three ways, always with its title added in front:
- **Whole:** one vector, cut off at 2,048 tokens. About 94% of documents fit completely.
- **Chunks:** 100 words, no overlap. About 1.6 million.
- **Sentences:** about 9.1 million by a rough count.

A document's score for a query or condition is its best-matching piece.

"Split query" uses the conditions already marked in QUEST. This shows splitting at its best, before any errors from an automatic splitter. Condition scores are combined in two ways, and both are reported: **average**, and **minimum** (a document is only as good as its worst condition).

| # | Baseline | Query | Documents |
|---|---|---|---|
| B1 | BM25 | whole | whole |
| B2 | Embedding | whole | whole |
| B3 | Embedding | whole | chunks |
| B4 | Embedding | whole | sentences |
| B5 | Embedding | split | whole |
| B6 | Embedding | split | chunks |
| B7 | Embedding | split | sentences |
| B8 | Hybrid: RRF of B1 and B3 | whole | whole + chunks |
| B9 | MixGR-style: RRF of B2, B4 and B7 (average) | both | whole + sentences |
| B10 | Reranker over the top 300 of B8 | whole | first 512 tokens |
| X2 | Cross-check of B2 with Qwen3-Embedding | whole | whole |

- **Wording control (B2c, B3c, B4c):** B2-B4 again, using QUEST's original wording of the whole query. The marked conditions use original category names, while the main queries are annotators' rewordings. Without this control, splitting could look good only because its wording is cleaner. The fair test of splitting is B5-B7 against B2c-B4c.
- B2-B7 form a grid from just three indexes. It separates the effect of splitting the query from that of splitting the documents.
- B9 is the published method with free sentences in place of LLM-written facts. It is the baseline Construction 2 most needs to beat.
- B10 can raise recall@100, because it moves documents up from ranks 101-300. It can't find anything outside the 300.
- B1-B4, B8 and X2 run on all 1,620 development queries. B9 covers AND queries only, because it uses B7. Split-query runs and the wording control cover the 484 AND queries. B10 runs on those 484 only.
- BM25 uses the `bm25s` library (MIT licence) with its default settings, which are not tuned.

## 5. Repo structure

```
BRIEF.md  PLAN.md  CLAUDE.md  EXPERIMENTS.md
pyproject.toml  uv.lock       exact library versions
configs/                      pilot.yaml, full.yaml (models, sizes, seed)
src/mcr/
  data.py                     load QUEST, merge duplicate titles, block the test set
  split.py                    chunks and sentences
  embed.py                    text to vectors, resumable
  search.py                   exact search, best piece per document
  bm25.py  fuse.py  rerank.py
  metrics.py                  recall, confidence intervals
scripts/
  download.py                 fetch QUEST and check file hashes
  run.py                      run one baseline from a config
  evaluate.py                 score saved runs
  diagnose.py                 recoverable misses, manual-review sample
  depth.py                    how deep each condition ranks correct documents
tests/
data/  indexes/  runs/        large files, not committed
results/                      small score files, committed
```

`data.py` refuses to load the test set unless a `--final` flag is passed. Nothing in this phase passes it.

## 6. Evaluation script

`scripts/evaluate.py` reads a saved run (the top 1,000 documents per query) and reports:

1. Recall at 20, 50, 100 and 1,000. Also MRecall@100: the share of queries where **every** correct document is in the top 100.
2. Results for all AND queries, for 2 and 3 conditions separately, and for the one-condition, OR and NOT types.
3. 95% confidence intervals, by resampling queries 10,000 times with a fixed seed. Two methods are compared on the same queries, which makes real differences easier to see.
4. The second score, using only matches rated as having complete evidence.

It follows the recall formula in QUEST's own `analyze_retriever.py`. One correct title in the training labels is missing from the documents; it counts as a miss, as in the official script.

`scripts/diagnose.py` measures recoverable misses for the stop rule. Take the correct documents that the strongest baseline leaves out of its top 100. A miss is recoverable if every condition, searched alone, finds the document in its top 1,000 using the same document split. We report whole, chunk and sentence results, and use the highest. It also draws the manual-review sample: 25 misses and 25 false positives, with a fixed seed.

### Tests, written before the code they check
- Recall, MRecall and RRF against small examples worked out by hand: a perfect result, a total miss, a tie, duplicate titles, and fewer results than requested.
- Confidence intervals: identical methods must give a difference of exactly 0.
- Search: 5 documents with made-up vectors, where the best piece, average and minimum are known. Searching in blocks must give the same answer as searching all at once.
- Splitting: no words lost, and no empty pieces.

## 7. Steps

1. **Set up** the project, download QUEST, check hashes (`documents.jsonl` is SHA-256 `1f96b620b165aa49...`, `train.jsonl` `45143cc66b378426...`, `val.jsonl` `7d23798af2d85460...`), write the metric tests and code.
2. **Pilot:** 20 AND queries from the training set, all their correct documents, and random others up to 500 in total. Run every baseline end to end. Pilot recall means nothing, because the collection is tiny; the goal is to catch bugs and **measure speed on this machine**.
3. **Check the time.** Replace the estimates below with measured ones. If the forecast is over 24 GPU-hours, apply the cuts in section 8.
4. **Full run, cheap parts first:** B1, B2, X2, then chunks, then sentences, then the reranker.
5. **Diagnose:** recoverable misses, then your review of the 50 items.
6. **Report** in EXPERIMENTS.md, then stop at the gate.

## 8. Estimated GPU time and disk use

**Updated 2026-12-23 with speeds measured on this laptop.** They replace the first estimate of 8-21 hours. The GPU was held to 30 W by a weak charger during these tests, so this is close to a worst case. The full run uses the original charger, which gives 75 W.

| Work | Amount | Measured speed at 30 W | Forecast at 30 W |
|---|---|---|---|
| Whole documents, main model | about 178M tokens | 15,000 tokens/s | 3.3 h |
| Chunks, main model | about 229M tokens | 19,100 tokens/s | 3.3 h |
| Sentences, main model | about 316M tokens | 20,400 tokens/s | 4.3 h |
| Whole documents, cross-check model | about 178M tokens | 7,600 tokens/s | 6.5 h |
| Reranking | 145,200 pairs | 18 pairs/s | 2.3 h |
| Search and BM25 | | | under 1 h |
| **Total** | | | **about 20 h** (limit 24) |

This is within budget even at 30 W, so nothing needs cutting. At 75 W, short tests ran about 1.7 times faster (whole documents 25,700 tokens/s, sentences 34,100), but the first long blocks ran only about 1.5 times faster (roughly 22,000-23,000 tokens/s), because the GPU slows down as it heats to about 86 °C. The full run took about 10.6 hours in the end. Embedding speeds came from random samples of 15-36 seconds each, and the reranking speed from the pilot, so expect some error. A test with made-up vectors showed that searching all 9.1 million sentences takes about 3 minutes and 6 GB of GPU memory.

If the full run heads past 24 hours, cut in this order: (1) the cross-check runs on a fixed random 25% of documents, for speed and agreement checks only; (2) the reranker drops from 300 to 200 candidates. The six-way grid B2-B7 is never cut.

| Disk use | Size |
|---|---|
| QUEST files | 1.3 GB |
| Index, whole documents (both models) | 1.2 GB |
| Index, chunks | 2.5 GB |
| Index, sentences | 14 GB |
| BM25 index, saved runs | about 2 GB |
| Models | about 5 GB |
| Python libraries | about 7 GB |
| **Total** | **about 33 GB** (900 GB free) |

The sentence index is nearly as big as the 15 GB of memory WSL has, and bigger than the GPU's 12 GB. It is therefore read from disk in blocks, and still compared exactly.

## 9. Proposed stop threshold

Measured on the 484 development AND queries. Stop or change the problem if **either** is true:

1. **Mostly solved:** any baseline reaches recall@100 of **0.85 or higher**.
2. **Splitting can't fix it:** recoverable misses add up to **less than 10 points** of recall.

Both use the measured value, with its confidence interval shown beside it. If an interval crosses the threshold, I'll say the result is unclear and you decide.

These thresholds are fixed before any run. A stop is a valid result and gets written up like any other.

## 10. Known risks

- **Labels are noisy.** Some "misses" are wrong labels, and some "false positives" are correct. This is why there is a second score and a manual review.
- **The models may have seen QUEST or its Wikipedia text in training.** We can't rule this out.
- **Picking the best of many baselines flatters the winner slightly.** The one-time test run in Construction 2 corrects for this.
- **Our split queries use perfect conditions.** Real splitting will do worse. Construction 2 must test an automatic splitter.
