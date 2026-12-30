# Searching with several conditions

Searches such as "novels set in Kenya, written by women, that aren't romances" often return documents that meet only some of the conditions. This project tests what helps, on public data and one laptop.

**The short answer:** a word-level search model plus a reranker, both trained on example searches. Splitting the search into its conditions doesn't help. What is still missed is mostly documents that never say one of the conditions: our best search finds 94.2% of the correct documents that say all of them, and 31.5% of those that leave out two or more (development searches with *and*).

| On the 1,727 test searches of [QUEST](https://arxiv.org/abs/2305.11694) | Correct documents found in the first 100 results |
|---|---|
| Keyword search (BM25) | 23.2% |
| LateOn, as published | 46.1% |
| Best published score we found (December 2026) | [49.5%](https://arxiv.org/abs/2503.01753) |
| LateOn, trained on QUEST | 56.0% |
| **The same, plus a trained reranker** | **64.8%** (63.3 to 66.3) |

Read the table with care: most published scores come from search alone, without a second model that rereads the results. The 49.5% paper doesn't say which of QUEST's searches it used, and our setup may be worth a few points. [ARTICLE.md](ARTICLE.md) explains this, what failed, and the other limits in about ten minutes.

## Search your own files

The tool searches a folder of text, Markdown and PDF files with several conditions in one sentence. Everything stays on your computer, apart from the first download of the two models.

You need Linux, or WSL on Windows, an NVIDIA graphics card with about 4 GB free, and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run mcr add ~/some/folder --name notes
uv run mcr serve
```

Then open http://127.0.0.1:8765. [TOOL.md](TOOL.md) has the details.

Installing takes about 6 GB of disk, and the first `add` downloads about 2.1 GB of models.

- **It uses the published models, not ours.** QUEST doesn't state a licence for its data, so we haven't released the models trained on it. On our development searches, the published pair found 50.6% of the correct documents and the trained pair 60.6%.
- **Nobody has measured how good it is on private files.** The scores above are for QUEST.

## Repeat the experiments

```bash
uv sync
uv run pytest                                              # fast tests, about 30 seconds
uv run python scripts/download.py                          # QUEST, about 0.4 GB
uv run python scripts/run.py --config configs/pilot.yaml   # a small run from start to end, about 3 minutes
```

The full set took about 106 GPU-hours on an RTX 5070 Laptop (12 GB) and about 250 GB of disk. [REPORT.md](REPORT.md) lists every command in order. Long runs can be stopped and continued. The test set only opens with `--final`.

## What is where

| File | What it holds |
|---|---|
| [ARTICLE.md](ARTICLE.md) | The findings in short |
| [REPORT.md](REPORT.md) | The full report, with every table and limit |
| [EXPERIMENTS.md](EXPERIMENTS.md) | The log of every run, including failures and mistakes |
| [BRIEF.md](BRIEF.md) and [plans/](plans/) | The question, and the rules set for each test |
| `src/mcr/` | Search, scoring and the tool |
| `scripts/`, `configs/` | One script and its settings for each test |
| `results/` | All scores |

## Licence and credits

The code and texts are under the [Apache 2.0 licence](LICENSE). No documents and no trained models are included.

- **Data:** [QUEST](https://github.com/google-research/language/tree/master/language/quest) (no licence stated for its data; its texts come from Wikipedia, CC BY-SA 4.0), [ProSearch](https://arxiv.org/abs/2610.41396) (CC BY 4.0) and [LIMIT](https://github.com/google-deepmind/limit) (CC BY 4.0). The scripts download them from their makers.
- **Models:** [LateOn and DenseOn](https://huggingface.co/lightonai/LateOn), [ettin-reranker](https://huggingface.co/cross-encoder/ettin-reranker-400m-v1), [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) and [Qwen3](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B).
- **How it was made:** Claude, an AI model by Anthropic, proposed the plans, wrote the code and the texts, and ran the experiments. [tsainandan](https://github.com/tsainandan) set the goal and approved every step.
