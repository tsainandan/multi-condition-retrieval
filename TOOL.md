# The search tool

Search a collection of documents with several conditions in one sentence. It runs only on this computer and doesn't send your files or searches anywhere. [PLAN-7.md](plans/PLAN-7.md) and [PLAN-8.md](plans/PLAN-8.md) explain how it was planned and checked.

## Which models it uses

- **On a new computer:** the two published models, [LateOn](https://huggingface.co/lightonai/LateOn) and [ettin-reranker-400m](https://huggingface.co/cross-encoder/ettin-reranker-400m-v1). They are downloaded the first time (about 2.1 GB).
- **Where the experiments have run:** our versions trained on QUEST, if both are in `runs/full/models/`.

A collection only works with the models that made it.

## Use it in the browser

```bash
uv run mcr serve
```

Wait until it prints an address (about a minute), then open http://127.0.0.1:8765. Only this computer can open the page. Ctrl+C stops the tool.

Write all conditions in one sentence, for example *Films set in Japan about chess that are not documentaries*. The list appears quickly and then gets better twice, while the tool reads the best documents more carefully.

**Search deeper,** the button below the results, reads 1,000 documents instead of 300 and then shows the best 100 instead of 20. It takes about 15 seconds, and the list you have stays on the page until then. Use it when you want to find as many matches as possible. It doesn't make the first 20 results better.

**Marked words** are the closest match to each word of your search. They are a hint, not proof: read the text to check that every condition holds.

## Use it in the terminal

```bash
uv run mcr search "novels set in Kenya by women" --in quest
```

Leave out the words to do several searches without loading the models again. `--show 20` shows more results, and `--quick` stops after the first reread list. `--deep` reads 1,000 documents and shows 100 results.

```bash
uv run mcr list
```

## Search your own files

```bash
uv run mcr add ~/some/folder --name notes
```

- It reads text (`.txt`), Markdown (`.md`) and PDF files, also in folders inside that folder, and lists what it couldn't read. Your files are never changed.
- Run the same command again after files were added, changed or deleted. Only new and changed files are read again.
- Long files are cut into passages of about 300 words. **All conditions must be met by the same passage**, because each passage is judged on its own. A result says which page or line it starts at.
- Scanned PDFs without text can't be read.
- To remove a collection, delete its folder inside `collections/`. After many changes, doing that and adding the folder again also frees unused space.
- Only add files that you're allowed to use this way.

## The two big collections

They reuse vectors that the experiments have stored (25 GB and 16 GB in `indexes/`). Each needs to be made once:

```bash
uv run mcr import quest
```

```bash
uv run mcr import prosearch
```

If one stops halfway, run it again and it continues.

## How a search works

1. **Pick about 2,000 passages** by linked points of meaning and by keywords. A small collection skips this step.
2. **Compare the search with every word of those passages.** This gives the first list.
3. **Read the best 100, then 300, with a second model** (the reranker) that reads the search and a passage together. This gives the better lists. A deeper search goes on until it has read 1,000.

## What to expect

- **It is often wrong.** On QUEST's test searches with AND, the full search it is based on found 61% of the correct documents in the first 100. The tool did as well as that search on the development searches. Expect wrong results among the first 10.
- **With the published models, expect less.** On the development searches the published pair found 50.6% over all types, and the trained pair 60.6%.
- **On your own files, nobody has measured anything.**
- **If you look for exact words,** plain keyword search may do better.
- **NOT is its weak spot.** "Novels set in Kenya that are not written by men" put a novel by a man first.
- **Copies of the same text** appear as separate results.
- **It needs the graphics card,** and 3 to 4 GB of memory while it runs. Stop the tool before a long experiment.
