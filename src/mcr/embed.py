"""Build an index of vectors on disk, block by block, so a stopped run can continue."""

import json
from pathlib import Path

import numpy as np


def build_index(folder, encoder, pieces_of, n_docs, docs_per_block, settings, docs_at_once=1000):
    """Embed the pieces of every document. Finished blocks are kept and never repeated.

    The encoder returns one vector per text, or a list with several vectors for each text.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    _check_settings(folder / "settings.json", settings | {"n_docs": n_docs, "docs_per_block": docs_per_block})
    if (folder / "vectors.npy").exists():
        return
    blocks = []
    for start in range(0, n_docs, docs_per_block):
        block = folder / f"block_{start:08d}.npz"
        blocks.append(block)
        if block.exists():
            continue
        end = min(start + docs_per_block, n_docs)
        vectors, docs = [], []
        for first in range(start, end, docs_at_once):  # small groups keep memory use low
            group = range(first, min(first + docs_at_once, end))
            pieces = [pieces_of(doc) for doc in group]
            found = encoder([text for p in pieces for text in p])
            doc_of_text = np.repeat(group, [len(p) for p in pieces])
            if isinstance(found, list):
                doc_of_text = np.repeat(doc_of_text, [len(v) for v in found])
                found = np.concatenate(found)
            vectors.append(found.astype(np.float16))
            docs.append(doc_of_text)
            if not np.isfinite(vectors[-1]).all():
                raise ValueError("the model produced vectors that are not finite")
        _save(block, np.savez, vectors=np.concatenate(vectors), docs=np.concatenate(docs))
    _join(folder, blocks)


def redo_broken(texts, encode, careful):
    """Encode texts, and use the careful encoder for any whose vectors are not finite numbers."""
    found = encode(texts)
    broken = [i for i, vectors in enumerate(found) if not np.isfinite(vectors).all()]
    if broken:
        for i, vectors in zip(broken, careful([texts[i] for i in broken])):
            found[i] = vectors
    return found


def tokenize(tokenizer, texts, max_tokens, texts_at_once=10_000):
    """Token numbers of each text. Small groups and small numbers keep memory use low."""
    tokens = []
    for start in range(0, len(texts), texts_at_once):
        group = tokenizer(texts[start : start + texts_at_once], truncation=True, max_length=max_tokens)
        tokens += [np.array(t, dtype=np.int32) for t in group["input_ids"]]
    return tokens


def batches_by_budget(lengths, budget):
    """Group text numbers, longest first, so that longest x count stays within the budget."""
    batches = []
    for i in sorted(range(len(lengths)), key=lambda i: -lengths[i]):
        if batches and lengths[batches[-1][0]] * (len(batches[-1]) + 1) <= budget:
            batches[-1].append(i)
        else:
            batches.append([i])
    return batches


def load_index(folder):
    """Vectors (left on disk) and the document number of each vector."""
    folder = Path(folder)
    return np.load(folder / "vectors.npy", mmap_mode="r"), np.load(folder / "docs.npy")


def _check_settings(path, settings):
    if path.exists():
        if json.loads(path.read_text()) != settings:
            raise ValueError(f"{path.parent} was built with different settings; use a new folder")
    else:
        path.write_text(json.dumps(settings, indent=2))


def _save(path, save, *arrays, **named):
    """Write to a temporary name first, so a half-written file never looks finished."""
    partial = path.with_name("partial_" + path.name)
    save(partial, *arrays, **named)
    partial.rename(path)


def _join(folder, blocks):
    docs = np.concatenate([np.load(b)["docs"] for b in blocks]).astype(np.int32)
    _save(folder / "docs.npy", np.save, docs)
    dim = np.load(blocks[0])["vectors"].shape[1]
    partial = folder / "partial_vectors.npy"
    joined = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float16, shape=(len(docs), dim))
    start = 0
    for block in blocks:
        vectors = np.load(block)["vectors"]
        joined[start : start + len(vectors)] = vectors
        start += len(vectors)
    joined.flush()
    partial.rename(folder / "vectors.npy")
    for block in blocks:
        block.unlink()
