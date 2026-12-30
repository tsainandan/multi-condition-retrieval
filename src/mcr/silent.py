"""Silent vectors: a document also stores what it means but doesn't say (PLAN-16.md).

The collection teaches this itself. Some words are deleted from a document, and a copy of LateOn learns to write
vectors that a search for those words finds anyway.
"""

import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch
from sentence_transformers import MultiVectorEncoder
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from mcr.attention import attend, document_blocks
from mcr.embed import batches_by_budget
from mcr.models import Resumable, _optimizer
from mcr.words import query_words

WORD = re.compile(r"\w+")
NAME = re.compile(r"\b[A-Z]\w+(?: +(?:of +|the +|of the +)?[A-Z]\w+){1,2}")
ENDING = re.compile(r"(ies|es|s|ian|an|n|ese|ish|ic|al|a|e|y|i|o)$")
JOIN = (" and ", " and ", " ", ", ")


# Which words to delete


def root(word):
    """A word without its endings, so that "Kenya" and "Kenyan" are the same. Crude, but the same everywhere."""
    word = word.lower()
    while len(word) > 4 and not word[0].isdigit():
        shorter = ENDING.sub("", word)
        if shorter == word or len(shorter) < 3:
            break
        word = shorter
    return word


def roots(text):
    return {root(word) for word in WORD.findall(text)}


def without(text, gone):
    """The text without any word that has one of these roots."""
    return WORD.sub(lambda word: "" if root(word.group()) in gone else word.group(), text)


def terms(text):
    """What a text says that a search could ask for: names of two or three words, and single words that aren't filler.

    Maps the roots of each to how the text writes it.
    """
    found = {}
    for word in WORD.findall(text):
        if len(word) > 2 and word.lower() not in ENGLISH_STOP_WORDS:
            found.setdefault((root(word),), word)
    for name in NAME.findall(text):
        words = name.split()
        if words[0].lower() in ENGLISH_STOP_WORDS:  # the start of a sentence
            words = words[1:]
        key = tuple(root(word) for word in words if word.lower() not in ENGLISH_STOP_WORDS)
        if len(key) > 1:
            found.setdefault(key, " ".join(words))
    return found


def count_terms(texts):
    """In how many of these texts each term stands."""
    counts = Counter()
    for text in texts:
        counts.update(terms(text).keys())
    return counts


def weigh_terms(place, group, counts, n_texts, least):
    """How well each term of group[place] describes its group: many of the others say it, but not all of them, and it
    is rarer elsewhere. The ones that don't say it are the wrong documents that a search has to tell apart.

    `group` holds the terms of similar documents. `counts` were taken from `n_texts` random ones. Terms with fewer
    than `least` of those are too rare to learn.
    """
    weights, others = {}, [terms for i, terms in enumerate(group) if i != place]
    for key in group[place]:
        here = sum(key in other for other in others) / max(1, len(others))
        if here and counts.get(key, 0) >= least:
            weight = here * (1 - here) * np.log(here * n_texts / counts[key])
            if weight > 0:
                weights[key] = float(weight)
    return weights


@dataclass(frozen=True)
class Search:
    text: str  # what is asked: a deleted term, often with others that the document still says
    gap: str  # the deleted term alone
    key: tuple  # its roots


@dataclass(frozen=True)
class Exercise:
    text: str  # the document, with holes
    searches: tuple


def exercise(place, texts, counts, n_texts, rng, least, gaps, said, delete=True, found=None):
    """Delete one to `gaps` terms from texts[place], and ask for each. The other texts are its group.

    Each search also asks for up to `said` terms that the document still says. `found` can hold the terms of the texts.
    """
    group = found or [terms(text) for text in texts]
    weights = weigh_terms(place, group, counts, n_texts, least)
    if not weights:
        return None
    keys = sorted(weights)
    share = np.array([weights[key] for key in keys])
    order = [keys[i] for i in rng.choice(len(keys), len(keys), replace=False, p=share / share.sum())]
    gone, picked, wanted = set(), [], rng.integers(1, gaps + 1)
    for key in order:
        if len(picked) == wanted:
            break
        if not gone & set(key):  # each hole is its own
            picked.append(key)
            gone |= set(key)
    others = [key for key in order if not gone & set(key)]
    searches = []
    for key in picked:
        size = rng.integers(0, said + 1)
        more, others = others[:size], others[size:] + others[:size]
        parts = [group[place][k] for k in (key, *more)]
        text = JOIN[rng.integers(len(JOIN))].join(parts[i] for i in rng.permutation(len(parts)))
        searches.append(Search(text, group[place][key], key))
    return Exercise(without(texts[place], gone) if delete else texts[place], tuple(searches))


# The model


def add_slots(inputs, slots):
    """Put the slots of the silent vectors right after the marker that starts a document."""
    ids, mask = inputs["input_ids"], inputs["attention_mask"]
    more = slots.to(ids.device).expand(len(ids), -1)
    return inputs | {
        "input_ids": torch.cat([ids[:, :2], more, ids[:, 2:]], 1),
        "attention_mask": torch.cat([mask[:, :2], torch.ones_like(more), mask[:, 2:]], 1),
    }


class SilentEmbedder:
    """A copy of LateOn that gives each document `count` silent vectors, and nothing else."""

    def __init__(self, name, count, device, max_tokens, revision=None, dtype=torch.float16):
        self.model = MultiVectorEncoder(
            name, revision=revision, device=device, model_kwargs={"dtype": dtype}
        ).eval()
        self.model[0].document_length = max_tokens  # the slots come on top, so no text is lost
        words = [f"[unused{i}]" for i in range(count)]
        self.slots = torch.tensor(self.model.tokenizer.convert_tokens_to_ids(words))
        if len(set(self.slots.tolist())) != count or self.model.tokenizer.unk_token_id in self.slots:
            raise ValueError("this model has too few spare words")

    def start_slots(self, seed):
        """Each slot starts as the model's sign for a missing word, with a little noise to tell them apart."""
        words = self.model[0].auto_model.get_input_embeddings().weight
        blank = words[self.model.tokenizer.mask_token_id].detach().clone()
        noise = torch.randn(len(self.slots), len(blank), generator=torch.Generator().manual_seed(seed))
        with torch.no_grad():
            words[self.slots] = blank + noise.to(words) * blank.norm() * 0.1 / len(blank) ** 0.5

    def forward(self, texts):
        """The silent vectors of each text: texts x slots x size."""
        inputs = self.model.preprocess(texts, prompt=self.model.prompts["document"], task="document")
        inputs = {k: v.to(self.model.device) if torch.is_tensor(v) else v for k, v in inputs.items()}
        found = self.model(add_slots(inputs, self.slots), task="document")["token_embeddings"]
        return torch.nn.functional.normalize(found[:, 2 : 2 + len(self.slots)].float(), dim=-1)

    @torch.inference_mode()
    def documents(self, texts, texts_per_batch):
        order, found = sorted(range(len(texts)), key=lambda i: len(texts[i])), [None] * len(texts)
        for start in range(0, len(order), texts_per_batch):
            some = order[start : start + texts_per_batch]
            for i, vectors in zip(some, self.forward([texts[i] for i in some]).cpu().numpy()):
                found[i] = vectors
        return found


def best_matches(words, real, docs, kept):
    """The best match of every search word in every document: searches x words x documents."""
    shape = (*words.shape[:2], len(docs), docs.shape[1])
    every = (words.flatten(0, 1) @ docs.flatten(0, 1).T).reshape(shape)
    return every.masked_fill(~kept, -1).amax(-1) * real[..., None]


def finding_loss(scores, own, says, temperature):
    """How far each search is from finding its own document first. Others that really say it don't compete."""
    rows = torch.arange(len(scores), device=scores.device)
    others = says.clone()
    others[rows, own] = False
    return torch.nn.functional.cross_entropy(scores.masked_fill(others, -torch.inf) / temperature, own)


class SilentTrainer(Resumable):
    """Teaches the silent vectors. The words of the search and what a document says come from LateOn, unchanged."""

    def __init__(self, embedder, rate, steps, temperature, token_budget):
        self.embedder, self.model = embedder, embedder.model.train()
        self.model[0].auto_model.activation_checkpointing_enable()  # without it, 32 documents fill 12 GB
        self.temperature, self.token_budget = temperature, token_budget
        self.optimizer, self.schedule = _optimizer(self.model, rate, steps)

    def step(self, texts, spoken, spoken_real, words, real, gaps, gaps_real, own, says):
        """One adjustment. `words` are the searches and `gaps` only what was deleted, both as padded vectors.

        Returns the loss with what the documents say, and the loss of the silent vectors by themselves.
        """
        lengths = [min(len(text) // 4, self.model[0].document_length) for text in texts]  # roughly
        batches, silent = batches_by_budget(lengths, self.token_budget), []
        for batch in batches:
            with torch.autocast("cuda", torch.bfloat16):
                silent.append(self.embedder.forward([texts[i] for i in batch]))
        silent = torch.cat(silent)[torch.tensor([i for batch in batches for i in batch]).argsort()]
        all_real = torch.ones(silent.shape[:2], dtype=torch.bool, device=silent.device)
        with torch.no_grad():
            said = best_matches(words, real, spoken, spoken_real)
        both = torch.maximum(said, best_matches(words, real, silent, all_real)).sum(1) / real.sum(1)[:, None]
        alone = best_matches(gaps, gaps_real, silent, all_real).sum(1) / gaps_real.sum(1)[:, None]
        losses = [finding_loss(scores, own, says, self.temperature) for scores in (both, alone)]
        sum(losses).backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        self.schedule.step()
        self.optimizer.zero_grad()
        return [loss.item() for loss in losses]


# Searching


@torch.inference_mode()
def read_both(searches, vectors, silent, places, device, at_once=2000, block=10_000):
    """Every search's score for every document: with what it says alone, and with its silent vectors too.

    `silent` holds the silent vectors of `places`, in the same order. Yields (documents, scores, scores with silent).
    """
    words, search_of_word = query_words(searches, device)
    places = np.asarray(places)
    chunks = [np.arange(i, min(i + at_once, len(places))) for i in range(0, len(places), at_once)]

    def total(best):
        return best.new_zeros(len(searches), best.shape[1]).index_add_(0, search_of_word, best)

    with ThreadPoolExecutor(1) as ahead:  # the next documents are read while these are compared
        waiting = ahead.submit(vectors.read, places[chunks[0]])
        for i, chunk in enumerate(chunks):
            found = waiting.result()
            if i + 1 < len(chunks):
                waiting = ahead.submit(vectors.read, places[chunks[i + 1]])
            doc, joined, said = (
                np.repeat(np.arange(len(found)), [len(f) for f in found]),
                np.concatenate(found),
                [],
            )
            for start, end in document_blocks(doc, block):
                own = torch.from_numpy(doc[start:end]).to(device)
                some = torch.from_numpy(joined[start:end]).to(device).float()
                n_docs = int(own[-1] - own[0]) + 1
                said.append(attend(words @ some.T, own - own[0], n_docs, temperature=0))
            said = torch.cat(said, 1)
            extra = torch.from_numpy(np.array(silent[chunk])).to(device).float()
            best = said
            for slot in range(extra.shape[1]):
                best = torch.maximum(best, words @ extra[:, slot].T)
            yield places[chunk], total(said), total(best)
