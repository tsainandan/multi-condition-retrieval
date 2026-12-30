"""Ask a language model what documents leave out (PLAN-17.md): the questions, the answers and the models."""

import re
from pathlib import Path

import numpy as np
import torch
from torch import nn

from mcr.embed import batches_by_budget

NAME = "[name]"
MARKS = re.compile(r"'{2,5}")
BOLD = re.compile(r"'{5}(.+?)'{5}|'{3}(.+?)'{3}")  # Wikipedia prints the names of its subject in bold
LATIN = re.compile(r"\(''([^'()]+)''\)")  # at the start of an article about an animal or a plant
ITEM = re.compile(r"^\s*(?:[-*•–]|\d{1,2}[.)])\s+")
LONGEST_FACT = 12  # words

ASK = """{article}

Does this article belong in the category "{condition}"? Use the text and what you know. It can belong there even if the text doesn't say so. Answer only yes or no."""

WRITE = """{article}

Someone searches an encyclopedia by category, and this article should be found. But its text leaves out much of what a well-read person would add. Write up to {most} categories it belongs in whose words are missing from the text. Think of the wider groups it belongs to, countries, regions and continents, the decade and century, genres, subjects and themes, and who made it and where they come from.

For an article about the Eiffel Tower, such categories would be: Buildings in Europe; 19th-century architecture; Tourist attractions; Works by French engineers.

Don't repeat names or phrases from the text. Write one category per line and nothing else. Leave out what you aren't sure of."""


# The text


def clean(text):
    return MARKS.sub("", text)


def ordinary_words(texts, least):
    """Words that at least this many of the texts use."""
    count = {}
    for text in texts:
        for word in set(re.findall(r"\w+", text.lower())):
            count[word] = count.get(word, 0) + 1
    return {word for word, n in count.items() if n >= least}


def hide_name(title, text, ordinary):
    """The text without the names of its subject, so that the model can't simply remember the document.

    Hidden are the title, the names in bold, and every word of them that isn't an ordinary one.
    """
    names = [re.sub(r"\s*\([^)]*\)$", "", title), *(a or b for a, b in BOLD.findall(text))]
    names += LATIN.findall(text[:400])
    text = clean(BOLD.sub(NAME, text))
    for name in sorted({clean(name) for name in names}, key=len, reverse=True):
        if len(name.split()) > 1:
            text = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", NAME, text, flags=re.IGNORECASE)
    rare = {word for name in names for word in re.findall(r"\w+", name.lower())} - ordinary - {"name"}
    text = re.sub(r"\w+", lambda word: NAME if word.group().lower() in rare else word.group(), text)
    return re.sub(rf"{re.escape(NAME)}(?:\s+{re.escape(NAME)})+", NAME, text)


def article(title, text):
    parts = ["This is the title of an article." if text is None else "This is an article."]
    if title is None:
        parts[0] = f"This is an article. The name of its subject was replaced by {NAME}."
    else:
        parts.append(f"Title: {title}")
    if text is not None:
        parts.append(f"Text: {text}")
    return "\n\n".join(parts)


def question(condition, title, text):
    return ASK.format(article=article(title, text), condition=condition)


def request(title, text, most):
    return WRITE.format(article=article(title, text), most=most)


def facts_of(answer, most, finished):
    """The lines of an answer, without repeats. The last one is left out if the model was cut off."""
    lines = answer.splitlines() if finished else answer.splitlines()[:-1]
    facts = {}
    for line in lines:
        fact = ITEM.sub("", line).strip().strip('*."').strip()
        if fact and len(fact.split()) <= LONGEST_FACT:
            facts.setdefault(fact.lower(), fact)
    return list(facts.values())[:most]


# The scores


def wins(score, correct, wrong):
    """How often a correct document scores higher than a wrong one. Ties count half."""
    a = np.array([score[doc] for doc in correct])[:, None]
    b = np.array([score[doc] for doc in wrong])[None]
    return float(((a > b) + (a == b) / 2).mean())


def shuffled(n, rng):
    """An order in which nothing keeps its place."""
    order = rng.permutation(n)
    out = np.empty(n, dtype=np.int64)
    out[order] = np.roll(order, 1)
    return out.tolist()


def add_facts(best, search, facts):
    """Scores of documents when each search word may also match the vectors of the document's facts.

    best: documents x search words, the best match in what each document says. search: search words x size.
    """
    out = best.clone()
    count = [len(own) for own in facts]
    if sum(count):
        vectors = torch.from_numpy(np.concatenate(facts)).to(best.device).float()
        doc = torch.arange(len(facts), device=best.device).repeat_interleave(
            torch.tensor(count, device=best.device)
        )
        match = vectors @ search.T
        out.scatter_reduce_(0, doc[:, None].expand_as(match), match, "amax")
    return out.sum(1)


# The models


def unpack(packed, scale, columns):
    """4-bit numbers, eight in each int32, times the scale of their group."""
    halves = packed.contiguous().unsqueeze(-1).view(torch.uint8)
    numbers = torch.stack((halves & 0xF, halves >> 4), -1).view(len(packed), -1)[:, :columns]
    numbers = numbers.to(scale.dtype).sub_(8).view(*scale.shape, -1)
    return numbers.mul_(scale[..., None]).view(len(packed), columns)


class PackedLinear(nn.Module):
    """A layer that stays packed in 4 bits and is only unpacked while it is used."""

    def __init__(self, packed, scale, columns, bias):
        super().__init__()
        self.register_buffer("packed", packed)
        self.register_buffer("scale", scale)
        self.register_buffer("bias", bias)
        self.columns = columns

    def forward(self, x):
        return nn.functional.linear(x, unpack(self.packed, self.scale, self.columns), self.bias)


def load_packed(name, revision, device):
    """The language part of a model whose layers were stored in 4 bits (compressed-tensors, "pack-quantized").

    The transformers library unpacks such a model on first use. That takes three times the memory.
    """
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM

    needed = ["*.safetensors", "config.json"]
    folder = Path(snapshot_download(name, revision=revision, local_files_only=True, allow_patterns=needed))
    config = AutoConfig.from_pretrained(folder)
    how = config.quantization_config["config_groups"]["group_0"]["weights"]
    if (how["num_bits"], how["strategy"], how["symmetric"]) != (4, "group", True):
        raise ValueError(f"{name} is packed in another way: {how}")
    text = config.get_text_config()
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(text, dtype=torch.bfloat16)
    found = {}
    for path in sorted(folder.glob("*.safetensors")):
        with safe_open(path, "pt", device=device) as file:
            for key in file.keys():  # noqa: SIM118, this is not a dictionary
                if ".language_model." in key:
                    found[key.replace(".language_model.", ".")] = file.get_tensor(key)
    for path in [key.removesuffix(".weight_packed") for key in found if key.endswith(".weight_packed")]:
        parts = [found.pop(f"{path}.weight_{part}") for part in ("packed", "scale", "shape")]
        above, own = path.rsplit(".", 1)
        layer = PackedLinear(parts[0], parts[1], int(parts[2][1]), found.pop(f"{path}.bias", None))
        setattr(model.get_submodule(above), own, layer)
    if text.tie_word_embeddings:
        found["lm_head.weight"] = found["model.embed_tokens.weight"]
    missing, extra = model.load_state_dict(found, strict=False, assign=True)
    missing = [key for key in missing if not key.endswith((".packed", ".scale"))]
    if missing or extra:
        raise ValueError(f"{name}: missing {missing[:3]}, not used {extra[:3]}")
    # What isn't stored in the file has to be worked out again
    model.model.rotary_emb = type(model.model.rotary_emb)(text).to(device)
    embedding = model.model.embed_tokens
    embedding.embed_scale = torch.tensor(embedding.scalar_embed_scale, device=device)
    left = [key for key, value in [*model.named_parameters(), *model.named_buffers()] if value.is_meta]
    if left:
        raise ValueError(f"{name}: never loaded {left[:3]}")
    return model


def join(memories):
    """What a model remembers of several groups of texts, as if it had read them together.

    The groups must have been padded to the same length.
    """
    first = memories[0]
    for layer, *others in zip(*(memory.layers for memory in memories)):
        for name, value in vars(layer).items():
            same = [value, *(getattr(other, name) for other in others)]
            if isinstance(value, torch.Tensor) and value.dim():
                setattr(layer, name, torch.cat(same))
            elif isinstance(value, dict) and any(
                isinstance(v, torch.Tensor) and v.dim() for v in value.values()
            ):
                setattr(layer, name, {key: torch.cat([own[key] for own in same]) for key in value})
        for other in others:  # makes room at once
            vars(other).clear()
    return first


def in_groups(function, most):
    """The same function, working on at most this many rows of its inputs at once, to save memory."""

    def work(*args, **more):
        rows = len(args[0])

        def part(value, start):
            whole = isinstance(value, torch.Tensor) and value.dim() and len(value) == rows
            return value[start : start + most] if whole else value

        found = [
            function(*(part(a, i) for a in args), **{key: part(value, i) for key, value in more.items()})
            for i in range(0, rows, most)
        ]
        return tuple(None if own[0] is None else torch.cat(own) for own in zip(*found))

    return work


class LanguageModel:
    """A chat model that answers yes or no, or writes a short list. It never thinks aloud first."""

    def __init__(self, name, revision, device, packed=False):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if device == "cuda":  # better an error than spilling into the computer's memory, which is very slow
            torch.cuda.set_per_process_memory_fraction(0.95)
        self.tokenizer = AutoTokenizer.from_pretrained(name, revision=revision, padding_side="left")
        if packed:
            self.model = load_packed(name, revision, device)
        else:
            from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

            if not hasattr(qwen, "all_at_once"):  # the step that needs by far the most memory
                qwen.all_at_once = qwen.torch_chunk_gated_delta_rule
                qwen.torch_chunk_gated_delta_rule = in_groups(qwen.all_at_once, 4)
            how = {"revision": revision, "dtype": torch.bfloat16}
            self.model = AutoModelForCausalLM.from_pretrained(name, **how).to(device)
        self.model.eval()
        self.device = device
        self.yes, self.no = self._ways_to_say("yes"), self._ways_to_say("no")

    def _ways_to_say(self, word):
        ways = [
            self.tokenizer(w, add_special_tokens=False)["input_ids"]
            for way in (word, word.capitalize())
            for w in (way, " " + way)
        ]
        return sorted({ids[0] for ids in ways if len(ids) == 1})

    def cut(self, text, most):
        """The first `most` word pieces of a text."""
        places = self.tokenizer(
            text, add_special_tokens=False, truncation=True, max_length=most, return_offsets_mapping=True
        )["offset_mapping"]
        return text[: places[-1][1]] if places else text

    def _prompts(self, prompts):
        chats = [
            self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for prompt in prompts
        ]
        return self.tokenizer(chats, add_special_tokens=False)["input_ids"]

    def _batches(self, prompts, budget):
        ids = self._prompts(prompts)
        for batch in batches_by_budget([len(own) for own in ids], budget):
            inputs = self.tokenizer.pad({"input_ids": [ids[i] for i in batch]}, return_tensors="pt")
            yield batch, inputs.to(self.device)

    @torch.inference_mode()
    def sure(self, prompts, token_budget):
        """For each question, the logarithm of the chance of "yes" against "no", and how much of all the
        chances these two have. The second is low if the model wants to say something else."""
        yes, both = np.empty(len(prompts)), np.empty(len(prompts))
        for batch, inputs in self._batches(prompts, token_budget):
            chances = self.model(**inputs, logits_to_keep=1, use_cache=False).logits[:, -1].float()
            chances = chances.log_softmax(-1)
            a, b = (chances[:, ids].logsumexp(-1) for ids in (self.yes, self.no))
            yes[batch] = (a - torch.logaddexp(a, b)).cpu().numpy()
            both[batch] = torch.logaddexp(a, b).exp().cpu().numpy()
        return yes, both

    @torch.inference_mode()
    def write(self, prompts, most_tokens, at_once, read_at_once):
        """For each request, the answer and whether the model finished it.

        What the model remembers of a prompt is small, but reading it needs room. So a few prompts are read at a
        time, and then all answers of a batch are written together, always with the likeliest next word piece.
        """
        out, ids, stops = [None] * len(prompts), self._prompts(prompts), self._ends()
        ends = torch.tensor(stops, device=self.device)
        order = sorted(range(len(ids)), key=lambda i: -len(ids[i]))
        for batch in (order[i : i + at_once] for i in range(0, len(order), at_once)):
            inputs = self.tokenizer.pad({"input_ids": [ids[i] for i in batch]}, return_tensors="pt").to(
                self.device
            )
            memories, following = [], []
            for i in range(0, len(batch), read_at_once):
                part = {key: value[i : i + read_at_once] for key, value in inputs.items()}
                found = self.model(**part, use_cache=True, logits_to_keep=1)
                memories.append(found.past_key_values)
                following.append(found.logits[:, -1].argmax(-1))
                del found
            memory, last, real = join(memories), torch.cat(following), inputs["attention_mask"]
            written, done = [last], torch.isin(last, ends)
            while len(written) < most_tokens and not done.all():
                real = torch.cat([real, torch.ones_like(real[:, :1])], 1)
                found = self.model(
                    input_ids=last[:, None],
                    attention_mask=real,
                    cache=memory,
                    use_cache=True,
                    logits_to_keep=1,
                )
                last = found.logits[:, -1].argmax(-1)
                written.append(last)
                done |= torch.isin(last, ends)
            del memory, memories
            for i, own in zip(batch, torch.stack(written, 1).tolist()):
                end = next((place for place, id in enumerate(own) if id in stops), None)
                out[i] = self.tokenizer.decode(own[:end], skip_special_tokens=True), end is not None
        return out

    def _ends(self):
        """The word pieces that end an answer."""
        ends = self.model.generation_config.eos_token_id
        ends = {self.tokenizer.eos_token_id, *(ends if isinstance(ends, list) else [ends])} - {None}
        for mark in ("<|im_end|>", "<turn|>"):
            id = self.tokenizer.convert_tokens_to_ids(mark)
            if id is not None and id != self.tokenizer.unk_token_id:
                ends.add(id)
        return sorted(ends)
