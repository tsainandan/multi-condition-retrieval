"""The embedding models and the reranker.

All run in bfloat16 except LateOn and the last layers of PairReranker. EmbeddingGemma 2 and DenseOn give bad results in float16.
LateOn adds up many word scores, so bfloat16's rounding changed 7% of its top 20; float16 changed 1%.
"""

from functools import partial

import numpy as np
import torch
from sentence_transformers import CrossEncoder, MultiVectorEncoder, SentenceTransformer
from sentence_transformers.util import maxsim
from transformers import AutoModelForCausalLM, AutoTokenizer

from mcr.embed import batches_by_budget, redo_broken, tokenize
from mcr.train import contrastive_loss


def from_here_first(load):
    """Load a model without the network if it's on this computer, else download it. Otherwise every start
    would ask huggingface.co for news, and hang without internet."""
    try:
        return load(local_files_only=True)
    except OSError:
        return load(local_files_only=False)


class Embedder:
    def __init__(self, name, revision, query_prompt, document_prompt, device, config=None):
        self.model = SentenceTransformer(
            name,
            revision=revision,
            device=device,
            model_kwargs={"dtype": torch.bfloat16},
            config_kwargs=config or {},
        ).eval()
        self.query_prompt = query_prompt
        self.document_prompt = document_prompt
        self.tokens = 0  # tokens embedded so far, to measure speed

    def query(self, text):
        return self.query_prompt.format(query=text)

    def document(self, title, text):
        return self.document_prompt.format(title=title, text=text)

    @torch.inference_mode()
    def encode(self, texts, max_tokens, token_budget):
        """One vector of length 1 per text. Longer texts are cut off at max_tokens."""
        tokens = tokenize(self.model.tokenizer, texts, max_tokens)
        lengths = [len(t) for t in tokens]
        self.tokens += sum(lengths)
        vectors = None
        for batch in batches_by_budget(lengths, token_budget):
            inputs = self.model.tokenizer.pad(
                {"input_ids": [tokens[i].tolist() for i in batch]}, return_tensors="pt"
            )
            output = self.model({k: v.to(self.model.device) for k, v in inputs.items()})
            found = output["sentence_embedding"].float()
            if vectors is None:
                vectors = torch.empty((len(texts), found.shape[1]), device=found.device)
            vectors[batch] = torch.nn.functional.normalize(found, dim=1)
        return vectors.cpu().numpy()


class WordEmbedder:
    """A ColBERT-style model: one vector of length 1 per word piece. Punctuation in documents is left out."""

    def __init__(self, name, device, revision=None):
        how = {"revision": revision, "device": device, "model_kwargs": {"dtype": torch.float16}}
        self.model = from_here_first(partial(MultiVectorEncoder, name, **how)).eval()
        self.redone = 0  # documents that needed full precision

    def queries(self, texts, max_tokens=None):
        """Vectors of each query. Queries are cut off at LateOn's own limit of 32, or at max_tokens."""
        limit = self.model[0].query_length
        self.model[0].query_length = max_tokens or limit
        try:
            return redo_broken(texts, self._queries, lambda texts: self._full_precision(self._queries, texts))
        finally:
            self.model[0].query_length = limit

    def documents(self, texts, max_tokens, texts_per_batch):
        """Vectors of each text. Longer texts are cut off at max_tokens."""
        self.model[0].document_length = max_tokens

        def encode(texts):
            found = self.model.encode_document(texts, batch_size=texts_per_batch)
            return [vectors.float().cpu().numpy() for vectors in found]

        return redo_broken(texts, encode, lambda texts: self._full_precision(encode, texts))

    def places(self, text, task, max_tokens):
        """Where in the text each of its vectors comes from: (start, end), or (0, 0) for the model's markers.

        `task` is "query" or "document".
        """
        prompt = self.model.prompts[task]
        found = self.model.tokenizer(
            prompt + text, truncation=True, max_length=max_tokens, return_offsets_mapping=True
        )
        mask = next(module for module in self.model if hasattr(module, "skiplist_words"))
        left_out = mask.skiplist_words if task in mask.skiplist_tasks else []
        left_out = set(self.model.tokenizer.convert_tokens_to_ids(left_out))
        return [
            (max(0, start - len(prompt)), max(0, end - len(prompt)))
            for id, (start, end) in zip(found["input_ids"], found["offset_mapping"])
            if id not in left_out
        ]

    def _queries(self, texts):
        return [vectors.float().cpu().numpy() for vectors in self.model.encode_query(texts, batch_size=32)]

    def _full_precision(self, encode, texts):
        self.redone += len(texts)
        self.model.float()
        try:
            return encode(texts)
        finally:
            self.model.half()


class Resumable:
    """Saves a training with its optimizer, so that it can continue after a stop."""

    def _parts(self):
        return {"model": self.model, "optimizer": self.optimizer, "schedule": self.schedule}

    def save_state(self, path, **extra):
        """Save everything needed to continue training."""
        partial = path.with_name("partial_" + path.name)
        torch.save({name: part.state_dict() for name, part in self._parts().items()} | extra, partial)
        partial.rename(path)

    def load_state(self, path):
        """Continue from a saved state. Returns the extra values saved with it."""
        state = torch.load(path, map_location="cpu", mmap=True)
        for name, part in self._parts().items():
            part.load_state_dict(state.pop(name))
        return state


class WordTrainer(Resumable):
    """Adjusts a ColBERT-style model so that correct documents score higher than wrong ones."""

    def __init__(self, name, device, max_tokens, rate, steps, temperature, token_budget, revision=None):
        self.model = MultiVectorEncoder(
            name, revision=revision, device=device, model_kwargs={"dtype": torch.float32}
        ).train()
        self.model[0].document_length = max_tokens
        self.model[0].auto_model.activation_checkpointing_enable()  # slower, but fits in 12 GB
        self.temperature, self.token_budget = temperature, token_budget
        self.optimizer, self.schedule = _optimizer(self.model, rate, steps)

    def step(self, queries, documents, correct):
        """One adjustment. `correct` says which documents (columns) are correct for which queries (rows)."""
        words, real = self._vectors(queries, "query")
        lengths = [min(len(text) // 4, self.model[0].document_length) for text in documents]  # roughly
        batches = batches_by_budget(lengths, self.token_budget)
        scores = []
        for batch in batches:
            docs, kept = self._vectors([documents[i] for i in batch], "document")
            scores.append(self._compare(words, real, docs, kept))
        columns = [i for batch in batches for i in batch]  # the documents were regrouped by length
        loss = contrastive_loss(torch.cat(scores, dim=1), correct[:, columns], self.temperature)
        loss.backward()
        for part in self._trained():
            torch.nn.utils.clip_grad_norm_(part.parameters(), 1.0)
        self.optimizer.step()
        self.schedule.step()
        self.optimizer.zero_grad()
        return loss.item()

    def _compare(self, words, real, docs, kept):
        """The score of each search (rows) for each document (columns): the average best match of its words."""
        return maxsim(words, docs, a_mask=real, b_mask=kept, length_normalize=True)

    def _trained(self):
        return [self.model]

    def _vectors(self, texts, task):
        inputs = self.model.preprocess(texts, prompt=self.model.prompts[task], task=task)
        inputs = {k: v.to(self.model.device) if torch.is_tensor(v) else v for k, v in inputs.items()}
        with torch.autocast("cuda", torch.bfloat16):
            output = self.model(inputs, task=task)
        return output["token_embeddings"].float(), output["attention_mask"].bool()


class Reranker:
    """Qwen3-Reranker: the probability that the model answers "yes, this document fits"."""

    PREFIX = (
        "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the "
        'Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
    )
    SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def __init__(self, name, revision, instruction, device):
        self.tokenizer = AutoTokenizer.from_pretrained(name, revision=revision, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=torch.bfloat16)
        self.model = self.model.to(device).eval()
        self.instruction = instruction
        self.answers = self.tokenizer.convert_tokens_to_ids(["no", "yes"])

    @torch.inference_mode()
    def score(self, pairs, max_doc_tokens, token_budget):
        """Score (query, document) pairs, reading the first max_doc_tokens of each document."""
        heads = [
            f"{self.PREFIX}<Instruct>: {self.instruction}\n<Query>: {query}\n<Document>: "
            for query, _ in pairs
        ]
        heads = self._tokens(heads)
        docs = self._tokens([doc for _, doc in pairs])
        end = self._tokens([self.SUFFIX])[0]
        prompts = [head + doc[:max_doc_tokens] + end for head, doc in zip(heads, docs)]
        scores = np.empty(len(pairs), dtype=np.float32)
        for batch in batches_by_budget([len(p) for p in prompts], token_budget):
            inputs = self.tokenizer.pad({"input_ids": [prompts[i] for i in batch]}, return_tensors="pt")
            logits = self.model(**inputs.to(self.model.device), logits_to_keep=1).logits[:, -1, self.answers]
            scores[batch] = logits.float().softmax(dim=1)[:, 1].cpu().numpy()
        return scores

    def _tokens(self, texts):
        return self.tokenizer(texts, add_special_tokens=False)["input_ids"]


class PairReranker:
    """A cross-encoder: reads a query and a document together and gives one score. Higher fits better."""

    def __init__(self, name, device, revision=None):
        how = {"revision": revision, "device": device, "model_kwargs": {"dtype": torch.float32}}
        self.model = from_here_first(partial(CrossEncoder, name, **how)).eval()
        self.tokenizer = self.model.tokenizer

    @torch.inference_mode()
    def score(self, query, documents, max_doc_tokens, token_budget):
        """One score per document, reading its first max_doc_tokens."""
        return self._scores(query, documents, max_doc_tokens, token_budget).cpu().numpy()

    def _scores(self, query, documents, max_doc_tokens, token_budget):
        query = self.tokenizer(query, add_special_tokens=False)["input_ids"]
        docs = self.tokenizer(
            documents, add_special_tokens=False, truncation=True, max_length=max_doc_tokens
        )["input_ids"]
        start, end = self.tokenizer.cls_token_id, self.tokenizer.sep_token_id
        pairs = [[start, *query, end, *doc, end] for doc in docs]
        batches = batches_by_budget([len(pair) for pair in pairs], token_budget)
        scores = torch.cat([self._forward([pairs[i] for i in batch]) for batch in batches])
        place = torch.tensor([i for batch in batches for i in batch], device=scores.device)
        return scores[place.argsort()]  # the documents were regrouped by length

    def _forward(self, pairs):
        inputs = self.tokenizer.pad({"input_ids": pairs}, return_tensors="pt").to(self.model.device)
        reader, *head = self.model
        with torch.autocast("cuda", torch.bfloat16):
            found = reader(dict(inputs))
        # bfloat16 rounds scores of about 10 to steps of 0.06, which would tie many documents.
        found["token_embeddings"] = found["token_embeddings"].float()
        for layer in head:
            found = layer(found)
        return found["scores"].flatten()


class PairTrainer(Resumable, PairReranker):
    """Adjusts a PairReranker so that correct documents score higher than wrong ones."""

    def __init__(self, name, device, max_doc_tokens, rate, steps, token_budget, revision=None):
        super().__init__(name, device, revision)
        self.model.train()
        self.model[0].auto_model.activation_checkpointing_enable()  # slower, but fits in 12 GB
        self.limits = max_doc_tokens, token_budget
        self.optimizer, self.schedule = _optimizer(self.model, rate, steps)

    def step(self, batch):
        """One adjustment. `batch` lists (query, documents, whether each is correct). Returns the loss."""
        total = 0
        for query, documents, correct in batch:
            scores = self._scores(query, documents, *self.limits)[None]
            loss = contrastive_loss(scores, torch.tensor([correct], device=scores.device), 1) / len(batch)
            loss.backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        self.schedule.step()
        self.optimizer.zero_grad()
        return total


def _optimizer(model, rate, steps, model_2=None, rate_2=None):
    """AdamW, with a short warm-up and then a steady fall of the learning rate to zero.

    A second model can be trained along with it, at its own rate.
    """
    groups = [{"params": model.parameters(), "lr": rate}]
    if model_2 is not None:
        groups.append({"params": model_2.parameters(), "lr": rate_2})
    optimizer = torch.optim.AdamW(groups, weight_decay=0.01)
    warmup = max(1, steps // 20)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min((step + 1) / warmup, (steps - step) / max(1, steps - warmup))
    )
    return optimizer, schedule
