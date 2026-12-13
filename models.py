"""Модели из HW5. Веса открываем только при первом обращении."""
from functools import cache
from importlib import import_module
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from huggingface_hub import snapshot_download
from mlx_lm import generate, load
from mlx_lm.models.qwen3 import ModelArgs, Qwen3Model
from transformers import AutoConfig, AutoTokenizer

# Streamlit may run the next request in another thread. This mlx-lm version uses a global stream.
import_module("mlx_lm.generate").generation_stream = mx.new_thread_local_stream(mx.default_device())

REVISIONS = {
    "Embedding-0.6B": "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
    "Reranker-0.6B": "e61197ed45024b0ed8a2d74b80b4d909f1255473",
    "4B-Instruct-2507": "cdbee75f17c01a7cc42f958dc650907174af0554",
}


def weights(name):
    repo = "Qwen/Qwen3-" + name
    rev = REVISIONS[name]
    path = Path.home() / ".cache/huggingface/hub" / ("models--" + repo.replace("/", "--")) / "snapshots" / rev
    count = 3 if name.startswith("4B") else 1
    if len(list(path.glob("*.safetensors"))) == count and (path / "tokenizer.json").exists():
        return path
    return Path(snapshot_download(repo, revision=rev, allow_patterns=["*.safetensors", "*.json", "*.txt", "*.jinja"]))


@cache
def encoder():
    path = weights("Embedding-0.6B")
    model = Qwen3Model(ModelArgs.from_dict(AutoConfig.from_pretrained(path).to_dict()))
    model.load_weights(str(path / "model.safetensors"))
    model.set_dtype(mx.float16)
    model.eval()
    return model, AutoTokenizer.from_pretrained(path, padding_side="right")


def encode(texts, query=False):
    model, tokenizer = encoder()
    if query:
        texts = ["Instruct: Find a recipe that answers the cooking question.\nQuery: " + q for q in texts]
    tokens = tokenizer(texts).input_ids
    order = np.argsort([len(row) for row in tokens])
    vectors = np.empty((len(texts), 1024), dtype=np.float32)
    for start in range(0, len(order), 16):
        ids = order[start:start + 16]
        batch = [tokens[i] for i in ids]
        lengths = [len(row) for row in batch]
        padded = [row + [tokenizer.pad_token_id] * (max(lengths) - len(row)) for row in batch]
        states = model(mx.array(padded))
        last = states[mx.arange(len(ids)), mx.array(lengths) - 1]
        vectors[ids] = np.array(last.astype(mx.float32))
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


@cache
def ranker():
    model, tokenizer = load(str(weights("Reranker-0.6B")))
    model.set_dtype(mx.float16)
    return model, tokenizer


def rerank(query, passages):
    model, tokenizer = ranker()
    prompts = [[
        {"role": "system", "content": "Find a recipe that answers the cooking question."},
        {"role": "query", "content": query},
        {"role": "document", "content": text},
    ] for text in passages]
    batch = tokenizer.apply_chat_template(prompts, padding=True, return_dict=True, return_tensors="np")
    states = model.model(mx.array(batch.input_ids))
    last = states[mx.arange(len(passages)), mx.array(batch.attention_mask.sum(1)) - 1]
    yes_no = tokenizer.convert_tokens_to_ids(["yes", "no"])
    logits = last @ model.model.embed_tokens.weight[mx.array(yes_no)].T
    return np.array((logits[:, 0] - logits[:, 1]).astype(mx.float32))


@cache
def generator():
    model, tokenizer = load(str(weights("4B-Instruct-2507")))
    nn.quantize(model, bits=8)
    return model, tokenizer


def complete(messages, tools=None, prefix="", limit=190):
    model, tokenizer = generator()
    prompt = tokenizer.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=True)
    return prefix + generate(model, tokenizer, prompt=prompt + prefix, max_tokens=limit).strip()
