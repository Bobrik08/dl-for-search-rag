"""Корпус HW5, обратный индекс, ранжирование и объединение выдач."""
import ast
import csv
import hashlib
import math
import re
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import islice
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import snowballstemmer

from vector_db import VectorDB

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CACHE = ROOT / ".cache"
OUTPUT = ROOT / "output"
SEED = 20260605
URL = "https://raw.githubusercontent.com/ashaba1in/hse-nlp/2026/homeworks/hw5_rag/povarenok.csv"
SHA = "d83e54dc44b106b1295f5ddce18ff4064aafcce9e1d881a396512a692a8620fd"


def corpus():
    path = DATA / "povarenok.csv"
    if not path.exists():
        urlretrieve(URL, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("CSV отличается от версии HW5. Проверьте источник данных.")
    with path.open(encoding="utf-8-sig", newline="") as file:
        recipes = list(islice(csv.DictReader(file), 10000))
    for row in recipes:
        row["ingredients"] = ", ".join(ast.literal_eval(row["ingredients"]))
    return recipes


def queries():
    with (DATA / "queries.tsv").open(encoding="utf-8") as file:
        return list(csv.DictReader(file, delimiter="\t"))


def document(row):
    return f"{row['name']}. {row['ingredients']}\n{row['text']}"


stem = lru_cache(maxsize=150000)(snowballstemmer.stemmer("russian").stemWord)


def tokens(text):
    return [stem(t) for t in re.findall(r"[а-яa-z0-9]+", text.lower().replace("ё", "е"))]


class BM25:
    def __init__(self, recipes):
        self.index = defaultdict(list)
        self.length = []
        for i, recipe in enumerate(recipes):
            terms = tokens(document(recipe))
            self.length.append(len(terms))
            for term, freq in Counter(terms).items():
                self.index[term].append((i, freq))
        self.avg = np.mean(self.length)

    def search(self, question, k=50, k1=1.5, b=0.75):
        scores = defaultdict(float)
        for word in dict.fromkeys(tokens(question)):
            postings = self.index.get(word, [])
            idf = math.log1p((len(self.length) - len(postings) + 0.5) / (len(postings) + 0.5))
            for i, tf in postings:
                norm = 1 - b + b * self.length[i] / self.avg
                scores[i] += idf * tf * (k1 + 1) / (tf + k1 * norm)
        return sorted(scores, key=lambda i: (-scores[i], i))[:k]


def rrf(left, right, c=60):
    scores = defaultdict(float)
    for ranking in (left, right):
        for rank, i in enumerate(ranking, 1):
            scores[i] += 1 / (c + rank)
    return sorted(scores, key=lambda i: (-scores[i], i))


def dense(scores, owners):
    # Первое появление рецепта соответствует его лучшему фрагменту.
    best = {}
    for j in np.argsort(-scores, kind="stable"):
        best.setdefault(int(owners[j]), int(j))
    return list(best)[:50], best


def split_text(text, size=900, overlap=120, level=0):
    text = text.strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]

    if level < 2:
        sep = ["\n\n", "\n"][level]
        return [chunk for part in text.split(sep)
                for chunk in split_text(part, size, overlap, level + 1)]

    if level == 3:
        return [text[i:i + size] for i in range(0, len(text) - overlap, size - overlap)]

    chunks = []
    current = ""
    for word in text.split():
        if len(word) > size:
            if current:
                chunks.append(current)
            chunks.extend(split_text(word, size, overlap, 3))
            current = ""
            continue
        if len(current) + 1 + len(word) > size and current:
            chunks.append(current)
            while current and (len(current) > overlap or len(current) + 1 + len(word) > size):
                current = current.partition(" ")[2]
        current = (current + " " + word).strip()
    if current:
        chunks.append(current)
    return chunks


class Search:
    def __init__(self, recipes, lexical, rebuild=False):
        from models import encode

        self.recipes = recipes
        self.bm25 = lexical
        chunks, owners = [], []
        for i, recipe in enumerate(recipes):
            parts = split_text(recipe["text"]) or [recipe["ingredients"]]
            chunks.extend(recipe["name"] + ". " + p for p in parts)
            owners.extend([i] * len(parts))
        self.chunks = chunks
        self.owners = np.array(owners)
        key = hashlib.sha256("\n".join(chunks).encode()).hexdigest()[:10]
        path = CACHE / f"embeddings_{key}.npy"
        db_path = CACHE / f"lsh_v2_{key}.npz"
        if db_path.exists() and not rebuild:
            self.db = VectorDB.load(db_path)
        else:
            CACHE.mkdir(exist_ok=True)
            # Migrate an existing Mac installation without running Qwen again.
            embeddings = np.load(path) if path.exists() and not rebuild else encode(chunks)
            self.db = VectorDB(1024)
            self.db.add(embeddings)
            self.db.save(db_path)
        self.vectors = self.db.vectors
        if self.vectors.shape != (len(chunks), 1024) or not np.isfinite(self.vectors).all():
            raise ValueError("Повреждён индекс. Выполните python run.py reproduce")

        self.recipe_chunks = defaultdict(list)
        for j, owner in enumerate(self.owners):
            self.recipe_chunks[int(owner)].append(j)

    def search(self, question, rewrite=None):
        from models import encode, rerank

        lexical = self.bm25.search(question)
        vectors = encode([question, rewrite] if rewrite else [question], query=True)
        ids = self.db.candidates(vectors[0])
        if len(np.unique(self.owners[ids])) < min(50, len(self.recipes)):
            ids = np.arange(len(self.chunks))
        scores = self.vectors[ids] @ vectors[0]
        neural, local_best = dense(scores, self.owners[ids])
        best = {i: int(ids[j]) for i, j in local_best.items()}
        hybrid = rrf(lexical, neural)
        candidates = hybrid[:15]
        # RRF may select a lexical hit outside the LSH buckets. For each
        # finalist choose the best passage across the entire recipe.
        for i in candidates:
            parts = self.recipe_chunks[i]
            best[i] = parts[int(np.argmax(self.vectors[parts] @ vectors[0]))]
        logits = rerank(question, [self.chunks[best[i]] for i in candidates])
        final = [candidates[j] for j in np.argsort(-logits, kind="stable")]
        runs = {"BM25": lexical, "Dense": neural, "RRF": hybrid, "Final": final}
        if rewrite:
            union = np.union1d(ids, self.db.candidates(vectors[1]))
            extended = (self.vectors[union] @ vectors.T).max(axis=1)
            runs["Multi-query"] = dense(extended, self.owners[union])[0]
            runs["RRF-10"] = rrf(lexical, neural, c=10)
        return {name: ids[:10] for name, ids in runs.items()}, best
