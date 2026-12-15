"""Retrieval and evaluation from first principles."""
from collections import Counter, defaultdict
from functools import lru_cache
import math
import re

import numpy as np
import snowballstemmer
from dataset import SEED

stem = lru_cache(maxsize=60000)(snowballstemmer.stemmer("english").stemWord)


def tokens(text):
    return [stem(t) for t in re.findall("[a-z0-9]+", text.lower())]


class BM25:
    def __init__(self, docs):
        self.ids = list(docs)
        self.index = defaultdict(list)
        self.lengths = []
        for i, text in enumerate(docs.values()):
            words = tokens(text)
            self.lengths.append(len(words))
            for term, count in Counter(words).items():
                self.index[term].append((i, count))
        self.avg = sum(self.lengths) / len(self.ids) or 1

    def search(self, question, k=50, k1=1.5, b=0.75):
        n = len(self.ids)
        scores = np.zeros(n)
        for word in dict.fromkeys(tokens(question)):
            postings = self.index.get(word, ())
            idf = math.log1p((n - len(postings) + .5) / (len(postings) + .5))
            for i, tf in postings:
                norm = 1 - b + b * self.lengths[i] / self.avg
                scores[i] += idf * tf * (k1 + 1) / (tf + k1 * norm)
        return ranked(self.ids, scores, k)


def ranked(ids, scores, k):
    return [ids[i] for i in np.argsort(-np.asarray(scores), kind="stable")[:k]]


def fuse(left, right, c=60):
    points = defaultdict(float)
    for row in (left, right):
        for rank, doc in enumerate(row, 1):
            points[doc] += 1 / (c + rank)
    return sorted(points, key=lambda d: (-points[d], d))


def metrics(row, gold):
    if len(set(row)) != len(row):
        raise ValueError("Repeated document")
    labels = [gold[d] for d in row]
    def dcg(values):
        return sum((2**g - 1) / math.log2(i + 1) for i, g in enumerate(values[:10], 1))
    ideal = dcg(sorted(gold.values(), reverse=True))
    ranks = [r for r, g in enumerate(labels, 1) if g > 0]
    n = sum(v > 0 for v in gold.values())
    ap = sum(j / r for j, r in enumerate(ranks, 1)) / n if n else 0
    return np.array([dcg(labels) / ideal if ideal else 0, ap, 1 / ranks[0] if ranks else 0])


def paired(delta):
    """Two-sided Monte Carlo sign-flip test on paired query-level nDCG."""
    signs = np.random.default_rng(SEED).choice([-1, 1], size=(10000, len(delta)))
    return (1 + int((abs((signs * delta).mean(axis=1)) >= abs(delta.mean()) - 1e-12).sum())) / 10001
