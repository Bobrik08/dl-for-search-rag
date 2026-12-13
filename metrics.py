"""Оценка на уровне рецептов. Баллы 1 и 2 означают релевантность."""
import math

import numpy as np

from search import SEED


def metrics(ranking, grades):
    labels = [grades.get(i, 0) for i in ranking[:10]]
    ideal = sorted(grades.values(), reverse=True)[:10]

    def dcg(values):
        return sum((2 ** g - 1) / math.log2(r + 1) for r, g in enumerate(values, 1))

    hits = [r for r, g in enumerate(labels, 1) if g > 0]
    total = sum(g > 0 for g in grades.values())
    ap = sum(j / r for j, r in enumerate(hits, 1)) / total if total else 0
    return (dcg(labels) / dcg(ideal) if dcg(ideal) else 0, ap, 1 / hits[0] if hits else 0)


def paired_test(deltas):
    # Двусторонний парный перестановочный тест по разницам nDCG@10.
    rng = np.random.default_rng(SEED)
    signs = rng.choice([-1, 1], size=(10000, len(deltas)))
    simulated = (signs * deltas).mean(axis=1)
    return (1 + np.sum(abs(simulated) >= abs(np.mean(deltas)))) / 10001
