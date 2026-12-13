"""Запуск эксперимента из корня проекта."""
import json
import random
import sys

import numpy as np

from metrics import metrics, paired_test
from search import BM25, DATA, OUTPUT, SEED, Search, corpus, queries, split_text


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def labels(path):
    if not path.exists():
        return {}
    return {q: {int(i): g for i, g in row.items()} for q, row in json.loads(path.read_text()).items()}


def judgments(pool):
    grades = labels(DATA / "human.json")
    manual = all(set(ids) <= grades.get(k, {}).keys() for k, ids in pool.items())
    if not manual:
        grades = labels(DATA / "draft.json")
    for k, ids in pool.items():
        if not all(grades.get(k, {}).get(i) in (0, 1, 2) for i in ids):
            raise ValueError(f"{k} — проверьте разметку нового пула")
        grades[k] = {i: grades[k][i] for i in ids}
    return grades, manual


def build(baseline_only=False):
    recipes = corpus()
    tasks = queries()
    lexical = BM25(recipes)
    baseline = {q["id"]: lexical.search(q["question"])[:10] for q in tasks}
    print("BM25 —", len(baseline), "запросов,", sum(map(len, baseline.values())), "пар")
    if baseline_only:
        grades, manual = judgments(baseline)
        scores = [metrics(ids, grades[k]) for k, ids in baseline.items()]
        print("Оценки команды" if manual else "Предварительные оценки ИИ")
        print("nDCG@10, MAP@10, MRR@10", np.mean(scores, axis=0).round(4))
        return

    from models import encode

    engine = Search(recipes, lexical, rebuild=True)
    facts = encode([q["fact"] for q in tasks])
    runs, context, pool = {}, {}, {}
    rng = random.Random(SEED)
    for q, fact in zip(tasks, facts):
        k = q["id"]
        runs[k], best = engine.search(q["question"], q["rewrite"])
        assert runs[k]["BM25"] == baseline[k]
        ids = sorted({i for top in runs[k].values() for i in top} | {int(q["doc"])})
        rng.shuffle(ids)
        pool[k] = ids
        top = runs[k]["Final"][:2]
        context[k] = float(max(engine.vectors[best[i]] @ fact for i in top))
        print(k, len(ids), "кандидатов", flush=True)

    save(OUTPUT / "runs.json", runs)
    save(OUTPUT / "pool.json", pool)
    save(OUTPUT / "context.json", context)

    study = []
    for size, overlap in [(300, 0), (300, 80), (900, 0), (900, 120)]:
        chunks, owners = [], []
        for j, q in enumerate(tasks):
            recipe = recipes[int(q["doc"])]
            for part in split_text(recipe["text"], size, overlap):
                chunks.append(recipe["name"] + ". " + part)
                owners.append(j)
        vectors = encode(chunks)
        hits = [float((vectors[np.array(owners) == j] @ f).max()) for j, f in enumerate(facts)]
        study.append({"size": size, "overlap": overlap, "chunks": len(chunks),
                      "coverage": float(np.mean(np.array(hits) >= 0.6)), "cosines": hits})
    save(OUTPUT / "chunks.json", study)
    print("Всего пар:", sum(map(len, pool.values())))


def evaluate():
    runs = json.loads((OUTPUT / "runs.json").read_text())
    pool = json.loads((OUTPUT / "pool.json").read_text())
    context = json.loads((OUTPUT / "context.json").read_text())
    grades, manual = judgments(pool)

    scores = {}
    print("Оценки команды" if manual else "Предварительные оценки ИИ")
    print("Метод         nDCG@10     MAP@10    MRR@10")
    for method in next(iter(runs.values())):
        values = [metrics(row[method], grades[k]) for k, row in runs.items()]
        scores[method] = np.array(values)
        print(f"{method:12}", "  ".join(f"{v:8.4f}" for v in scores[method].mean(axis=0)))
    delta = (scores["Final"] - scores["BM25"])[:, 0]
    precision = [metrics(row["Final"][:2], grades[k])[1] for k, row in runs.items()]
    result = {
        "manual": manual,
        "pairs": sum(map(len, pool.values())),
        "means": {m: v.mean(axis=0).tolist() for m, v in scores.items()},
        "ndcg": {m: dict(zip(runs, v[:, 0])) for m, v in scores.items()},
        "delta": delta.mean(), "p": float(paired_test(delta)),
        "precision": np.mean(precision),
        "recall": np.mean([value >= 0.6 for value in context.values()]),
    }
    save(OUTPUT / "results.json", result)
    print(f"Δ nDCG = {delta.mean():+.4f}, p = {result['p']:.4f}")
    print(f"Context precision = {result['precision']:.3f}, recall = {result['recall']:.3f}")


if __name__ == "__main__":
    if sys.argv[1:] == ["baseline"]:
        build(baseline_only=True)
        sys.exit()
    if sys.argv[1:] == ["reproduce"]:
        build()
    elif sys.argv[1:] != ["evaluate"]:
        sys.exit("python run.py baseline | reproduce | evaluate")
    evaluate()
