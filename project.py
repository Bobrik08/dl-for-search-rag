"""Run from this directory. The test corpus is never divided by query at search time."""
import argparse
import os
import webbrowser

for var in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
from dataset import CACHE, DATA, OUT, SEED, corpus, load, save
from engine import Search
from context import study
from ranking import BM25, metrics, paired
from review import make_form


def pooled(runs):
    return {q: sorted(set().union(*row.values())) for q, row in runs.items()}


def validate(pool, grades):
    for q, ids in pool.items():
        for d in ids:
            g = grades.get(q, {}).get(d)
            if type(g) is not int or g not in (0, 1, 2):
                raise ValueError(f"Missing/invalid grade {q} / {d}. Run python project.py judge")


def assessments(pool, official):
    human = DATA / "human.json"
    if human.exists():
        scores = load(human)
        mode = "team"
    elif (DATA / "ai_judgments.json").exists():
        scores = load(DATA / "ai_judgments.json")
        mode = "ai"
    else:
        extras = load(DATA / "supplement.json")
        scores = {}
        for q, ids in pool.items():
            row = official[q]
            scores[q] = {d: max(0, row[d] - 2) if d in row else extras.get(q, {}).get(d) for d in ids}
        mode = "reference"
    validate(pool, scores)
    return {q: {d: scores[q][d] for d in ids} for q, ids in pool.items()}, mode


def summarize(runs, grades):
    methods = list(next(iter(runs.values())))
    per_query = {q: {m: metrics(rows[m], grades[q]).tolist() for m in methods}
                 for q, rows in runs.items()}
    means = {m: np.mean([r[m] for r in per_query.values()], axis=0).tolist() for m in methods}
    diff = np.array([r["Final"][0] - r["BM25"][0] for r in per_query.values()])
    return dict(means=means, per_query=per_query, delta=float(diff.mean()), p=paired(diff),
                wins=int((diff > 1e-10).sum()), losses=int((diff < -1e-10).sum()))


def scale(engine, vectors):
    x = engine.x
    truth = [set(np.argsort(-(x @ q), kind="stable")[:10]) for q in vectors]
    rows = []
    for p in (1, 2, 4, 8, 16, 32, 64):
        overlap, work = [], []
        for q, gold in zip(vectors, truth):
            found, scanned = engine.ivf.scan(q, p, 10)
            overlap.append(len(gold.intersection(found)) / 10)
            work.append(scanned)
        rows.append(dict(probes=p, recall=float(np.mean(overlap)), scanned=float(np.mean(work)),
                         work=float(np.mean(work)) + len(engine.ivf.centers)))
    return dict(rows=rows, vector_bytes=x.nbytes, extra_bytes=engine.ivf.extra_bytes(),
                count=len(x), dim=x.shape[1])



def lsh_study(engine, qs):
    rows = []
    for key,text in qs.items():
        q = engine.bi([text])[0]
        exact = set(np.array(engine.ids)[np.argsort(-(engine.x @ q),kind="stable")[:10]])
        for radius in (0,1):
            ids, scanned = engine.lsh.search(q,10,radius)
            rows.append(dict(query=key,radius=radius,ids=ids,scanned=scanned,
                             recall=len(exact.intersection(ids))/10))
    result = dict(seed=SEED,tables=12,bits=10,documents=len(engine.ids),rows=rows)
    save(OUT / "lsh.json",result)
    for radius in (0,1):
        subset = [r for r in rows if r["radius"]==radius]
        print("LSH",radius,"recall",np.mean([r["recall"] for r in subset]),
              "scanned",np.mean([r["scanned"] for r in subset]),flush=True)
    return result


def evaluate(docs, qs, official, runs, ivf):
    pool = pooled(runs)
    grades, mode = assessments(pool, official)
    s = summarize(runs, grades)
    s.update(mode=mode, seed=SEED, n=len(docs), queries=len(qs),
             pairs=sum(map(len, pool.values())),
             outside=sum(d not in official[q] for q, ids in pool.items() for d in ids))
    print(mode, s["pairs"], "pairs")
    print("System       nDCG@10   MAP@10    MRR@10")
    for name, row in s["means"].items():
        print(f"{name:12}", "  ".join(f"{v:.5f}" for v in row))
    print(f"Final - BM25: {s['delta']:+.5f}, p = {s['p']:.5f}")
    # Sensitivity to pairs with no original annotation.
    only_source = {q: {d: max(0, official[q].get(d, 1) - 2) for d in ids}
                   for q, ids in pool.items()}
    s["unjudged_zero"] = summarize(runs, only_source)["means"]
    save(OUT / "scores.json", s)
    save(OUT / "judgments.json", grades)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["baseline", "reproduce", "evaluate", "judge", "search", "context", "lsh"])
    parser.add_argument("query", nargs="*")
    parser.add_argument("--probe", type=int, choices=range(1, 65), metavar="1..64")
    args = parser.parse_args()
    docs, qs, official = corpus()
    if args.action == "lsh":
        lsh_study(Search(docs), qs)
        return
    if args.action == "context":
        study(docs, qs, official, load(OUT / "runs.json"), Search(docs))
        return
    if args.action == "judge":
        path = make_form(docs, qs, load(OUT / "pool.json"))
        print(path)
        webbrowser.open(path.as_uri())
        return
    if args.action == "evaluate":
        evaluate(docs, qs, official, load(OUT / "runs.json"), load(OUT / "ivf.json"))
        return

    bm = BM25(docs)
    if args.action == "search":
        engine = Search(docs, bm=bm)
        while True:
            text = " ".join(args.query) or input("Question (Enter to quit)> ").strip()
            if not text:
                break
            runs, v = engine.query(text)
            for name, ids in runs.items():
                print(name, " ".join(ids))
            if args.probe:
                ids, n = engine.ivf.scan(v, args.probe, 10)
                print("IVF", n, "scanned:", " ".join(engine.ids[i] for i in ids))
            for i, d in enumerate(runs["Final"], 1):
                print(f"\n{i}. [{d}] {docs[d]}")
            if args.query:
                break
        return

    baseline = {q: bm.search(t, 10) for q, t in qs.items()}
    # A fixed pool gives the same AP denominator and ideal DCG as the table.
    pool = load(OUT / "pool.json")
    if any(not set(row) <= set(pool[q]) for q, row in baseline.items()):
        raise ValueError("BM25 results missing from frozen pool")
    grades, mode = assessments(pool, official)
    print("BM25", mode, np.mean([metrics(row, grades[q]) for q, row in baseline.items()], axis=0),
          flush=True)
    if args.action == "baseline":
        return

    engine = Search(docs, rebuild=True, bm=bm)
    runs, vectors = {}, []
    for q, text in qs.items():
        runs[q], v = engine.query(text)
        assert runs[q]["BM25"] == baseline[q]
        vectors.append(v)
        print(q, flush=True)
    ivf = scale(engine, vectors)
    if pooled(runs) != pool:
        save(CACHE / "changed_pool.json", pooled(runs))
        raise ValueError("Pool drift, compare .cache/changed_pool.json before regrading")
    save(OUT / "runs.json", runs)
    save(OUT / "ivf.json", ivf)
    evaluate(docs, qs, official, runs, ivf)
    study(docs, qs, official, runs, engine)
    lsh_study(engine, qs)


if __name__ == "__main__":
    main()
