"""Shared computations for ablations.ipynb. No judgments enter retrieval."""
from time import perf_counter_ns
import numpy as np
from dataset import SEED
from ranking import fuse, ranked
from context import recursive_split, split, context_ap, matches, evidence, merge

PROBES = (1, 2, 4, 8, 16, 32, 64)
BASE = ["BM25", "Dense", "RRF", "BM25+CE", "Final"]


def indexes(e):
    def ivf(v, p):
        ids, n = e.ivf.scan(v, p, 10)
        return [e.ids[i] for i in ids], n
    return {
        "Dense": lambda v: (ranked(e.ids, e.x @ v, 10), len(e.ids)),
        **{f"IVF {p}": lambda v, p=p: ivf(v, p) for p in PROBES},
        **{f"LSH {r}": lambda v, r=r: e.lsh.search(v, 10, r) for r in (0, 1)}
    }


def variants(e, questions):
    rows, vectors = {}, {}
    for q, text in questions.items():
        main, v = e.query(text)
        vectors[q] = v
        lex = e.bm.search(text)
        dense = ranked(e.ids, e.x @ v, 50)
        hybrid = fuse(lex, dense)
        for k1, b in [(1.5, 0), (1.5, 1), (.8, .75), (2., .75)]:
            main[f"BM25 {k1}/{b}"] = e.bm.search(text, 10, k1, b)
        for c in (1, 10, 30, 100):
            main[f"RRF {c}"] = fuse(lex, dense, c)[:10]
        # Score one union to hold CE logits fixed across candidate budgets.
        union = list(dict.fromkeys(hybrid[:50] + dense[:30]))
        scores = dict(zip(union, e.ce([(text, e.docs[d]) for d in union])))
        def rerank(ids):
            return sorted(ids, key=lambda d: (-scores[d], d))[:10]
        for n in (10, 20, 30, 50):
            main[f"CE {n}"] = rerank(hybrid[:n])
        main["Dense+CE"] = rerank(dense[:30])
        for method, search in indexes(e).items():
            main[method] = search(v)[0]
        rows[q] = main
    return rows, vectors


def bench(engine, vectors, repeats=25):
    """Warm each method, shuffle method-query pairs, time only top-10 lookup."""
    methods = indexes(engine)
    jobs = [(name, q) for name in methods for q in vectors]
    rng = np.random.default_rng(SEED)
    gold = {q: set(methods["Dense"](v)[0]) for q, v in vectors.items()}
    for name, q in jobs:
        methods[name](vectors[q])
    times = {key: [] for key in jobs}
    records = {}
    for _ in range(repeats):
        rng.shuffle(jobs)
        for name, q in jobs:
            fn, v = methods[name], vectors[q]
            start = perf_counter_ns()
            ids, scanned = fn(v)
            times[name, q].append((perf_counter_ns() - start) / 1e6)
            records[name, q] = (len(gold[q].intersection(ids))/10, scanned)
    result = []
    for name in methods:
        samples = np.array([times[name, q] for q in vectors])
        recall, work = np.mean([records[name, q] for q in vectors], axis=0)
        result.append(dict(method=name, recall=recall, candidates=work,
                           median_ms=np.median(samples), p95_ms=np.percentile(samples, 95)))
    return result


def context_grid(engine, questions, official, runs, vectors):
    """Compare chunks, retrieval, query expansion and number of passages."""
    ref, rows = evidence(), []
    methods = ["Final", "Dense", "IVF 8", "LSH 1"]
    for q, text in questions.items():
        facts = ref[q]["facts"]
        rewrite, v2 = engine.query(ref[q]["rewrite"])
        for name in methods[1:]:
            rewrite[name] = indexes(engine)[name](v2)[0]
        relevant = {d for d, g in official[q].items() if g >= 3}
        jobs = []
        for method in methods:
            for fusion in (False, True):
                ranking = merge(runs[q][method], rewrite[method] if fusion else None)
                configs = [("recursive", 64, 12, 5)]
                if method == "Final":
                    configs += [("recursive", s, o, 5) for s, o in [(32, 0), (32, 12), (64, 0), (128, 12)]]
                    configs += [("window", 64, 12, 5), ("recursive", 64, 12, 1), ("recursive", 64, 12, 3)]
                for kind, size, ov, k in configs:
                    jobs.append((method, fusion, ranking[:k], kind, size, ov, k))
        cache = {}
        def chunks(doc, kind, size, ov):
            key = (doc, kind, size, ov)
            if key not in cache:
                fn = recursive_split if kind == "recursive" else split
                cache[key] = fn(engine.docs[doc], size, ov)
            return cache[key]
        for _, _, ids, kind, size, ov, _ in jobs:
            for d in ids + [parent for parent, _ in facts]:
                chunks(d, kind, size, ov)
        texts = sorted({t for pieces in cache.values() for t in pieces} | {t for _, t in facts})
        table = dict(zip(texts, engine.bi(texts)))
        def encode(parts):
            return np.stack([table[t] for t in parts])
        targets = encode([t for _, t in facts])
        for method, fusion, ids, kind, size, ov, k in jobs:
            passages = [max(chunks(d, kind, size, ov), key=lambda t: float(table[t] @ vectors[q])) for d in ids]
            hit = matches(targets, encode(passages)) if passages else [False]*len(facts)
            covered = [matches(targets[i:i+1], encode(chunks(d, kind, size, ov)))[0]
                       for i, (d, _) in enumerate(facts)]
            rows.append(dict(query=q, method=method, fusion=fusion, kind=kind, size=size,
                             overlap=ov, k=k, precision=context_ap(ids, relevant),
                             hits=sum(hit), covered=sum(covered), facts=len(hit),
                             missing=sum(d not in official[q] for d in ids),
                             words=sum(len(t.split()) for t in passages)))
    return rows
