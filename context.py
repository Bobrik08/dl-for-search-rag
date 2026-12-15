"""RAG-Fusion, passage selection and generator-independent evaluation."""
import csv

import numpy as np

from dataset import DATA, OUT, save
from ranking import fuse

THRESHOLD = .60
SIZE = 64
OVERLAP = 12
TOP = 5


def evidence():
    rows = {}
    with (DATA / "evidence.tsv").open(encoding="utf8") as f:
        for record in csv.DictReader(f, delimiter="\t"):
            item = rows.setdefault(record["id"], {"rewrite": record["rewrite"], "facts": []})
            if item["rewrite"] != record["rewrite"]:
                raise ValueError("Inconsistent query rewrite")
            item["facts"].append((record["parent"], record["fact"]))
    return rows


def split(text, size=SIZE, overlap=OVERLAP):
    if not 0 <= overlap < size:
        raise ValueError("Expected 0 <= overlap < size")
    words = text.split()
    if not words:
        return []
    parts = []
    for start in range(0, len(words), size - overlap):
        parts.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return parts


def recursive_split(text, size=SIZE, overlap=OVERLAP):
    """Recursively prefer paragraphs, lines, sentences, then word boundaries."""
    import re
    if not 0 <= overlap < size:
        raise ValueError("Expected 0 <= overlap < size")
    budget = size - overlap
    def descend(value, level=0):
        if len(value.split()) <= budget:
            return [value.strip()] if value.strip() else []
        separators = [r"\n\s*\n", r"\n", r"(?<=[.!?])\s+"]
        if level == len(separators):
            words = value.split()
            return [" ".join(words[i:i+budget]) for i in range(0,len(words),budget)]
        pieces = re.split(separators[level],value)
        if len(pieces) == 1:
            return descend(value,level+1)
        leaves = [part for piece in pieces for part in descend(piece,level+1)]
        merged = []
        for part in leaves:
            if merged and len((merged[-1]+" "+part).split()) <= budget:
                merged[-1] += " "+part
            else:
                merged.append(part)
        return merged
    base = descend(text)
    result = []
    for part in base:
        words = part.split()
        if result and overlap:
            tail = result[-1].split()[-overlap:]
            room = size-len(words)
            if room > 0:
                words = tail[-min(room,overlap):]+words
        result.append(" ".join(words))
    return result


def merge(original, rewritten=None):
    if not rewritten:
        return original[:10]
    return fuse(original[:10], rewritten[:10], c=60)[:10]


def select(docs, ranking, query, embed, size=SIZE, overlap=OVERLAP, splitter=recursive_split):
    """Keep parent order and use the highest cosine chunk of each parent."""
    groups = {d: splitter(docs[d], size, overlap) for d in dict.fromkeys(ranking)}
    entries = [(d, part) for d, parts in groups.items() for part in parts]
    if not entries:
        return []
    vectors = embed([text for _, text in entries])
    sims = vectors @ query
    best = {}
    for i, (d, text) in enumerate(entries):
        if d not in best or sims[i] > best[d]["cosine"]:
            best[d] = dict(doc=d, text=text, cosine=float(sims[i]))
    return list(best.values())[:TOP]


def context_ap(ids, relevant):
    if not relevant:
        return None
    hits = 0
    score = 0.
    for rank, d in enumerate(dict.fromkeys(ids), 1):
        if d in relevant:
            hits += 1
            score += hits / rank
    return score / len(relevant)


def matches(facts, chunks):
    if not len(chunks):
        return [False] * len(facts)
    return ((facts @ chunks.T).max(axis=1) >= THRESHOLD).tolist()


def study(docs, qs, qrels, runs, engine):
    gold = evidence()
    if set(gold) != set(qs):
        raise ValueError("Missing or unexpected question")
    enc = engine.bi
    settings = [(32, 0), (32, 12), (64, 0), (SIZE, OVERLAP)]
    stats = {f"{size}/{ov}": [] for size, ov in settings}
    by_query = {}
    for key, text in qs.items():
        labels = {d for d, g in qrels[key].items() if g >= 3}
        pairs = gold[key]["facts"]
        if any(d not in labels for d, _ in pairs):
            raise ValueError(f"{key}: evidence must refer to a relevant document")
        rewrite = gold[key]["rewrite"]
        second = engine.query(rewrite)[0]["Final"]
        original = runs[key]["Final"]
        fused = merge(original, second)
        texts = dict.fromkeys([text] + [fact for _, fact in pairs])
        # Each unique passage is encoded only once within this question.
        for d in set(original + fused + [d for d, _ in pairs]):
            for size, ov in settings:
                texts.update(dict.fromkeys(recursive_split(docs[d], size, ov)))
        keys = sorted(texts)
        vectors = dict(zip(keys, enc(keys)))
        def embed(parts):
            return np.array([vectors[p] for p in parts])
        facts = embed([fact for _, fact in pairs])
        item = {"rewrite_top10": second, "coverage": {}}
        for size, ov in settings:
            setting = f"{size}/{ov}"
            ok = [matches(facts[i:i+1], embed(recursive_split(docs[d], size, ov)))[0]
                  for i, (d, _) in enumerate(pairs)]
            stats[setting].extend(ok)
            item["coverage"][setting] = ok
        for method, row in [("Final", original), ("Fusion", fused)]:
            parts = select(docs, row[:TOP], vectors[text], embed)
            hits = matches(facts, embed([p["text"] for p in parts]))
            ids = [p["doc"] for p in parts]
            item[method] = dict(ids=ids, precision=context_ap(ids, labels),
                               recall=sum(hits)/len(hits), matched=hits,
                               unjudged=sum(d not in qrels[key] for d in ids))
        by_query[key] = item
    result = {"chunking": "recursive", "threshold": THRESHOLD, "facts": len(stats["64/12"]), "questions": by_query,
              "coverage": {k: sum(v)/len(v) for k,v in stats.items()}}
    for method in ["Final", "Fusion"]:
        rows = [r[method] for r in by_query.values()]
        result[method] = dict(precision=sum(r["precision"] for r in rows)/len(rows),
                              recall=sum(sum(r["matched"]) for r in rows)/result["facts"],
                              unjudged=sum(r["unjudged"] for r in rows))
        print("Context", method, result[method], flush=True)
    save(OUT / "context.json", result)
    return result
