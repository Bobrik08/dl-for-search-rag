"""Fetch pinned public artifacts. Only IDs and judgments live in Git."""
import hashlib
from pathlib import Path
import urllib.request
import json
import shutil

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"
DATA = ROOT / "data"
OUT = ROOT / "results"
SEED = 20260605
MODELS = {
    "bi": "sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/",
    "ce": "cross-encoder/ms-marco-MiniLM-L-6-v2/resolve/233902d25c440f23af6f7d6e94d2946bac0bee0a/",
}
SHA = {
    "antique-test-queries.txt": "72e52d256534a0d5ca6ef8b6a745231317b28025e842a3f1fc6a90260213b4f1",
    "antique-test.qrel": "d5585c6812e69ce86c81c406e3688d2cbbe55cf0a079924e894afa4fd62bdbcd",
    "antique-collection.txt": "68b6688f5f2668c93f0e8e43384f66def768c4da46da4e9f7e2629c1c47a0c36",
    "bi-tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    "ce-tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    "bi-model.onnx": "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
    "ce-model.onnx": "5d3e70fd0c9ff14b9b5169a51e957b7a9c74897afd0a35ce4bd318150c1d4d4a",
}


def fetch(name):
    CACHE.mkdir(exist_ok=True)
    file = CACHE / name
    if not file.exists():
        if name.startswith("antique"):
            url = "https://ciir.cs.umass.edu/downloads/Antique/" + name
        else:
            kind, suffix = name.split("-", 1)
            url = "https://huggingface.co/" + MODELS[kind] + ("onnx/" if suffix.endswith("onnx") else "") + suffix
        print("Downloading", name, flush=True)
        tmp = file.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=240) as src, tmp.open("wb") as target:
            shutil.copyfileobj(src, target)
        check(tmp, name)
        tmp.replace(file)
    else:
        check(file, name)
    return file


def check(path, name):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA[name]:
            raise ValueError(f"Checksum mismatch: {path}")


def corpus():
    questions = dict(line.split("\t", 1) for line in fetch("antique-test-queries.txt").read_text(
        encoding="utf8").splitlines())
    queries = {k: questions[k] for k in (DATA / "topics.txt").read_text().split()}
    qrels = {}
    for line in fetch("antique-test.qrel").read_text().splitlines():
        q, _, doc, label = line.split()
        qrels.setdefault(q, {})[doc] = int(label)
    # The union over all 200 topics is fixed before scoring. Never filter by grade.
    ids = {d for row in qrels.values() for d in row}
    docs = {}
    with fetch("antique-collection.txt").open(encoding="utf8") as f:
        for line in f:
            k, _, text = line.rstrip("\n").partition("\t")
            if k in ids:
                docs[k] = text.strip()
    if len(docs) != 6486 or len(queries) != 20:
        raise ValueError("Unexpected corpus or topic count")
    return dict(sorted(docs.items())), queries, qrels


def save(path, data):
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


def load(path):
    return json.loads(path.read_text(encoding="utf8"))
