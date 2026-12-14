"""MiniLM supplies representations and logits only. Search logic lives here."""
import numpy as np
from dataset import CACHE, SEED, fetch
from ranking import BM25, ranked, fuse


class Encoder:
    def __init__(self, kind):
        import onnxruntime as rt
        from tokenizers import Tokenizer
        self.bi = kind == "bi"
        self.tok = Tokenizer.from_file(str(fetch(kind + "-tokenizer.json")))
        self.tok.enable_truncation(max_length=256 if self.bi else 512)
        self.tok.enable_padding(pad_id=0, pad_token="[PAD]")
        opts = rt.SessionOptions()
        opts.intra_op_num_threads = 4
        self.model = rt.InferenceSession(str(fetch(kind + "-model.onnx")), opts,
                                         providers=["CPUExecutionProvider"])

    def __call__(self, texts):
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]) if self.bi else len(texts[i][1]))
        result = np.empty((len(texts), 384) if self.bi else len(texts), dtype=np.float32)
        for start in range(0, len(order), 16):
            indices = order[start:start + 16]
            rows = self.tok.encode_batch([texts[i] for i in indices])
            feeds = {name: np.array([getattr(t, attr) for t in rows], dtype=np.int64)
                     for name, attr in (("input_ids", "ids"), ("attention_mask", "attention_mask"),
                                        ("token_type_ids", "type_ids"))}
            output = self.model.run(None, feeds)[0]
            if self.bi:
                totals = (output * feeds["attention_mask"][:, :, None].astype(np.float32)).sum(1)
                result[indices] = normalize(totals)
            else:
                result[indices] = output[:, 0]
        return result


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


class IVF:
    """Spherical Lloyd iterations, inverted lists and exact candidate scoring."""
    def __init__(self, vectors, k=64, iterations=12):
        self.x = vectors
        rng = np.random.default_rng(SEED)
        self.centers = vectors[rng.choice(len(vectors), k, replace=False)].copy()
        for _ in range(iterations):
            cluster = (vectors @ self.centers.T).argmax(axis=1)
            for i in range(k):
                members = vectors[cluster == i]
                if len(members):
                    self.centers[i] = members.mean(axis=0)
            self.centers = normalize(self.centers)
        cluster = (vectors @ self.centers.T).argmax(axis=1)
        self.lists = [np.flatnonzero(cluster == i).astype(np.int32) for i in range(k)]

    def scan(self, query, probes, k):
        if not 1 <= probes <= len(self.lists):
            raise ValueError("Invalid nprobe")
        order = np.argsort(-(self.centers @ query), kind="stable")[:probes]
        ids = np.sort(np.concatenate([self.lists[i] for i in order]))
        scores = self.x[ids] @ query
        return ids[np.argsort(-scores, kind="stable")[:k]], len(ids)

    def extra_bytes(self):
        return self.centers.nbytes + sum(a.nbytes for a in self.lists)


class Search:
    def __init__(self, docs, rebuild=False, bm=None):
        self.docs, self.ids = docs, list(docs)
        self.bm = bm or BM25(docs)
        self.bi = Encoder("bi")
        path = CACHE / "antique-6486-minilm-v1.npy"
        if rebuild or not path.exists():
            print("Encoding 6486 answers", flush=True)
            np.save(path, self.bi(list(docs.values())))
        self.x = np.load(path, allow_pickle=False)
        if self.x.shape != (len(docs), 384) or not np.isfinite(self.x).all():
            raise ValueError("Rebuild the index")
        self.ivf = IVF(self.x)
        from vector_store import VectorStore
        self.lsh = VectorStore(CACHE / "vectors-lsh.sqlite3", self.ids, self.x, list(docs.values()))
        self.ce = Encoder("ce")

    def query(self, text):
        q = self.bi([text])[0]
        lexical = self.bm.search(text)
        exact = ranked(self.ids, self.x @ q, 50)
        hybrid = fuse(lexical, exact)
        candidates = hybrid[:30]
        # Cache logits for shared candidates within this query.
        union = list(dict.fromkeys(candidates + lexical[:30]))
        logits = dict(zip(union, self.ce([(text, self.docs[d]) for d in union])))
        def rerank(row):
            return sorted(row, key=lambda d: (-logits[d], d))[:10]
        rows = {"BM25": lexical[:10], "Dense": exact[:10], "RRF": hybrid[:10],
                "BM25+CE": rerank(lexical[:30]), "Final": rerank(candidates)}
        return rows, q
