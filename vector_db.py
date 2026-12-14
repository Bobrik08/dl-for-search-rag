"""Random-hyperplane LSH with exact cosine scoring of bucket candidates."""
from collections import defaultdict
import numpy as np


class VectorDB:
    def __init__(self, dimension, tables=16, bits=10, seed=20260605):
        if dimension < 1 or tables < 1 or not 1 <= bits <= 63:
            raise ValueError("Invalid LSH dimensions")
        self.dimension, self.bits = dimension, bits
        self.planes = np.random.default_rng(seed).standard_normal(
            (tables, bits, dimension)).astype(np.float32)
        self.buckets = [defaultdict(list) for _ in range(tables)]
        self.vectors = np.empty((0, dimension), dtype=np.float32)

    def normalize(self, vectors):
        x = np.atleast_2d(np.asarray(vectors, dtype=np.float32))
        if x.ndim != 2 or x.shape[1] != self.dimension:
            raise ValueError(f"Expected vectors of dimension {self.dimension}")
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        if not np.isfinite(x).all() or np.any(norms == 0):
            raise ValueError("Vectors must be finite and nonzero")
        return x / norms

    def hashes(self, vectors):
        projections = vectors @ self.planes.reshape(-1, self.dimension).T
        signs = projections.reshape(len(vectors), len(self.buckets), self.bits) >= 0
        return np.sum(signs.astype(np.uint64) *
                      (np.uint64(1) << np.arange(self.bits, dtype=np.uint64)), axis=2)

    def add(self, vectors):
        x = self.normalize(vectors)
        start = len(self.vectors)
        self.vectors = np.concatenate((self.vectors, x))
        keys = self.hashes(x)
        self._index(keys, start)
        return np.arange(start, start + len(x))

    def _index(self, keys, start=0):
        for offset, row in enumerate(keys):
            for table, key in zip(self.buckets, row):
                table[int(key)].append(start + offset)

    def candidates(self, query, probe=True):
        q = self.normalize(query)
        if len(q) != 1:
            raise ValueError("Expected one query")
        keys = self.hashes(q)[0]
        ids = set()
        for table, key in zip(self.buckets, keys):
            key = int(key)
            ids.update(table.get(key, ()))
        if probe:
            # One-bit neighbours increase recall without scanning the corpus.
            for table, key in zip(self.buckets, keys):
                for bit in range(self.bits):
                    ids.update(table.get(int(key) ^ (1 << bit), ()))
        return np.array(sorted(ids), dtype=np.int64)

    def search(self, query, k=50, include=()):
        if k < 1:
            raise ValueError("k must be positive")
        ids = self.candidates(query)
        if len(include):
            ids = np.union1d(ids, np.asarray(include, dtype=np.int64))
        if len(ids) < k:
            ids = np.arange(len(self.vectors))
        q = self.normalize(query)[0]
        scores = self.vectors[ids] @ q
        order = np.argsort(-scores, kind="stable")[:k]
        return ids[order], scores[order]

    def save(self, path):
        # Save bucket assignments so reopening needs no matrix projection.
        keys = np.empty((len(self.vectors), len(self.buckets)), dtype=np.uint64)
        for t, table in enumerate(self.buckets):
            for key, ids in table.items():
                keys[ids, t] = key
        np.savez(path, vectors=self.vectors, planes=self.planes, keys=keys)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            planes = data["planes"]
            db = cls(planes.shape[2], planes.shape[0], planes.shape[1])
            db.planes = planes
            db.vectors = data["vectors"]
            keys = data["keys"]
            if keys.shape != (len(db.vectors), len(db.buckets)):
                raise ValueError("Invalid LSH index")
            db._index(keys)
        return db
