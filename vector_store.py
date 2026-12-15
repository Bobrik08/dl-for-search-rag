"""Persistent SQLite vectors and hand-built random-hyperplane cosine LSH."""
import hashlib
import json
import sqlite3
import numpy as np
from dataset import CACHE, SEED

class VectorStore:
    def __init__(self, path, ids, vectors, texts, tables=12, bits=10):
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY,value TEXT)")
        self.db.execute("CREATE TABLE IF NOT EXISTS vectors (id TEXT PRIMARY KEY,text TEXT,vector BLOB)")
        self.db.execute("CREATE TABLE IF NOT EXISTS buckets (t INTEGER,h INTEGER,id TEXT,PRIMARY KEY(t,h,id))")
        self.x = np.asarray(vectors, dtype=np.float32)
        if self.x.ndim != 2 or not np.isfinite(self.x).all() or len(ids) != len(self.x):
            raise ValueError("Invalid vectors")
        self.ids, self.tables, self.bits = list(ids), tables, bits
        self.positions = {d:i for i,d in enumerate(ids)}
        self.planes = np.random.default_rng(SEED).normal(size=(tables,bits,self.x.shape[1])).astype(np.float32)
        digest = hashlib.sha256(self.x.tobytes()+json.dumps([self.ids,texts,tables,bits,SEED]).encode()).hexdigest()
        row = self.db.execute("SELECT value FROM meta WHERE key='digest'").fetchone()
        if row != (digest,):
            codes = self.hashes(self.x)
            with self.db:
                self.db.execute("DELETE FROM vectors")
                self.db.execute("DELETE FROM buckets")
                self.db.executemany("INSERT INTO vectors VALUES (?,?,?)",
                    [(d,t,v.tobytes()) for d,t,v in zip(ids,texts,self.x)])
                self.db.executemany("INSERT INTO buckets VALUES (?,?,?)",
                    [(t,int(codes[i,t]),d) for i,d in enumerate(ids) for t in range(tables)])
                self.db.execute("INSERT OR REPLACE INTO meta VALUES ('digest',?)",(digest,))
        # Read back the persisted vectors, preserving IDs and float32 values.
        stored = {d:np.frombuffer(v,dtype=np.float32) for d,v in self.db.execute("SELECT id,vector FROM vectors")}
        self.x = np.stack([stored[d] for d in self.ids])

    def hashes(self, vectors):
        signs = np.einsum("nd,tbd->ntb",vectors,self.planes) >= 0
        return (signs * (1 << np.arange(self.bits))).sum(axis=2)

    def search(self, query, k=10, radius=1):
        if radius not in (0,1):
            raise ValueError("Radius must be 0 or 1")
        codes = self.hashes(np.asarray(query,dtype=np.float32)[None])[0]
        candidates = set()
        for t,code in enumerate(codes):
            probes = [int(code)] + ([int(code)^(1<<b) for b in range(self.bits)] if radius else [])
            for h in probes:
                candidates.update(d for d, in self.db.execute("SELECT id FROM buckets WHERE t=? AND h=?",(t,h)))
        positions = sorted(self.positions[d] for d in candidates)
        if not positions:
            return [], 0
        scores = self.x[positions] @ query
        best = np.argsort(-scores,kind="stable")[:k]
        return [self.ids[positions[i]] for i in best], len(positions)
