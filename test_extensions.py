import tempfile
import unittest
from pathlib import Path
import numpy as np
from context import recursive_split
from engine import normalize
from vector_store import VectorStore

class Extensions(unittest.TestCase):
    def test_recursive_preserves_words_and_bounds(self):
        text = "First paragraph has several words. Another sentence follows.\n\n" + " ".join(f"w{i}" for i in range(120))
        parts = recursive_split(text,16,3)
        self.assertTrue(all(0 < len(p.split()) <= 16 for p in parts))
        self.assertTrue(set(text.split()) <= set(" ".join(parts).split()))
        for left,right in zip(parts,parts[1:]):
            self.assertEqual(left.split()[-3:],right.split()[:3])
        self.assertEqual(recursive_split(""),[])
        with self.assertRaises(ValueError):
            recursive_split("test",8,8)

    def test_persistence_self_match_and_invalidation(self):
        x = normalize(np.random.default_rng(42).normal(size=(80,12)).astype("float32"))
        ids = [str(i) for i in range(len(x))]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"vectors.sqlite3"
            a = VectorStore(path,ids,x,ids)
            found,work = a.search(x[17])
            self.assertEqual(found[0],"17")
            self.assertTrue(1 <= work <= len(x))
            a.db.close()
            b = VectorStore(path,ids,x,ids)
            self.assertEqual(b.search(x[17]),(found,work))
            np.testing.assert_array_equal(b.x,x)
            b.db.close()
            c = VectorStore(path,ids[:3],x[:3],ids[:3])
            self.assertEqual(c.db.execute("SELECT COUNT(*) FROM vectors").fetchone()[0],3)
            c.db.close()
