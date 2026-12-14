"""Model-free checks for LSH, recipe retrieval and session memory."""
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import rag
import search
from vector_db import VectorDB


class IndexTests(unittest.TestCase):
    def test_insert_and_reload(self):
        db = VectorDB(2, tables=8, bits=4)
        db.add([[1, 0], [-1, 0], [0, 1]])
        db.add([9, 0.1])
        ids, scores = db.search([2, 0], 2)
        self.assertEqual(list(ids), [0, 3])
        self.assertAlmostEqual(scores[0], 1)
        self.assertNotIn(1, db.candidates([1, 0]))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "index.npz"
            db.save(path)
            reopened = VectorDB.load(path)
            np.testing.assert_array_equal(reopened.candidates([1, 0]), db.candidates([1, 0]))
            reopened.add([0, -1])
            self.assertEqual(reopened.search([0, -1], 1)[0][0], 4)

    def test_invalid_vectors(self):
        db = VectorDB(2)
        for value in ([0, 0], [0, np.nan], [1, 2, 3, 4]):
            with self.assertRaises(ValueError):
                db.add(value)

    def test_sparse_results_and_lexical_hit(self):
        recipes = [dict(name=str(i), text="a", ingredients="") for i in range(51)]
        recipes[-1]["text"] = "a" * 900 + "\nsecond step"
        vecs = np.eye(52, 1024, dtype=np.float32)
        vecs[-1] = vecs[0]
        models = SimpleNamespace(encode=Mock(side_effect=[vecs, vecs[:1], vecs[:1]]),
                                 rerank=Mock(return_value=np.arange(15)))
        with TemporaryDirectory() as folder, patch.object(search, "CACHE", Path(folder)), \
                patch.dict(sys.modules, models=models):
            engine = search.Search(recipes, SimpleNamespace(search=lambda _: [50]))
            with patch.object(engine.db, "candidates", return_value=np.arange(50)):
                runs, best = engine.search("q")
                self.assertEqual(best[50], 51)
                self.assertNotIn(50, runs["Dense"])
                self.assertIn("50. second step", models.rerank.call_args.args[1])
            with patch.object(engine.db, "candidates", return_value=np.array([1])):
                runs, _ = engine.search("q")
                self.assertEqual(runs["Dense"][:2], [0, 50])
                self.assertEqual(len(set(runs["Dense"])), 10)
            search.Search(recipes, engine.bm25)
            self.assertEqual(models.encode.call_count, 3)


class MemoryTests(unittest.TestCase):
    def test_rewrite_and_full_recipe(self):
        history = [{"role": role, "content": f"turn-{i}-{role}"}
                   for i in range(7) for role in ("user", "assistant")]
        model = SimpleNamespace(complete=Mock(return_value="How long to bake bread?"))
        engine = SimpleNamespace(recipes=[dict(name="Bread", ingredients="flour", text="bake")],
                                 search=Mock(return_value=({"Final": [0]}, {})))
        with patch.dict(sys.modules, models=model), patch.object(rag, "compose_reply", return_value="OK"):
            result = rag.answer(engine, "How long?", history=history)
            prompt = model.complete.call_args.args[0][-1]["content"]
            self.assertNotIn("turn-0-", prompt)
            self.assertIn("turn-1-user", prompt)
            self.assertIn("turn-6-assistant", prompt)
            engine.search.assert_called_once_with("How long to bake bread?")
            self.assertEqual(result["sources"][0][1], "Bread. flour\nbake")
            rag.answer(engine, "Bread?", history=[])
            model.complete.assert_called_once()


if __name__ == "__main__":
    unittest.main()
