import unittest
from unittest.mock import patch
import tempfile
from pathlib import Path
import numpy as np

from dataset import OUT, DATA, load
from engine import IVF, normalize
from ranking import BM25, fuse, metrics, paired
from project import pooled, assessments, summarize


class Checks(unittest.TestCase):
    def test_bm25(self):
        bm = BM25({"A": "red red", "B": "red blue", "C": "blue"})
        self.assertEqual(bm.search("red red"), ["A", "B", "C"])
        self.assertEqual(bm.search("red", 1), ["A"])

    def test_rrf(self):
        self.assertEqual(fuse(["a", "c"], ["b", "c"]), ["c", "a", "b"])

    def test_metrics_and_bad_inputs(self):
        gold = {"a": 2, "b": 1, "c": 0}
        np.testing.assert_allclose(metrics(["c", "a"], gold),
                                   [(3/np.log2(3))/(3+1/np.log2(3)), .25, .5])
        self.assertEqual(paired(np.zeros(20)), 1)
        with self.assertRaises(KeyError):
            metrics(["x"], gold)
        with self.assertRaises(ValueError):
            metrics(["a", "a"], gold)

    def test_full_scan_and_cost(self):
        rng = np.random.default_rng(20260605)
        x = normalize(rng.normal(size=(100, 8)).astype("float32"))
        index = IVF(x, k=8)
        np.testing.assert_array_equal(np.sort(np.concatenate(index.lists)), np.arange(100))
        actual, work = index.scan(x[5], 8, 10)
        np.testing.assert_array_equal(actual, np.argsort(-(x @ x[5]))[:10])
        self.assertEqual(work, 100)
        self.assertEqual(index.extra_bytes(), 8*8*4 + 100*4)

    def test_incomplete_team_scores_do_not_fall_back(self):
        with tempfile.TemporaryDirectory() as tmp, patch("project.DATA", Path(tmp)):
            (Path(tmp)/"human.json").write_text('{"q":{"a":1}}')
            with self.assertRaises(ValueError):
                assessments({"q":["a","b"]}, {"q":{"b":4}})

    def test_published_numbers(self):
        rows = load(OUT / "runs.json")
        self.assertEqual(len(rows), 20)
        self.assertEqual(set(rows), set((DATA/"topics.txt").read_text().split()))
        self.assertEqual(pooled(rows), load(OUT/"pool.json"))
        for methods in rows.values():
            for top in methods.values():
                self.assertEqual(len(top), 10)
                self.assertEqual(len(set(top)), 10)
        stats = summarize(rows, load(OUT/"judgments.json"))
        published = load(OUT/"scores.json")
        for method, v in stats["means"].items():
            np.testing.assert_allclose(v, published["means"][method])
        self.assertAlmostEqual(stats["p"], published["p"])


if __name__ == "__main__":
    unittest.main()
